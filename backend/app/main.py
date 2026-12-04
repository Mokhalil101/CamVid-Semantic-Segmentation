import json, shutil, sqlite3, threading, time, uuid
from datetime import datetime
from pathlib import Path
import cv2, numpy as np, torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from .models import *

BASE = Path(__file__).resolve().parent.parent
CK, UP, MASKS, OVER = BASE/"checkpoints", BASE/"uploads", BASE/"outputs/masks", BASE/"outputs/overlays"
for d in (CK, UP, MASKS, OVER, BASE/"database", BASE/"temp"): d.mkdir(parents=True, exist_ok=True)
DB = BASE/"database/history.db"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_BYTES, MAX_SIDE = 15*1024*1024, 8000
loaded, errors, lock = {}, {}, threading.Lock()

def load_all():
    for key, (_, cls, fname) in REGISTRY.items():
        p = CK/fname
        if not p.exists(): continue
        try:
            ck = torch.load(p, map_location=DEVICE, weights_only=True)
            m = cls().to(DEVICE); m.load_state_dict(ck.get("model_state_dict", ck)); m.eval()
            loaded[key] = m
        except Exception as e:
            errors[key] = f"{type(e).__name__}: {e}"

app = FastAPI(title="CAMVISION API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
for route, d in (("uploads", UP), ("masks", MASKS), ("overlays", OVER)):
    app.mount(f"/files/{route}", StaticFiles(directory=d), name=route)

@app.on_event("startup")
def startup():
    load_all()
    with sqlite3.connect(DB) as c:
        c.execute("CREATE TABLE IF NOT EXISTS history(id TEXT PRIMARY KEY, created TEXT, data TEXT)")

@app.get("/api/health")
def health():
    cuda = torch.cuda.is_available()
    return {"status":"ok","device":"CUDA" if cuda else "CPU","gpu":torch.cuda.get_device_name(0) if cuda else None,
            "torch":torch.__version__,"models_loaded":list(loaded)}

@app.get("/api/models")
def models():
    return [{"id":k,"name":n,"file":f,"available":(CK/f).exists(),"loaded":k in loaded,"error":errors.get(k)}
            for k,(n,_,f) in REGISTRY.items()]

@app.get("/api/models/metrics")
def metrics():
    return json.loads((Path(__file__).parent/"data/training_metrics.json").read_text())

def preprocess(img):
    # Same as training: bilinear resize to (384,512) (no aspect-ratio padding), /255, ImageNet mean/std.
    a = np.asarray(img.resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.float32)/255.0
    return (torch.from_numpy(a).permute(2,0,1) - MEAN) / STD

async def _segment(file: UploadFile = File(...), model: str = Form("auto")):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".jpg",".jpeg",".png"): raise HTTPException(415, "Only JPG, JPEG and PNG are supported.")
    raw = await file.read()
    if len(raw) > MAX_BYTES: raise HTTPException(413, "File exceeds 15 MB.")
    try:
        import io; img = Image.open(io.BytesIO(raw)); img.load(); img = img.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File is not a valid image.")
    W, H = img.size
    if max(W, H) > MAX_SIDE: raise HTTPException(413, f"Image side exceeds {MAX_SIDE}px.")
    if model == "auto": model = "unet" if "unet" in loaded else next(iter(loaded), None)
    if model not in loaded:
        raise HTTPException(503, f"Model '{model}' is not loaded. Place its checkpoint in backend/checkpoints/ and restart. Errors: {errors or 'none'}")
    try:
        with lock, torch.inference_mode():
            x = preprocess(img).unsqueeze(0).to(DEVICE)
            t0 = time.perf_counter()
            pred = loaded[model](x).argmax(1)[0].to(torch.uint8).cpu().numpy()
            ms = (time.perf_counter()-t0)*1000   # .cpu() syncs CUDA, so timing is accurate
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache(); raise HTTPException(507, "GPU out of memory.")
    mask = cv2.resize(pred, (W, H), interpolation=cv2.INTER_NEAREST)   # nearest for class ids
    color = PALETTE[mask]
    overlay = (0.55*np.asarray(img) + 0.45*color).astype(np.uint8)
    rid = uuid.uuid4().hex[:12]
    (UP/f"{rid}{ext}").write_bytes(raw)
    Image.fromarray(color).save(MASKS/f"{rid}.png"); Image.fromarray(overlay).save(OVER/f"{rid}.png")
    counts = np.bincount(mask.ravel(), minlength=NUM_CLASSES); total = int(mask.size)
    classes = [{"id":i,"name":CLASS_NAMES[i],"color":PALETTE[i].tolist(),"pixels":int(counts[i]),"percent":round(100*counts[i]/total,2)}
               for i in range(NUM_CLASSES) if counts[i] > 0]
    res = {"id":rid,"filename":file.filename,"model":model,"device":"CUDA" if DEVICE.type=="cuda" else "CPU",
           "created":datetime.now().isoformat(timespec="seconds"),"inference_ms":round(ms,1),"width":W,"height":H,
           "urls":{"original":f"/files/uploads/{rid}{ext}","mask":f"/files/masks/{rid}.png","overlay":f"/files/overlays/{rid}.png"},
           "classes":sorted(classes, key=lambda c:-c["pixels"])}
    with sqlite3.connect(DB) as c: c.execute("INSERT INTO history VALUES(?,?,?)", (rid, res["created"], json.dumps(res)))
    return res

@app.get("/api/history")
def history():
    with sqlite3.connect(DB) as c: rows = c.execute("SELECT data FROM history ORDER BY created DESC").fetchall()
    return [json.loads(r[0]) for r in rows]

@app.get("/api/history/{rid}")
def history_one(rid: str):
    with sqlite3.connect(DB) as c: r = c.execute("SELECT data FROM history WHERE id=?", (rid,)).fetchone()
    if not r: raise HTTPException(404, "Not found")
    return json.loads(r[0])

def _rm(res):
    for k, d in (("original",UP),("mask",MASKS),("overlay",OVER)): (d/Path(res["urls"][k]).name).unlink(missing_ok=True)

@app.delete("/api/history/{rid}")
def delete_one(rid: str):
    res = history_one(rid); _rm(res)
    with sqlite3.connect(DB) as c: c.execute("DELETE FROM history WHERE id=?", (rid,))
    return {"deleted": rid}

@app.delete("/api/history")
def clear():
    for r in history(): _rm(r)
    with sqlite3.connect(DB) as c: c.execute("DELETE FROM history")
    return {"cleared": True}


@app.post("/api/segment")
async def segment(file: UploadFile = File(...), model: str = Form("auto")):
    try:
        return await _segment(file, model)
    except HTTPException:
        raise
    except Exception as e:   # surface the real reason to the UI (and the console) instead of "Failed to fetch"
        import traceback; traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")
