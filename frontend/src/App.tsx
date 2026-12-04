import { useEffect, useState } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line, Legend, Cell, CartesianGrid } from "recharts";
import { LayoutDashboard, ScanSearch, BarChart3, ZoomIn, ZoomOut, FlaskConical, History as HistIcon, Download, Upload, Trash2 } from "lucide-react";

const API = "http://127.0.0.1:8000";
const api = async (u: string, o?: any) => {
  const r = await fetch(API + u, o);
  if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.detail || r.statusText); }
  return r.json();
};
const rgb = (c: number[]) => `rgb(${c.join(",")})`;
const NAMES: any = { unet: "U-Net", encoder_decoder: "Encoder-Decoder" };
const Card = ({ children, className = "" }: any) => <div className={`bg-card border border-line rounded-xl shadow-sm p-6 ${className}`}>{children}</div>;
const Stat = ({ k, v }: any) => <Card><div className="text-xs uppercase tracking-widest text-ink2">{k}</div><div className="font-serif text-2xl mt-2 text-dark">{v}</div></Card>;

async function save(url: string, name: string) {
  const b = await (await fetch(API + url)).blob(); const a = document.createElement("a");
  a.href = URL.createObjectURL(b); a.download = name; a.click(); URL.revokeObjectURL(a.href);
}

export default function App() {
  const [page, setPage] = useState("dashboard");
  const [health, setHealth] = useState<any>(null); const [models, setModels] = useState<any[]>([]);
  const [down, setDown] = useState(false); const [metrics, setMetrics] = useState<any>(null); const [hist, setHist] = useState<any[] | null>(null);
  const [result, setResult] = useState<any>(null); const [toast, setToast] = useState("");
  const say = (m: string) => { setToast(m); setTimeout(() => setToast(""), 3500); };
  const refresh = () => api("/api/history").then(setHist).catch(() => setHist([]));
  useEffect(() => {
    api("/api/health").then(setHealth).catch(() => setDown(true));
    api("/api/models").then(setModels).catch(() => {}); api("/api/models/metrics").then(setMetrics).catch(() => {}); refresh();
  }, []);
  const nav = [["dashboard", "Dashboard", LayoutDashboard], ["studio", "Studio", ScanSearch], ["analysis", "Class Analysis", BarChart3], ["lab", "Model Lab", FlaskConical], ["history", "History", HistIcon]];
  const avg = hist?.length ? (hist.reduce((s, h) => s + h.inference_ms, 0) / hist.length).toFixed(0) + " ms" : "—";

  return (
    <div className="min-h-screen flex">
      <aside className="w-60 bg-bg2 border-r border-line p-6 hidden md:block">
        <div className="font-serif text-2xl text-dark">CAMVISION</div><div className="text-xs text-ink2 mb-8">See the World in Segments.</div>
        {nav.map(([id, label, Icon]: any) => (
          <button key={id} onClick={() => setPage(id)} className={`flex items-center gap-3 w-full px-3 py-2.5 rounded-lg mb-1 text-sm transition ${page === id ? "bg-brown text-card" : "text-brown hover:bg-line"}`}>
            <Icon size={17} />{label}</button>))}
      </aside>
      <main key={page} className="flex-1 p-8 max-w-6xl fade">
        {down && <div className="mb-6 p-4 rounded-lg bg-bg2 border border-line text-sm">Cannot reach the backend on 127.0.0.1:8000. Check the "CAMVISION API" window for errors, then <button className="underline" onClick={() => location.reload()}>retry</button>.</div>}
        {page === "dashboard" && <Dashboard {...{ health, models, hist, avg, setPage, setResult }} />}
        {page === "studio" && <Studio {...{ models, result, setResult, say, refresh }} />}
        {page === "analysis" && <Card><h1 className="font-serif text-3xl text-dark mb-4">Class Analysis</h1>{result ? <ClassPanel result={result} /> : <div className="text-ink2">Run a segmentation in the Studio or open one from History to see its class distribution.</div>}</Card>}
        {page === "lab" && <Lab {...{ metrics, models }} />}
        {page === "history" && <HistoryPage {...{ hist, refresh, setResult, setPage, say }} />}
      </main>
      {toast && <div className="fixed bottom-6 right-6 bg-dark text-card px-5 py-3 rounded-lg shadow-lg text-sm">{toast}</div>}
    </div>
  );
}

function Dashboard({ health, models, hist, avg, setPage, setResult }: any) {
  const active = models.find((m: any) => m.id === "unet" && m.loaded) || models.find((m: any) => m.loaded);
  return (<div>
    <h1 className="font-serif text-4xl text-dark">Welcome to CAMVISION</h1>
    <p className="text-ink2 mt-2 max-w-xl">Upload a street image and see pixel-level predictions from your trained CamVid models, running entirely on this machine.</p>
    <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mt-8">
      <Stat k="Images processed" v={hist ? hist.length : "…"} /><Stat k="Active model" v={active ? active.name : "None loaded"} />
      <Stat k="Device" v={health ? health.device : "…"} /><Stat k="Avg inference" v={avg} /></div>
    <button className="btn mt-8" onClick={() => setPage("studio")}>Start new segmentation</button>
    <h2 className="font-serif text-xl mt-10 mb-3">Recent analyses</h2>
    {!hist ? <div className="sk h-16" /> : hist.length === 0 ? <Card className="text-ink2">No analyses yet — open the Studio to run your first one.</Card> :
      hist.slice(0, 5).map(h => <Card key={h.id} className="mb-2 !p-4 flex justify-between cursor-pointer hover:bg-bg2" >
        <span onClick={() => { setResult(h); setPage("studio"); }}>{h.filename}</span><span className="text-ink2 text-sm">{NAMES[h.model]} · {h.inference_ms} ms</span></Card>)}
  </div>);
}

function Studio({ models, result, setResult, say, refresh }: any) {
  const [file, setFile] = useState<File | null>(null); const [prev, setPrev] = useState(""); const [arch, setArch] = useState("unet"); const [cmp, setCmp] = useState<any>(null);
  const [busy, setBusy] = useState(false); const [view, setView] = useState("overlay"); const [pos, setPos] = useState(50); const [zoom, setZoom] = useState(1);
  const pick = (f?: File) => {
    if (!f) return;
    if (!/\.(jpe?g|png)$/i.test(f.name)) return say("Only JPG, JPEG or PNG files are supported.");
    setFile(f); setPrev(URL.createObjectURL(f)); setResult(null); setCmp(null);
  };
  const run = async () => {
    if (!file) return; setBusy(true); setCmp(null);
    const one = (m: string) => { const fd = new FormData(); fd.append("file", file); fd.append("model", m); return api("/api/segment", { method: "POST", body: fd }); };
    try {
      if (arch === "compare") { const a = await one("unet"); const b = await one("encoder_decoder"); setResult(a); setCmp(b); }
      else setResult(await one(arch));
      refresh(); say("Segmentation complete");
    } catch (e: any) { say(e.message); } finally { setBusy(false); }
  };
  const u = (k: string) => API + result.urls[k];
  const img = (src: string, z = zoom) => <div className="overflow-auto max-h-[65vh] rounded-lg"><img src={src} className="rounded-lg" style={{ width: `${z * 100}%`, maxWidth: "none" }} /></div>;
  return (<div>
    <h1 className="font-serif text-3xl text-dark mb-6">Segmentation Studio</h1>
    {!result && <Card>
      <label onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); pick(e.dataTransfer.files[0]); }}
        className="block border-2 border-dashed border-muted rounded-xl p-10 text-center cursor-pointer hover:bg-bg transition">
        <Upload className="mx-auto text-accent mb-3" /><div>Drop a street image here or <span className="underline">browse</span></div>
        <div className="text-xs text-ink2 mt-1">JPG, JPEG, PNG · up to 15 MB</div>
        <input type="file" accept=".jpg,.jpeg,.png" hidden onChange={e => pick(e.target.files?.[0])} /></label>
      {prev && <div className="mt-6 grid md:grid-cols-2 gap-6"><img src={prev} className="rounded-lg" />
        <div className="space-y-4"><div className="text-sm text-ink2">{file!.name} · {(file!.size / 1024).toFixed(0)} KB</div>
          <select value={arch} onChange={e => setArch(e.target.value)} className="w-full border border-line rounded-lg p-2.5 bg-card">
            <option value="compare" disabled={models.filter((m: any) => m.loaded).length < 2}>Compare both models</option>
            {models.map((m: any) => <option key={m.id} value={m.id} disabled={!m.loaded}>{m.name}{m.loaded ? "" : " (no checkpoint)"}</option>)}</select>
          <button className="btn w-full" disabled={busy} onClick={run}>{busy ? "Analyzing…" : "Start Segmentation"}</button>
          {busy && <div className="h-1.5 bg-bg2 rounded overflow-hidden"><div className="h-full w-1/3 bg-accent animate-pulse" /></div>}</div></div>}
    </Card>}
    {result && <>
      <div className="flex flex-wrap gap-2 mb-4 items-center">
        {["original", "mask", "overlay", "side-by-side", "compare"].map(v => <button key={v} onClick={() => setView(v)} className={`btn2 ${view === v ? "!bg-brown !text-card" : ""}`}>{v}</button>)}
        <button className="btn2" onClick={() => setZoom(Math.max(1, zoom - 0.25))}><ZoomOut size={14} /></button><span className="text-sm w-12 text-center">{Math.round(zoom * 100)}%</span><button className="btn2" onClick={() => setZoom(Math.min(4, zoom + 0.25))}><ZoomIn size={14} /></button><button className="btn2" onClick={() => setZoom(1)}>Fit</button>
        <button className="btn2 ml-auto" onClick={() => { setResult(null); setCmp(null); setFile(null); setPrev(""); }}>New image</button></div>
      <Card>
        {view === "side-by-side" ? <div className="grid md:grid-cols-2 gap-3">{img(u("original"))}{img(u("overlay"))}</div>
          : view === "compare" ? <div className="relative"><div>{img(u("original"), 1)}</div>
            <div className="absolute inset-0" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}>{img(u("overlay"), 1)}</div>
            <input type="range" value={pos} onChange={e => setPos(+e.target.value)} className="w-full mt-3" /></div>
            : img(u(view))}
        <div className="flex flex-wrap gap-2 mt-4 items-center">
          {["original", "mask", "overlay"].map(k => <button key={k} className="btn2 flex gap-2 items-center" onClick={() => save(result.urls[k], `${k}_${result.filename}.png`)}><Download size={14} />{k}</button>)}
          <span className="ml-auto text-sm text-ink2">{NAMES[result.model]} · {result.device} · {result.inference_ms} ms · {result.width}×{result.height}</span></div>
      </Card>
      {cmp && <ComparePanel a={result} b={cmp} u={API} />}
      <div className="mt-8"><ClassPanel result={result} /></div></>}
  </div>);
}

function ClassPanel({ result }: any) {
  return (<div>
      <h2 className="font-serif text-xl mb-1">Class distribution</h2>
      <p className="text-xs text-ink2 mb-3">Share of predicted pixels per class — not confidence scores.</p>
      <div className="grid lg:grid-cols-2 gap-4">
        <Card>{result.classes.map((c: any) => <div key={c.id} className="mb-3">
          <div className="flex justify-between text-sm"><span className="flex items-center gap-2"><i className="w-3 h-3 rounded-sm inline-block" style={{ background: rgb(c.color) }} />{c.name}</span>
            <span className="text-ink2">{c.pixels.toLocaleString()} px · {c.percent}%</span></div>
          <div className="h-2 bg-bg2 rounded mt-1"><div className="h-2 rounded" style={{ width: `${c.percent}%`, background: rgb(c.color) }} /></div></div>)}</Card>
        <Card><ResponsiveContainer width="100%" height={300}><BarChart data={result.classes}><XAxis dataKey="name" tick={{ fontSize: 11 }} /><YAxis unit="%" />
          <Tooltip formatter={(v: any) => `${v}%`} /><Bar dataKey="percent" radius={[4, 4, 0, 0]}>{result.classes.map((c: any) => <Cell key={c.id} fill={rgb(c.color)} />)}</Bar></BarChart></ResponsiveContainer></Card>
      </div>
  </div>);
}

function ComparePanel({ a, b, u }: any) {
  const all = [...a.classes, ...b.classes];
  const ids = Array.from(new Set(all.map((c: any) => c.id))).sort((x: any, y: any) => x - y);
  const pct = (r: any, id: number) => r.classes.find((c: any) => c.id === id)?.percent ?? 0;
  const data = ids.map((id: any) => ({ name: all.find((c: any) => c.id === id).name, [NAMES[a.model]]: pct(a, id), [NAMES[b.model]]: pct(b, id) }));
  return (<div className="mt-8"><h2 className="font-serif text-xl mb-1">Model comparison</h2>
    <p className="text-xs text-ink2 mb-3">Same image, both models. An uploaded image has no ground truth, so this shows how the predictions differ, not which one is correct.</p>
    <div className="grid md:grid-cols-3 gap-3">
      {[["Original", a.urls.original, ""], [NAMES[a.model], a.urls.overlay, `${a.inference_ms} ms`], [NAMES[b.model], b.urls.overlay, `${b.inference_ms} ms`]].map(([t, src, m]: any) =>
        <Card key={t} className="!p-3"><img src={u + src} className="rounded-lg w-full" /><div className="text-sm mt-2 flex justify-between"><b>{t}</b><span className="text-ink2">{m}</span></div></Card>)}</div>
    <Card className="mt-4"><div className="text-sm mb-2">Predicted pixel share per class (%)</div><ResponsiveContainer width="100%" height={280}><BarChart data={data}><CartesianGrid stroke="#DED2C1" /><XAxis dataKey="name" tick={{ fontSize: 11 }} /><YAxis /><Tooltip /><Legend />
      <Bar dataKey={NAMES[a.model]} fill="#5B4033" radius={[4, 4, 0, 0]} /><Bar dataKey={NAMES[b.model]} fill="#B89B7D" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer></Card></div>);
}

function Lab({ metrics, models }: any) {
  if (!metrics) return <div className="sk h-40" />;
  const keys = Object.keys(metrics); const COL: any = { unet: "#5B4033", encoder_decoder: "#B89B7D" };
  const rows = metrics[keys[0]].epochs.map((_: any, i: number) => { const r: any = { epoch: i + 1 }; keys.forEach(k => { const e = metrics[k].epochs[i]; r[k + "_mIoU"] = e.mIoU; r[k + "_val"] = e.val_loss; r[k + "_train"] = e.train_loss; }); return r; });
  const chart = (title: string, suf: string) => <Card><div className="text-sm mb-2">{title}</div><ResponsiveContainer width="100%" height={240}><LineChart data={rows}><CartesianGrid stroke="#DED2C1" /><XAxis dataKey="epoch" /><YAxis domain={["auto", "auto"]} /><Tooltip /><Legend />
    {keys.map(k => <Line key={k} dot={false} name={NAMES[k]} dataKey={k + suf} stroke={COL[k]} strokeWidth={2} />)}</LineChart></ResponsiveContainer></Card>;
  return (<div>
    <h1 className="font-serif text-3xl text-dark mb-2">Model Laboratory</h1>
    <p className="text-xs text-ink2 mb-6">Historical validation metrics parsed from your notebook's training log (100 val images). They do not describe the image you upload.</p>
    <div className="grid md:grid-cols-2 gap-4 mb-6">{keys.map(k => { const m = metrics[k], f = m.final, ld = models.find((x: any) => x.id === k); return <Card key={k}>
      <div className="font-serif text-xl">{NAMES[k]} <span className="text-xs font-sans text-ink2">{ld?.loaded ? "• loaded" : "• no checkpoint"}</span></div>
      <div className="grid grid-cols-2 gap-2 mt-3 text-sm text-ink2"><div>Final mIoU <b className="text-ink">{(f.mIoU * 100).toFixed(2)}%</b></div><div>Best mIoU <b className="text-ink">{(m.best.mIoU * 100).toFixed(2)}% @ ep {m.best.epoch}</b></div>
        <div>Pixel acc <b className="text-ink">{(f.pix_acc * 100).toFixed(2)}%</b></div><div>Val loss <b className="text-ink">{f.val_loss}</b></div>
        <div>Train loss <b className="text-ink">{f.train_loss}</b></div><div>Duration <b className="text-ink">{(m.total_seconds / 60).toFixed(0)} min</b></div></div></Card>; })}</div>
    <div className="grid lg:grid-cols-2 gap-4">{chart("Validation mIoU", "_mIoU")}{chart("Validation loss", "_val")}{chart("Training loss", "_train")}
      <Card><div className="text-sm mb-2">Training duration (min)</div><ResponsiveContainer width="100%" height={240}><BarChart data={keys.map(k => ({ name: NAMES[k], min: +(metrics[k].total_seconds / 60).toFixed(1) }))}><XAxis dataKey="name" /><YAxis /><Tooltip /><Bar dataKey="min" fill="#9A7559" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer></Card></div>
  </div>);
}

function HistoryPage({ hist, refresh, setResult, setPage, say }: any) {
  const del = async (id: string) => { if (confirm("Delete this analysis and its files?")) { await api(`/api/history/${id}`, { method: "DELETE" }); refresh(); say("Deleted"); } };
  const clear = async () => { if (confirm("Clear ALL history and saved images?")) { await api("/api/history", { method: "DELETE" }); refresh(); say("History cleared"); } };
  return (<div>
    <div className="flex justify-between items-center mb-6"><h1 className="font-serif text-3xl text-dark">Analysis History</h1>
      {!!hist?.length && <button className="btn2" onClick={clear}>Clear all</button>}</div>
    {!hist ? <div className="sk h-24" /> : hist.length === 0 ? <Card className="text-ink2">Nothing here yet. Completed segmentations are saved locally and appear here.</Card> :
      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">{hist.map((h: any) => <Card key={h.id} className="!p-3">
        <img src={API + h.urls.overlay} className="rounded-lg w-full h-36 object-cover cursor-pointer" onClick={() => { setResult(h); setPage("studio"); }} />
        <div className="mt-2 text-sm truncate">{h.filename}</div>
        <div className="flex justify-between text-xs text-ink2 mt-1"><span>{NAMES[h.model]} · {h.inference_ms} ms · {h.created.replace("T", " ")}</span>
          <button onClick={() => del(h.id)}><Trash2 size={15} /></button></div></Card>)}</div>}
  </div>);
}
