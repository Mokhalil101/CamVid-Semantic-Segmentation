# CAMVISION — See the World in Segments.
Local semantic-segmentation app for your CamVid U-Net / Encoder-Decoder (FastAPI + React).

## Required files (copy from your notebook's working folder)
- `backend/checkpoints/unet_baseline.pth` (already included)
- `backend/checkpoints/encoder_decoder_baseline.pth` (already included)

## Run
Double-click `start.bat` (first run installs dependencies). UI: http://localhost:5173 · API: http://127.0.0.1:8000/docs. Stop with `stop.bat`.

## Notes
- Preprocessing replicates training: resize to 512x384 (W x H, bilinear, aspect ratio not preserved), /255, ImageNet mean/std, argmax over 11 classes; mask resized back with nearest-neighbour.
- 11 classes: Sky, Building, Pole, Road, Pavement, Tree, SignSymbol, Fence, Car, Pedestrian, Bicyclist.
- Model Lab metrics come from `backend/app/data/training_metrics.json`, parsed from the notebook's training log.
- Troubleshooting: if the UI says "no checkpoint", place the .pth file and restart the API window. `/api/health` shows CUDA status.

## CAMVISION.exe
Run `build_exe.bat` once (uses the C# compiler built into Windows, no downloads). It creates `CAMVISION.exe` next to `start.bat`; double-click it to launch the app. It needs Python and Node.js installed, same as start.bat.
