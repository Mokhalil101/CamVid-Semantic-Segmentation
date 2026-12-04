# CAMVISION — See the World in Segments.

**A Local Semantic Segmentation Platform Powered by Deep Learning.**

CAMVISION is a desktop-oriented semantic segmentation application built around custom-trained **U-Net** and **Encoder-Decoder** models using the **CamVid dataset**. It provides an interactive interface for uploading images, running segmentation inference, and exploring pixel-level predictions locally.

Built with **FastAPI, React, and PyTorch**, CAMVISION brings computer vision experimentation into an accessible application.

---

## Features

- **Dual Model Support:** Run inference using U-Net and Encoder-Decoder architectures.
- **Semantic Segmentation:** Classify every pixel into one of 11 semantic categories.
- **Interactive Web Interface:** Upload images and explore segmentation results through a React-based UI.
- **Model Lab:** Explore training metrics extracted from the original training logs.
- **Local Processing:** Run the application locally through a FastAPI backend.
- **GPU Support:** Automatically detects CUDA availability when a compatible PyTorch installation is available.

---

## Screenshots

### 1. Main Dashboard

![CAMVISION Main Dashboard](docs/screenshots/dashboard.png)

### 2. Image Upload & Segmentation

![CAMVISION Segmentation Results](docs/screenshots/segmentation.png)

### 3. Model Lab

![CAMVISION Model Lab](docs/screenshots/model-lab.png)

### 4. Segmentation Comparison

![CAMVISION Segmentation Comparison](docs/screenshots/comparison.png)

---

## Models & Dataset

CAMVISION uses models trained on the **CamVid semantic segmentation dataset**.

| Model | Checkpoint |
|---|---|
| U-Net | `unet_baseline.pth` |
| Encoder-Decoder | `encoder_decoder_baseline.pth` |

Both trained checkpoints are included in this repository under `backend/checkpoints/`.

## Semantic Classes

The segmentation pipeline predicts 11 classes:

`Sky` · `Building` · `Pole` · `Road` · `Pavement` · `Tree` · `SignSymbol` · `Fence` · `Car` · `Pedestrian` · `Bicyclist`

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV, NumPy |
| Model Architectures | U-Net, Encoder-Decoder |
| Dataset | CamVid |

## Project Structure

```text
CAMVISION/
├── backend/
│   ├── app/
│   │   ├── data/
│   │   │   └── training_metrics.json
│   │   ├── main.py
│   │   └── models.py
│   ├── checkpoints/
│   │   ├── unet_baseline.pth
│   │   └── encoder_decoder_baseline.pth
│   ├── requirements.txt
│   └── run.bat
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.ts
├── scripts/
│   └── launcher.cs
├── docs/
│   └── screenshots/
│       ├── dashboard.png
│       ├── segmentation.png
│       ├── model-lab.png
│       └── comparison.png
├── CAMVISION.exe
├── build_exe.bat
├── start.bat
├── stop.bat
└── README.md
```

## Installation & Requirements

Before running CAMVISION, make sure your system has:

- **Windows**
- **Python 3.10–3.14**
- **Node.js 18 or later**
- **npm** (included with Node.js)
- An internet connection for first-time dependency installation

> **Note:** `CAMVISION.exe` is a lightweight launcher, not a fully standalone executable. Python and Node.js must be installed on the machine.

## Getting Started

### Option 1 — Using CAMVISION.exe

1. Clone or download this repository.
2. Make sure Python and Node.js are installed.
3. Double-click `CAMVISION.exe`.
4. Wait for the backend and frontend to start.
5. Open the application in your browser.

### Option 2 — Using start.bat

1. Clone or download this repository.
2. Open the project folder.
3. Double-click `start.bat`.
4. On the first run, the script creates the Python virtual environment and installs the required dependencies.
5. Once the services start, open the application.

### Application URLs

| Service | URL |
|---|---|
| CAMVISION UI | [http://localhost:5173](http://localhost:5173) |
| FastAPI Swagger Docs | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| API Health Check | [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health) |

To stop the application, run `stop.bat`.

## Inference Pipeline

The preprocessing pipeline follows the same configuration used during model training:

1. Resize the input image to **512 × 384 (W × H)** using bilinear interpolation.
2. Normalize pixel values to the `[0, 1]` range.
3. Apply ImageNet mean and standard deviation normalization.
4. Run model inference.
5. Apply `argmax` across the 11 output classes to generate the predicted segmentation mask.
6. Resize the predicted mask back to the original image dimensions using nearest-neighbour interpolation.

## Model Lab & Training Metrics

Training metrics displayed in Model Lab are loaded from:

```text
backend/app/data/training_metrics.json
```

The file contains metrics parsed from the original notebook training logs.

## Troubleshooting

**1. The application cannot find a checkpoint**

- Verify that both `.pth` files exist inside `backend/checkpoints/`.
- Restart the backend after placing the checkpoint files.

**2. CUDA is unavailable**

- Check the API health endpoint: `http://127.0.0.1:8000/api/health`.
- Verify that your installed PyTorch build supports your CUDA environment.
- The application may run on CPU if CUDA is unavailable, although inference can be slower.

**3. Dependencies fail to install**

- Verify your Python and Node.js installations.
- Make sure you have an active internet connection during the first setup.
- Check the terminal windows for the specific installation error.

**4. The UI does not open**

- Make sure the backend and frontend startup processes are running.
- Check the terminal output for errors.
- Try opening `http://localhost:5173` manually.

## Building the Launcher

To rebuild the Windows launcher:

1. Run `build_exe.bat`.
2. The script uses the C# compiler available through Windows.
3. It generates `CAMVISION.exe` next to `start.bat`.

The launcher starts the application through the existing startup script. It does not bundle Python, Node.js, or the application dependencies.

## Project Information

| Detail | Description |
|---|---|
| Project | CAMVISION |
| Focus | Semantic Image Segmentation |
| Dataset | CamVid |
| Architectures | U-Net & Encoder-Decoder |
| Execution | Local Desktop Environment |
| Backend | FastAPI |
| Frontend | React |

---

<p align="center">

**CAMVISION — See the World in Segments.**

</p>
