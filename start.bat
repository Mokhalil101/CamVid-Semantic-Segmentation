@echo off
cd /d "%~dp0"
where python >nul 2>&1 || (echo [ERROR] Python not found. Install Python 3.10-3.14 and retry. & pause & exit /b 1)
where node >nul 2>&1 || (echo [ERROR] Node.js not found. Install Node 18+ and retry. & pause & exit /b 1)
if not exist backend\.venv\Scripts\python.exe (echo Creating virtual environment... & python -m venv backend\.venv)
set PY=%~dp0backend\.venv\Scripts\python.exe

"%PY%" -c "import torch" >nul 2>&1 && goto torch_ok
echo Installing PyTorch ^(one time, about 2-3 GB^)...
for %%C in (cu126 cu128 cu130) do (
  echo Trying PyTorch build %%C ...
  "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/%%C
  "%PY%" -c "import torch" >nul 2>&1 && goto torch_ok
)
echo [ERROR] Could not install PyTorch. Check your internet connection and that Python is 3.10-3.14 ^(python --version^).
pause & exit /b 1

:torch_ok
"%PY%" -c "import fastapi,cv2,PIL,multipart" >nul 2>&1 || "%PY%" -m pip install -r backend\requirements.txt
"%PY%" -c "import torch;print('PyTorch',torch.__version__,'| CUDA available:',torch.cuda.is_available())"
"%PY%" -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" || echo [WARNING] CUDA not available - the app will run on CPU. Update your NVIDIA driver if you want the GPU.
if not exist frontend\node_modules (echo Installing frontend packages... & pushd frontend & call npm install & popd)
start "CAMVISION API" cmd /k call "%~dp0backend\run.bat"
start "CAMVISION UI" cmd /k "cd /d %~dp0frontend && npm run dev"
timeout /t 7 >nul
start http://localhost:5173
