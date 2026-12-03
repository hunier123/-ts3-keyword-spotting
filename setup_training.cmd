@echo off
setlocal EnableExtensions
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
pushd "%~dp0" || exit /b 1
echo [TS-3] Configuring local training in "%CD%"
if not exist "demo.py" (
    set "TS3_STAGE=Extract ZIP"
    echo Extract the entire ZIP before running setup_training.cmd.
    goto failed
)
set "TS3_VENV=%CD%\.venv\Scripts\python.exe"
set "TS3_STAGE=Python environment"
echo [1/3] Checking the project Python environment.
if exist "%TS3_VENV%" (
    "%TS3_VENV%" -c "import sys" >nul 2>&1
    if not errorlevel 1 goto dependencies
    echo [TS-3] Existing environment is incomplete. Rebuilding its Python launcher.
)
if defined TS3_SETUP_PYTHON (
    "%TS3_SETUP_PYTHON%" -m venv .venv || goto failed
    goto dependencies
)
py -3.13 -m venv .venv 2>nul
if not errorlevel 1 goto dependencies
py -3.12 -m venv .venv 2>nul
if not errorlevel 1 goto dependencies
if exist "%LocalAppData%\Programs\Python\Python313\python.exe" goto create_env
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    "%LocalAppData%\Programs\Python\Python312\python.exe" -m venv .venv || goto failed
    goto dependencies
)
echo [TS-3] Installing Python 3.13 for the current Windows user.
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $file=Join-Path ([IO.Path]::GetTempPath()) ('ts3-python-'+[guid]::NewGuid()+'.exe'); try { Invoke-WebRequest -UseBasicParsing 'https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe' -OutFile $file; $signature=Get-AuthenticodeSignature -LiteralPath $file; if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'Python Software Foundation') { throw 'Python installer signature verification failed.' }; $install=Start-Process -FilePath $file -ArgumentList '/quiet InstallAllUsers=0 Include_launcher=0 PrependPath=0 Include_test=0' -PassThru -Wait -WindowStyle Hidden; if ($install.ExitCode -ne 0) { throw ('Python installer returned '+$install.ExitCode) } } finally { Remove-Item -LiteralPath $file -ErrorAction SilentlyContinue }"
if errorlevel 1 goto failed

:create_env
"%LocalAppData%\Programs\Python\Python313\python.exe" -m venv .venv || goto failed

:dependencies
set "TS3_STAGE=PyTorch installation"
echo [2/3] Checking CPU and optional NVIDIA acceleration.
if /i "%~1"=="--cpu" (
    "%TS3_VENV%" -c "import torch,sys; sys.exit(torch.version.cuda is not None)" >nul 2>&1
    if errorlevel 1 goto cpu
    goto package_check
)
"%TS3_VENV%" -c "import torch; print('PyTorch '+torch.__version__)" 2>nul
if not errorlevel 1 goto package_check
nvidia-smi --query-gpu=name --format=csv,noheader >nul 2>&1
if errorlevel 1 goto cpu
echo [TS-3] NVIDIA GPU found. Installing the CUDA build of PyTorch.
"%TS3_VENV%" -m pip install --disable-pip-version-check torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto cpu
"%TS3_VENV%" -c "import torch; x=torch.ones(16,device='cuda'); print(torch.cuda.get_device_name(0),float((x*x).sum()))"
if not errorlevel 1 goto package_check
echo [TS-3] A CUDA operation failed. Switching to the CPU build.

:cpu
"%TS3_VENV%" -m pip install --disable-pip-version-check torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu || goto failed

:package_check
set "TS3_STAGE=Audio and model dependencies"
echo [3/3] Checking audio, charts and model export dependencies.
"%TS3_VENV%" -c "import numpy, scipy, matplotlib, onnx, onnxruntime" >nul 2>&1
if errorlevel 1 (
    echo [TS-3] Installing audio, plotting and ONNX dependencies.
    "%TS3_VENV%" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
)
"%TS3_VENV%" -c "import torch, numpy, scipy, matplotlib, onnx, onnxruntime; print('[TS-3] Environment ready: PyTorch '+torch.__version__)" || goto failed
if /i "%~1"=="--setup-only" goto ready
if /i "%~2"=="--setup-only" goto ready
echo [TS-3] Opening the full training page. Keep this window open.
call start_demo.cmd --open-browser
set "TS3_SETUP_EXIT=%ERRORLEVEL%"
popd
exit /b %TS3_SETUP_EXIT%

:ready
echo [TS-3] Setup complete.
popd
exit /b 0

:failed
echo [TS-3] Failed step: %TS3_STAGE%
echo [TS-3] Check the message above, then rerun this file. Existing downloads can be reused.
popd
pause
exit /b 1
