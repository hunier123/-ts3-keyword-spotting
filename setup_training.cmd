@echo off
setlocal
pushd "%~dp0" || exit /b 1
echo [TS-3] Configuring local training in "%CD%"
if not exist "demo.py" (
    echo Extract the entire ZIP before running setup_training.cmd.
    goto failed
)
set "TS3_VENV=%CD%\.venv\Scripts\python.exe"
if exist "%TS3_VENV%" goto dependencies
if defined TS3_SETUP_PYTHON (
    "%TS3_SETUP_PYTHON%" -m venv .venv || goto failed
    goto dependencies
)
py -3.12 -m venv .venv 2>nul
if not errorlevel 1 goto dependencies
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" goto create_env
echo [TS-3] Installing Python 3.12 for the current Windows user.
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $file=Join-Path ([IO.Path]::GetTempPath()) ('ts3-python-'+[guid]::NewGuid()+'.exe'); try { Invoke-WebRequest -UseBasicParsing 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile $file; $signature=Get-AuthenticodeSignature -LiteralPath $file; if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'Python Software Foundation') { throw 'Python installer signature verification failed.' }; $install=Start-Process -FilePath $file -ArgumentList '/quiet InstallAllUsers=0 Include_launcher=0 PrependPath=0 Include_test=0' -PassThru -Wait -WindowStyle Hidden; if ($install.ExitCode -ne 0) { throw ('Python installer returned '+$install.ExitCode) } } finally { Remove-Item -LiteralPath $file -ErrorAction SilentlyContinue }"
if errorlevel 1 goto failed

:create_env
"%LocalAppData%\Programs\Python\Python312\python.exe" -m venv .venv || goto failed

:dependencies
"%TS3_VENV%" -c "import torch" >nul 2>&1
if not errorlevel 1 goto package_check
if /i "%~1"=="--cpu" goto cpu
nvidia-smi --query-gpu=name --format=csv,noheader >nul 2>&1
if errorlevel 1 goto cpu
echo [TS-3] NVIDIA GPU found. Installing the CUDA build of PyTorch.
"%TS3_VENV%" -m pip install --disable-pip-version-check torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto cpu
"%TS3_VENV%" -c "import torch,sys; sys.exit(not torch.cuda.is_available())"
if not errorlevel 1 goto package_check
echo [TS-3] CUDA unavailable with the current driver. Installing the CPU build.

:cpu
"%TS3_VENV%" -m pip install --disable-pip-version-check torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu || goto failed

:package_check
"%TS3_VENV%" -c "import numpy, scipy, matplotlib, onnx, onnxruntime" >nul 2>&1
if errorlevel 1 (
    echo [TS-3] Installing audio, plotting and ONNX dependencies.
    "%TS3_VENV%" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
)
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
echo [TS-3] Setup failed. Review the message above, then run setup_training.cmd again.
popd
pause
exit /b 1
