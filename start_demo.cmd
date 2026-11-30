@echo off
setlocal
pushd "%~dp0" || exit /b 1

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u demo.py %*
    goto done
)

set "TS3_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%TS3_PYTHON%" if exist ".torch-deps\torch\__init__.py" if exist ".local-deps\scipy\__init__.py" goto bundled
python -u demo.py %*
goto done

:bundled
set "PYTHONPATH=%CD%\.torch-deps;%CD%\.local-deps"
if exist ".cuda-deps\torch\lib\torch_cuda.dll" set "PYTHONPATH=%CD%\.cuda-deps;%PYTHONPATH%"
"%TS3_PYTHON%" -u demo.py %*

:done
set "TS3_EXIT_CODE=%ERRORLEVEL%"
popd
if not "%TS3_EXIT_CODE%"=="0" pause
exit /b %TS3_EXIT_CODE%
