@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "UV_HTTP_TIMEOUT=300"
set "UV=runtime\bootstrap\bin\uv.exe"
set "PY=.venv\Scripts\python.exe"
if not exist "%UV%" (
    python -m pip install --target runtime\bootstrap uv || goto fail
)
if not exist "%PY%" (
    "%UV%" venv --python 3.11 .venv || goto fail
)
"%UV%" pip install --python "%PY%" -r requirements.txt || goto fail
"%PY%" -u tools\fetch_models.py || goto fail
echo Ready. Start run.bat.
exit /b 0
:fail
echo Setup failed. See the error above.
pause
exit /b 1
