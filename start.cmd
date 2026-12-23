@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
set "PY=%ROOT%.runtime\Scripts\python.exe"
if exist "%PY%" goto run
set "URL=https://files.pythonhosted.org/packages/11/0b/50e13ebc1eedb36d88524b7740f78351be33213073e3faf81ac8925d0c6e/uv-0.9.18-py3-none-win_amd64.whl"
set "HASH=c82b0e2e36b33e2146fba5f0ae6906b9679b3b5fe6a712e5d624e45e441e58e9"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" (
    set "URL=https://files.pythonhosted.org/packages/8c/d4/0bf338d863a3d9e5545e268d77a8e6afdd75d26bffc939603042f2e739f9/uv-0.9.18-py3-none-win_arm64.whl"
    set "HASH=4c4ce0ed080440bbda2377488575d426867f94f5922323af6d4728a1cd4d091d"
)
set "STAGE=%TEMP%\timelapse-uv-%RANDOM%-%RANDOM%"
mkdir "%STAGE%" || exit /b 1
"%SystemRoot%\System32\curl.exe" --retry 2 -fsSL "%URL%" -o "%STAGE%\uv.zip" || goto failed
"%SystemRoot%\System32\certutil.exe" -hashfile "%STAGE%\uv.zip" SHA256 | "%SystemRoot%\System32\findstr.exe" /i /x "%HASH%" >nul || goto failed
"%SystemRoot%\System32\tar.exe" -xf "%STAGE%\uv.zip" -C "%STAGE%" uv-0.9.18.data/scripts/uv.exe || goto failed
"%STAGE%\uv-0.9.18.data\scripts\uv.exe" venv --no-config --seed --python 3.12 "%ROOT%.runtime" || goto failed
del /q "%STAGE%\uv.zip" "%STAGE%\uv-0.9.18.data\scripts\uv.exe"
rmdir "%STAGE%\uv-0.9.18.data\scripts"
rmdir "%STAGE%\uv-0.9.18.data"
rmdir "%STAGE%"
:run
"%PY%" "%ROOT%scripts\timelapse.py" %*
exit /b %errorlevel%
:failed
echo Python setup failed. Check PyPI, GitHub, curl.exe and tar.exe. 1>&2
exit /b 1
