@echo off
rem Launches retrain_mixed_original_split.py on the GPU using the PyTorch conda environment.
rem Safe to re-run: the script resumes from the last finished epoch. Add --restart to start over.
cd /d "%~dp0"
rem Set PY to the python.exe of the conda environment created from environment.yml.
if not defined PY set PY=python
"%PY%" -c "import torch; print('PyTorch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU - would run on CPU')"
"%PY%" -u retrain_mixed_original_split.py %*
echo.
pause
