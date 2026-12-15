@echo off
REM ---------------------------------------------------------------------------
REM  Windows setup for the inpainting hackathon starter kit.
REM  Double-click this file, or run it from a terminal in this folder.
REM
REM  - If conda (Anaconda / Miniconda / Miniforge) is installed, it creates the
REM    conda environment "hackathon" from environment.yml.
REM  - Otherwise it creates a local Python environment in the folder .venv
REM    from requirements.txt.
REM  Then it registers the Jupyter kernel and runs check_setup.py.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

where conda >nul 2>nul && goto USE_CONDA

REM "python --version" (not just "where") skips the Microsoft Store placeholder
python --version >nul 2>nul && (set "PY=python" & goto USE_VENV)
py -3 --version >nul 2>nul && (set "PY=py -3" & goto USE_VENV)

echo.
echo [ERROR] Neither conda nor Python was found.
echo Install Miniforge (https://github.com/conda-forge/miniforge) or Python 3.11
echo (https://www.python.org/downloads/ - tick "Add python.exe to PATH"), then run this again.
pause
exit /b 1

:USE_CONDA
echo === Using conda: environment "hackathon" ===
call conda env list | findstr /b /c:"hackathon " >nul
if %errorlevel%==0 (
    call conda env update -n hackathon -f environment.yml --prune || goto FAIL
) else (
    call conda env create -f environment.yml || goto FAIL
)
call conda run -n hackathon python -m ipykernel install --user --name hackathon --display-name "Python (hackathon)" || goto FAIL
call conda run -n hackathon python check_setup.py || goto FAIL
echo.
echo Done. Every time you work on the project, first run:   conda activate hackathon
echo Then start Jupyter with:                                jupyter lab
goto END

:USE_VENV
echo === conda not found: creating a local environment in .venv with %PY% ===
if not exist .venv\Scripts\python.exe ( %PY% -m venv .venv || goto FAIL )
call .venv\Scripts\python -m pip install --upgrade pip || goto FAIL
call .venv\Scripts\python -m pip install -r requirements.txt || goto FAIL
call .venv\Scripts\python -m ipykernel install --user --name hackathon --display-name "Python (hackathon)" || goto FAIL
call .venv\Scripts\python check_setup.py || goto FAIL
echo.
echo Done. Every time you work on the project, first run:   .venv\Scripts\activate
echo Then start Jupyter with:                                jupyter lab
goto END

:FAIL
echo.
echo [ERROR] Setup did not finish. Read the message above, or see "Setup" in README.md.
pause
exit /b 1

:END
pause
endlocal
