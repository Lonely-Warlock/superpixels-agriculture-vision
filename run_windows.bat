@echo off
REM Prepara um ambiente virtual e abre a interface no navegador (Windows).
REM Uso: clique duas vezes neste arquivo, ou rode run_windows.bat no Prompt de Comando.
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
  set "PY=py -3"
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python 3 nao encontrado. Instale pelo python.org marcando "Add python.exe to PATH".
    echo Sem Python, use a demonstracao offline: superpixels_demo_offline.html
    pause
    exit /b 1
  )
  set "PY=python"
)

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
  echo E preciso Python 3.10 ou mais recente.
  pause
  exit /b 1
)

if not exist .venv (
  echo Criando ambiente virtual em .venv ...
  %PY% -m venv .venv
)
call .venv\Scripts\activate.bat

if not exist .venv\.deps_ok (
  echo Instalando dependencias, so na primeira vez. Pode levar alguns minutos ...
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Falha ao instalar as dependencias. Verifique a conexao com a internet.
    pause
    exit /b 1
  )
  echo ok> .venv\.deps_ok
)

streamlit run app.py %*
pause
