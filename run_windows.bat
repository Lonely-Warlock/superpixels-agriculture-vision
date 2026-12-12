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
set "VPY=.venv\Scripts\python.exe"

if not exist .venv\.deps_ok (
  echo Instalando dependencias, so na primeira vez. Pode levar alguns minutos ...
  "%VPY%" -m pip install --upgrade pip
  "%VPY%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Falha ao instalar as dependencias. Verifique a conexao com a internet.
    pause
    exit /b 1
  )
  echo ok> .venv\.deps_ok
)

REM chama o Python do .venv direto: continua funcionando se a pasta for movida
"%VPY%" -m streamlit run app.py %*
pause
