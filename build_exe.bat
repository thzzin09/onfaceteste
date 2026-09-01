@echo off
REM ============================================================================
REM  ON-FACE — Script de build do executável (Windows)
REM ============================================================================
REM  Pré-requisitos antes de rodar este .bat:
REM    1. pip install -r requirements.txt
REM    2. pip install pyinstaller
REM    3. A pasta "models\buffalo_l" já deve conter os 5 arquivos .onnx
REM       (baixe manualmente em:
REM        https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip)
REM ============================================================================

if not exist "models\buffalo_l\det_10g.onnx" (
    echo [ERRO] Modelo nao encontrado em models\buffalo_l\
    echo Baixe e extraia o buffalo_l.zip nessa pasta antes de continuar.
    pause
    exit /b 1
)

where pyinstaller >nul 2>nul
if errorlevel 1 (
    echo [ERRO] O comando 'pyinstaller' nao foi encontrado.
    echo Instale primeiro com:  pip install pyinstaller
    pause
    exit /b 1
)

echo [ON-FACE] Gerando executavel com PyInstaller...
REM --collect-all garante que módulos carregados dinamicamente pelo
REM InsightFace/ONNXRuntime (que costumam causar o app abrir e fechar
REM sozinho logo em seguida) sejam incluídos no pacote final.
pyinstaller --onefile --name ON-FACE --add-data "models;models" ^
    --collect-all insightface ^
    --collect-all onnxruntime ^
    --collect-all cv2 ^
    --hidden-import=insightface.model_zoo ^
    --hidden-import=insightface.model_zoo.model_zoo ^
    on_face.py

if errorlevel 1 (
    echo.
    echo [ERRO] O PyInstaller falhou. Veja as mensagens acima para o motivo.
    pause
    exit /b 1
)

if not exist "dist\ON-FACE.exe" (
    echo.
    echo [ERRO] O build terminou mas dist\ON-FACE.exe nao foi encontrado.
    pause
    exit /b 1
)

echo.
echo [ON-FACE] Build concluido. Executavel em: dist\ON-FACE.exe
echo Distribua apenas esse arquivo — o modelo ja esta embutido, sem downloads.
pause
