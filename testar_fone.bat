@echo off
rem Teste do protetor: a camera verifica o fone o tempo todo, sem precisar de barulho.
rem Fique de frente para a webcam, coloque e tire o fone de concha. q ou Esc encerra.
rem s salva a tela atual em saidas\capturas (fotos para o artigo).
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\05_demo_camera.py --microfone --exclusivo --modelo auto --testar-protetor
pause
