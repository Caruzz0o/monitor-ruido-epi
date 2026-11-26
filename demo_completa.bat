@echo off
rem Demo completa: microfone + webcam. A camera so verifica o protetor quando o ruido
rem passa de 85 dB(A) por 1 s. q ou Esc encerra; c calibra o microfone (digite o valor aqui);
rem s salva a tela atual em saidas\capturas.
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\05_demo_camera.py --microfone --exclusivo --modelo auto --tempo-liga 1
pause
