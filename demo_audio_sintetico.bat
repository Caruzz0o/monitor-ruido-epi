@echo off
rem Demo com o audio sintetico (resposta conhecida): o ruido passa de 85 dB(A) em cerca de 20 s.
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\05_demo_camera.py --inicio 100 --tempo-liga 1 --modelo auto
pause
