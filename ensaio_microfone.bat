@echo off
cd /d "%~dp0"
echo Ensaio do microfone: linearidade, calibracao e resposta em frequencia.
echo Modo exclusivo: grava direto do driver, sem os efeitos de audio do Windows.
echo Tenha o app de decibelimetro aberto no celular, em dB(A), encostado no microfone.
echo.
".venv\Scripts\python.exe" scripts\08_ensaio_microfone.py tudo --exclusivo
echo.
pause
