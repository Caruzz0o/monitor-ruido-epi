"""Monitoramento de ruído ocupacional com verificação visual de protetor auricular.

Estudo de caso do Grupo 3 — Análise de Sistemas Lineares (SLCO4A), UTFPR.

Subpacotes:
    monitor.ruido    análise do sinal de áudio (ponderações, níveis, NR-15, espectro, tempo-frequência, síntese)
    monitor.visao    parte da câmera, feita com OpenCV (rosto, recorte das orelhas, características, classificador)
    monitor.sistema  integração: gatilho com histerese e pipeline áudio + vídeo
"""

__version__ = "0.1.0"
