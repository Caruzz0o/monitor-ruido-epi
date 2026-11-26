"""Figura da fundamentação (fig00): sinal contínuo de pressão sonora e a sua versão amostrada.

Usa 1 ms do cenário S1 em torno de uma agulhada. A curva contínua é o próprio sinal
reamostrado 8 vezes (só para desenhar); os pontos são as amostras x[n] = p(nTs) a 48 kHz.

    python scripts/12_figura_amostragem.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor import graficos as g  # noqa: E402
from monitor.dados import carregar_sintetico  # noqa: E402


def main():
    g.aplicar_estilo()
    fs, p, _ = carregar_sintetico("S1")
    i = int(np.argmax(np.abs(p[: int(10 * fs)])))  # uma agulhada forte
    ini, fim = i - int(0.0003 * fs), i + int(0.0007 * fs)
    margem = int(0.002 * fs)
    trecho = p[ini - margem:fim + margem]
    fino = signal.resample_poly(trecho, 8, 1)[8 * margem:8 * (margem + fim - ini)]
    t_fino = np.arange(fino.size) / (8 * fs) * 1000
    n = np.arange(fim - ini)
    fig, ax = plt.subplots(figsize=(g.UMA_COLUNA, 1.9), constrained_layout=True)
    ax.plot(t_fino, fino, color=g.TINTA_SUAVE, lw=1.0, label="$p(t)$, sinal contínuo")
    ax.vlines(n / fs * 1000, 0, p[ini:fim], color=g.AZUL, lw=0.7)
    ax.plot(n / fs * 1000, p[ini:fim], "o", ms=2.2, color=g.AZUL, label="$x[n] = p(nT_s)$, $f_s$ = 48 kHz")
    ax.axhline(0, color=g.EIXO, lw=0.6)
    ax.set(xlabel="tempo (ms)", ylabel="pressão (Pa)", xlim=(0, 1000 * (fim - ini) / fs))
    ax.legend(loc="lower right", fontsize=6.5)
    print(g.salvar(fig, "fig00_amostragem"))


if __name__ == "__main__":
    main()
