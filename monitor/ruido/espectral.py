"""Análise espectral: PSD de Welch, picos e harmônicas, métricas e bandas de 1/3 de oitava."""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d

from .niveis import P0, potencia_para_db
from .ponderacao import FREQ_NOMINAIS


def psd_welch(x, fs: float, resolucao_hz: float = 1.0, sobreposicao: float = 0.5, janela: str = "hann"):
    """Densidade espectral de potência (Pa²/Hz) pelo método de Welch.

    O sinal é dividido em segmentos janelados de fs/resolucao_hz amostras, e os
    periodogramas (|FFT|²) são promediados: a média reduz a variância da estimativa.
    """
    x = np.asarray(x, dtype=float)
    nperseg = min(len(x), int(round(fs / resolucao_hz)))
    return signal.welch(x, fs=fs, window=janela, nperseg=nperseg,
                        noverlap=int(nperseg * sobreposicao), detrend="constant", scaling="density")


def psd_db(pxx) -> np.ndarray:
    """PSD em dB re (20 µPa)²/Hz."""
    return 10 * np.log10(np.maximum(np.asarray(pxx, dtype=float), 1e-30) / P0**2)


def picos_dominantes(f, pxx, n: int = 8, fmin: float = 20.0, fmax: float | None = None,
                     distancia_hz: float = 5.0, proeminencia_db: float = 6.0) -> list[dict]:
    """Os n picos mais fortes da PSD (em dB), com proeminência mínima."""
    fmax = f[-1] if fmax is None else fmax
    sel = (f >= fmin) & (f <= fmax)
    fsel, nivel = f[sel], psd_db(pxx[sel])
    df = f[1] - f[0]
    idx, props = signal.find_peaks(nivel, distance=max(1, int(distancia_hz / df)), prominence=proeminencia_db)
    ordem = np.argsort(nivel[idx])[::-1][:n]
    return [
        {"freq_hz": float(fsel[idx[i]]), "nivel_db": float(nivel[idx[i]]),
         "proeminencia_db": float(props["prominences"][i])}
        for i in ordem
    ]


def estimar_f0(f, pxx, fmin: float = 40.0, fmax: float = 150.0, n_harmonicas: int = 5) -> float:
    """Frequência fundamental pelo produto espectral harmônico (HPS).

    Soma os log-espectros comprimidos: S(f) = Σ_{k=1..K} log P(k·f). As harmônicas
    de uma série k·f0 se reforçam em f = f0. Cada termo tolera ±k bins, porque o
    erro de uma harmônica cresce com k. O pico é refinado por interpolação parabólica.
    """
    df = f[1] - f[0]
    logp = np.log(np.maximum(np.asarray(pxx, dtype=float), 1e-300))
    i_min = int(np.ceil(fmin / df))
    i_max = min(int(np.floor(fmax / df)), (len(f) - 1 - n_harmonicas) // n_harmonicas)
    cand = np.arange(i_min, i_max + 1)
    soma = np.zeros(cand.size)
    for k in range(1, n_harmonicas + 1):
        soma += maximum_filter1d(logp, size=2 * k + 1)[cand * k]
    i = int(cand[np.argmax(soma)])
    # o pico real pode estar a ±1 bin do candidato: refina no espectro original
    i = i - 1 + int(np.argmax(logp[i - 1:i + 2]))
    a, b, c = logp[i - 1], logp[i], logp[i + 1]
    den = a - 2 * b + c
    desloc = 0.5 * (a - c) / den if den != 0 else 0.0
    return float((i + desloc) * df)


def harmonicas(f, pxx, f0: float, n: int = 10, tolerancia_hz: float | None = None) -> list[dict]:
    """Pico mais forte perto de cada k·f0 (k = 1..n)."""
    tol = tolerancia_hz if tolerancia_hz is not None else max(2 * (f[1] - f[0]), 0.02 * f0)
    saida = []
    for k in range(1, n + 1):
        sel = np.nonzero(np.abs(f - k * f0) <= tol)[0]
        if sel.size == 0:
            break
        j = sel[np.argmax(pxx[sel])]
        saida.append({"k": k, "freq_hz": float(f[j]), "nivel_db": float(psd_db(pxx[j]))})
    return saida


def metricas_espectrais(f, pxx, fmin: float = 20.0, rolloff: float = 0.85) -> dict:
    """Centroide, largura de banda, planura e frequência de rolloff."""
    sel = f >= fmin
    f, p = f[sel], np.maximum(np.asarray(pxx, dtype=float)[sel], 1e-300)
    w = p / np.sum(p)
    centroide = float(np.sum(f * w))
    return {
        "centroide_hz": centroide,
        "largura_banda_hz": float(np.sqrt(np.sum((f - centroide) ** 2 * w))),
        "planura": float(np.exp(np.mean(np.log(p))) / np.mean(p)),
        "rolloff_hz": float(f[min(np.searchsorted(np.cumsum(w), rolloff), f.size - 1)]),
    }


def bandas_terco_oitava(f, pxx, fmin: float = 25.0, fmax: float = 10000.0):
    """Níveis (dB) em bandas de 1/3 de oitava de base 10, integrando a PSD em cada banda.

    Banda centrada em fc = 1000·10^(n/10), com bordas fc·10^(±1/20).
    Retorna (fc_nominal, nivel_db).
    """
    fc = 1000.0 * 10.0 ** (np.arange(-20, 14) / 10.0)
    sel = (fc >= fmin * 0.99) & (fc <= fmax * 1.01)
    df = f[1] - f[0]
    niveis = []
    for centro in fc[sel]:
        banda = (f >= centro * 10 ** -0.05) & (f < centro * 10 ** 0.05)
        niveis.append(float(potencia_para_db(np.sum(pxx[banda]) * df)))
    return FREQ_NOMINAIS[sel], np.array(niveis)
