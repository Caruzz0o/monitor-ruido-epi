"""Representações tempo-frequência: espectrograma (STFT) e escalograma (CWT)."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .niveis import P0


def espectrograma(x, fs: float, janela_s: float = 0.05, sobreposicao: float = 0.75, janela: str = "hann"):
    """STFT: espectros de janelas curtas que deslizam no tempo.

    A janela tem duração fixa, então a resolução também é fixa: janela longa dá
    boa resolução em frequência e ruim no tempo, e janela curta, o contrário.
    Retorna (f, t, nivel em dB re (20 µPa)²/Hz).
    """
    nperseg = max(16, int(round(janela_s * fs)))
    f, t, sxx = signal.spectrogram(np.asarray(x, dtype=float), fs=fs, window=janela, nperseg=nperseg,
                                   noverlap=int(nperseg * sobreposicao), scaling="density", mode="psd")
    return f, t, 10 * np.log10(np.maximum(sxx, 1e-30) / P0**2)


def escalograma(x, fs: float, fmin: float = 20.0, fmax: float = 8000.0, n_freqs: int = 96,
                wavelet: str = "cmor1.5-1.0"):
    """Transformada wavelet contínua com Morlet complexa (PyWavelets).

    A escala s analisa a frequência f = fc/(s·dt). Em altas frequências a wavelet é
    curta (boa resolução no tempo); em baixas, longa (boa resolução em frequência).
    Por isso o escalograma localiza impactos curtos melhor que uma STFT de janela fixa.
    Retorna (f decrescente, t, |W|²).
    """
    import pywt

    x = np.asarray(x, dtype=float)
    dt = 1.0 / fs
    freqs = np.geomspace(fmax, fmin, n_freqs)
    escalas = pywt.central_frequency(wavelet) / (freqs * dt)
    coef, f_out = pywt.cwt(x, escalas, wavelet, sampling_period=dt, method="fft")
    return f_out, np.arange(x.size) / fs, np.abs(coef) ** 2
