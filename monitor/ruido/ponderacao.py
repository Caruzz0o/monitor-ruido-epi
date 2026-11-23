"""Ponderações em frequência A, C e Z (IEC 61672-1:2013).

As curvas A e C são definidas por funções de transferência analógicas H(s), no
domínio de Laplace:

    H_A(s) = k_A · s^4 / [(s + ω1)^2 (s + ω2)(s + ω3)(s + ω4)^2]
    H_C(s) = k_C · s^2 / [(s + ω1)^2 (s + ω4)^2]

com ωi = 2π·fi e os ganhos k escolhidos para 0 dB em 1 kHz. Para filtrar um sinal
amostrado, os polos e zeros de H(s) são levados ao plano z pela transformada
bilinear, s = 2·fs·(z − 1)/(z + 1). A bilinear comprime o eixo de frequências
("warping"), por isso o filtro digital se afasta da curva analógica perto de fs/2.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

# Frequências dos polos (Hz) da IEC 61672-1:2013
F1 = 20.598997
F2 = 107.65265
F3 = 737.86223
F4 = 12194.217

# Bandas de 1/3 de oitava: rótulos nominais e frequências exatas da série de base 10
FREQ_NOMINAIS = np.array([
    10, 12.5, 16, 20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400,
    500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000,
    10000, 12500, 16000, 20000,
], dtype=float)
FREQ_EXATAS = 1000.0 * 10.0 ** (np.arange(-20, 14) / 10.0)

# Valores nominais das ponderações (dB), arredondados a 0,1 dB
TABELA_A = np.array([
    -70.4, -63.4, -56.7, -50.5, -44.7, -39.4, -34.6, -30.2, -26.2, -22.5, -19.1,
    -16.1, -13.4, -10.9, -8.6, -6.6, -4.8, -3.2, -1.9, -0.8, 0.0, 0.6, 1.0, 1.2,
    1.3, 1.2, 1.0, 0.5, -0.1, -1.1, -2.5, -4.3, -6.6, -9.3,
])
TABELA_C = np.array([
    -14.3, -11.2, -8.5, -6.2, -4.4, -3.0, -2.0, -1.3, -0.8, -0.5, -0.3, -0.2,
    -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1, -0.2, -0.3, -0.5,
    -0.8, -1.3, -2.0, -3.0, -4.4, -6.2, -8.5, -11.2,
])


def _curva(curva: str) -> str:
    c = curva.upper()
    if c not in ("A", "C", "Z"):
        raise ValueError(f"curva desconhecida: {curva!r} (use 'A', 'C' ou 'Z')")
    return c


def zpk_analogico(curva: str = "A"):
    """Zeros e polos (rad/s) e ganho de H(s), normalizado para 0 dB em 1 kHz."""
    c = _curva(curva)
    if c == "Z":
        return np.array([]), np.array([]), 1.0
    w1, w2, w3, w4 = 2 * np.pi * np.array([F1, F2, F3, F4])
    if c == "A":
        z = np.zeros(4)
        p = np.array([-w1, -w1, -w2, -w3, -w4, -w4])
    else:
        z = np.zeros(2)
        p = np.array([-w1, -w1, -w4, -w4])
    _, h = signal.freqs_zpk(z, p, 1.0, worN=[2 * np.pi * 1000.0])
    return z, p, 1.0 / abs(h[0])


def resposta_analogica_db(f, curva: str = "A") -> np.ndarray:
    """Módulo de H(j2πf) em dB."""
    f = np.atleast_1d(np.asarray(f, dtype=float))
    if _curva(curva) == "Z":
        return np.zeros_like(f)
    z, p, k = zpk_analogico(curva)
    _, h = signal.freqs_zpk(z, p, k, worN=2 * np.pi * f)
    return 20 * np.log10(np.abs(h))


def zpk_digital(fs: float, curva: str = "A"):
    """Zeros, polos e ganho do filtro digital obtido pela transformada bilinear."""
    z, p, k = zpk_analogico(curva)
    if _curva(curva) == "Z":
        return z, p, k
    zd, pd, kd = signal.bilinear_zpk(z, p, k, fs)
    # a bilinear altera levemente o ganho em 1 kHz: renormaliza para 0 dB
    _, h = signal.freqz_zpk(zd, pd, kd, worN=[1000.0], fs=fs)
    return zd, pd, kd / abs(h[0])


def filtro_digital(fs: float, curva: str = "A"):
    """Filtro digital em seções de 2ª ordem (SOS), ou None para a ponderação Z."""
    if _curva(curva) == "Z":
        return None
    return signal.zpk2sos(*zpk_digital(fs, curva))


def resposta_digital_db(f, fs: float, curva: str = "A") -> np.ndarray:
    """Módulo da resposta em frequência do filtro digital, em dB."""
    f = np.atleast_1d(np.asarray(f, dtype=float))
    sos = filtro_digital(fs, curva)
    if sos is None:
        return np.zeros_like(f)
    _, h = signal.sosfreqz(sos, worN=f, fs=fs)
    return 20 * np.log10(np.abs(h))


def ponderar(x, fs: float, curva: str = "A") -> np.ndarray:
    """Aplica a ponderação ao sinal x (em Pa)."""
    x = np.asarray(x, dtype=float)
    sos = filtro_digital(fs, curva)
    if sos is None:
        return x.copy()
    return signal.sosfilt(sos, x)
