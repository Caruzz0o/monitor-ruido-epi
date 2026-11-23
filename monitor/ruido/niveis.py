"""Níveis sonoros: calibração, ponderação temporal (FAST/SLOW), Leq e estatísticas.

O Leq é a potência média do sinal de pressão p(t), em escala logarítmica:

    Leq = 10·log10( (1/T)·∫ p²(t) dt / p0² ),   p0 = 20 µPa.

Quando p(t) passa antes pela ponderação A, o resultado é o LAeq, em dB(A).
"""

from __future__ import annotations

import numpy as np
from scipy import signal

P0 = 20e-6  # pressão sonora de referência (Pa)
TAU_FAST = 0.125  # constante de tempo FAST (s)
TAU_SLOW = 1.0  # constante de tempo SLOW (s), exigida pela NR-15

_MIN_POT = 1e-30


def potencia_para_db(p2_medio) -> np.ndarray:
    """Converte potência média (Pa²) em nível (dB re 20 µPa)."""
    return 10 * np.log10(np.maximum(np.asarray(p2_medio, dtype=float), _MIN_POT) / P0**2)


def nivel_db(p_rms) -> np.ndarray:
    """Converte pressão eficaz (Pa) em nível (dB re 20 µPa)."""
    return potencia_para_db(np.square(np.asarray(p_rms, dtype=float)))


def fator_calibracao(x_ref, nivel_ref_db: float) -> float:
    """Fator de calibração (Pa por unidade digital).

    x_ref é um trecho gravado com nível conhecido: um calibrador acústico
    (ex.: 94 dB em 1 kHz) ou a leitura simultânea de um decibelímetro.
    """
    rms = float(np.sqrt(np.mean(np.square(np.asarray(x_ref, dtype=float)))))
    if rms <= 0:
        raise ValueError("trecho de referência sem sinal")
    return P0 * 10 ** (nivel_ref_db / 20) / rms


def leq(p) -> float:
    """Nível equivalente contínuo do trecho todo (dB)."""
    return float(potencia_para_db(np.mean(np.square(np.asarray(p, dtype=float)))))


def ponderacao_temporal(p, fs: float, tau: float = TAU_SLOW) -> np.ndarray:
    """Nível com ponderação temporal exponencial (FAST ou SLOW), amostra a amostra.

    É um sistema de 1ª ordem, H(s) = 1/(1 + sτ), aplicado a p²(t). Discretizado
    por invariância ao impulso: y[n] = a·y[n−1] + (1 − a)·p²[n], a = e^(−1/(τ·fs)).
    O estado inicial é a potência média do primeiro τ, para evitar o transitório.
    """
    p2 = np.square(np.asarray(p, dtype=float))
    a = np.exp(-1.0 / (tau * fs))
    inicio = float(np.mean(p2[: max(1, int(tau * fs))]))
    y, _ = signal.lfilter([1 - a], [1, -a], p2, zi=[a * inicio])
    return potencia_para_db(y)


def _janelas(n: int, fs: float, janela_s: float, passo_s: float):
    w = int(round(janela_s * fs))
    h = max(1, int(round(passo_s * fs)))
    if w < 1 or w > n:
        raise ValueError("janela maior que o sinal ou nula")
    return np.arange(0, n - w + 1, h), w


def leq_deslizante(p, fs: float, janela_s: float = 1.0, passo_s: float | None = None):
    """Leq em janelas deslizantes. Retorna (t_centro_s, nivel_db)."""
    p = np.asarray(p, dtype=float)
    ini, w = _janelas(len(p), fs, janela_s, passo_s or janela_s)
    c = np.concatenate(([0.0], np.cumsum(np.square(p))))
    pot = (c[ini + w] - c[ini]) / w
    return (ini + w / 2) / fs, potencia_para_db(pot)


def media_variancia_deslizantes(x, fs: float, janela_s: float = 0.5, passo_s: float | None = None):
    """Média e variância do sinal em janelas deslizantes. Retorna (t, media, variancia)."""
    x = np.asarray(x, dtype=float)
    ini, w = _janelas(len(x), fs, janela_s, passo_s or janela_s)
    c1 = np.concatenate(([0.0], np.cumsum(x)))
    c2 = np.concatenate(([0.0], np.cumsum(np.square(x))))
    media = (c1[ini + w] - c1[ini]) / w
    variancia = np.maximum((c2[ini + w] - c2[ini]) / w - media**2, 0.0)
    return (ini + w / 2) / fs, media, variancia


def nivel_pico(p) -> float:
    """Nível de pico (dB). Com o sinal ponderado em C, é o LCpeak."""
    return float(nivel_db(np.max(np.abs(np.asarray(p, dtype=float)))))


def niveis_estatisticos(niveis_db, percentis=(10, 50, 90)) -> dict:
    """L_N = nível excedido em N % do tempo (L10 é o percentil 90 dos níveis)."""
    niveis_db = np.asarray(niveis_db, dtype=float)
    return {f"L{n}": float(np.percentile(niveis_db, 100 - n)) for n in percentis}


def somar_niveis(niveis_db) -> float:
    """Soma de fontes não correlacionadas: 10·log10(Σ 10^(Li/10))."""
    return float(10 * np.log10(np.sum(10 ** (np.asarray(niveis_db, dtype=float) / 10))))
