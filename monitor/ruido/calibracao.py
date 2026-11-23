"""Ensaios do microfone como sistema: linearidade, invariância no tempo e resposta em frequência.

Linearidade (homogeneidade): se a entrada é multiplicada por a, a saída também é. Em
decibéis, dobrar a amplitude soma 20·log10(2) ≈ 6,02 dB, então a reta "nível medido ×
nível tocado" deve ter inclinação 1.

Resposta em frequência: tocando um sinal conhecido x(t) e gravando y(t) = (h ∗ x)(t), a
propriedade da convolução dá Y(jω) = H(jω)·X(jω), logo H(jω) = Y(jω)/X(jω), e a
resposta ao impulso h(t) é a transformada inversa. O sinal de teste é uma varredura
senoidal exponencial (Farina, 2000), que passa por 20 Hz–20 kHz gastando o mesmo tempo
em cada oitava. O que se mede é a cadeia inteira: alto-falante, sala e microfone.

Invariância no tempo: repetir a mesma varredura deve dar o mesmo H(jω).
"""

from __future__ import annotations

import numpy as np

from .niveis import P0
from .ponderacao import ponderar


def varredura_exponencial(f1: float, f2: float, duracao_s: float, fs: float, amplitude: float = 0.5,
                          rampa_s: float = 0.02) -> np.ndarray:
    """x(t) = A·sen(2π f1 L (e^(t/L) − 1)), L = T / ln(f2/f1): a frequência instantânea vai de f1 a f2.

    As pontas ganham uma rampa de meio cosseno para o alto-falante não estalar.
    """
    t = np.arange(int(round(duracao_s * fs))) / fs
    L = duracao_s / np.log(f2 / f1)
    x = amplitude * np.sin(2 * np.pi * f1 * L * (np.exp(t / L) - 1.0))
    n = max(1, int(rampa_s * fs))
    janela = 0.5 * (1 - np.cos(np.pi * np.arange(n) / n))
    x[:n] *= janela
    x[-n:] *= janela[::-1]
    return x


def resposta_em_frequencia(x, y, fs: float, regularizacao: float = 1e-6):
    """H(jω) = Y(jω)·X*(jω) / (|X(jω)|² + ε·max|X|²) e h(t) = IFFT{H}.

    O termo ε evita dividir por quase zero fora da faixa da varredura (lá H fica ≈ 0). Ele
    precisa ser pequeno: o espectro da varredura exponencial cai 3 dB por oitava (|X|² ∝ 1/f),
    e em 20 kHz |X|² é cerca de 1/1000 do máximo; com ε = 1e−3 os agudos sairiam 4 dB abaixo.
    Retorna (f, H, h), com h do mesmo comprimento da FFT.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    nfft = 1 << int(np.ceil(np.log2(x.size + y.size)))
    X, Y = np.fft.rfft(x, nfft), np.fft.rfft(y, nfft)
    potencia = np.abs(X) ** 2
    H = Y * np.conj(X) / (potencia + regularizacao * potencia.max())
    return np.fft.rfftfreq(nfft, 1 / fs), H, np.fft.irfft(H, nfft)


def suavizar_fracao_oitava(f, H, fracao: int = 6, fmin: float = 20.0, fmax: float = 20000.0, n: int = 240):
    """Média de |H|² em faixas de 1/fracao de oitava em torno de n frequências; devolve (fc, dB)."""
    f, p = np.asarray(f), np.abs(np.asarray(H)) ** 2
    fc = np.geomspace(fmin, fmax, n)
    meio = 2 ** (1 / (2 * fracao))
    db = np.full(n, np.nan)
    for i, c in enumerate(fc):
        sel = (f >= c / meio) & (f < c * meio)
        if sel.any():
            db[i] = 10 * np.log10(np.mean(p[sel]) + 1e-30)
    return fc, db


def normalizar_em(fc, db, f_ref: float = 1000.0):
    """Desloca a curva para valer 0 dB em f_ref (respostas relativas, sem referência absoluta)."""
    return db - np.interp(np.log10(f_ref), np.log10(fc), db)


def instante_do_pico(h, fs: float) -> float:
    """Atraso (s) até o maior valor de |h|: latência da placa de som + percurso do som."""
    return float(np.argmax(np.abs(h)) / fs)


def ajustar_reta(x, y) -> dict:
    """Mínimos quadrados y = a·x + b; devolve inclinação, intercepto, R² e o maior desvio (dB)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    a, b = np.polyfit(x, y, 1)
    residuo = y - (a * x + b)
    total = np.sum((y - y.mean()) ** 2)
    return {"inclinacao": float(a), "intercepto": float(b),
            "r2": float(1 - np.sum(residuo**2) / total) if total > 0 else 1.0,
            "desvio_max_db": float(np.max(np.abs(residuo)))}


def nivel_digital_a(x, fs: float) -> float:
    """Nível ponderado em A na escala do conversor: 10·log10(média de x_A²), em dB re 1 unidade."""
    xa = ponderar(np.asarray(x, float), fs, "A")
    return float(10 * np.log10(np.mean(xa**2) + 1e-30))


def tirar_fundo(nivel_db, fundo_db):
    """Potências de sinais não correlacionados se somam: L_sinal = 10·log10(10^(L/10) − 10^(L_fundo/10)).

    Devolve NaN quando o sinal não passa do fundo.
    """
    dif = 10 ** (np.asarray(nivel_db, float) / 10) - 10 ** (fundo_db / 10)
    return np.where(dif > 0, 10 * np.log10(np.maximum(dif, 1e-30)), np.nan)


def fator_pelo_app(x, fs: float, nivel_app_db: float) -> float:
    """Fator (Pa por unidade) que faz o LAeq de x igual ao valor lido no decibelímetro."""
    rms_a = 10 ** (nivel_digital_a(x, fs) / 20)
    return float(P0 * 10 ** (nivel_app_db / 20) / rms_a)


def aplicar_resposta(p, fs: float, fc, db):
    """Filtra p com o módulo |H| (fase zero), interpolado de (fc, dB) e 0 dB fora da faixa medida."""
    p = np.asarray(p, float)
    P = np.fft.rfft(p)
    f = np.fft.rfftfreq(p.size, 1 / fs)
    ok = np.isfinite(db)
    ganho_db = np.interp(np.log10(np.maximum(f, 1e-3)), np.log10(np.asarray(fc)[ok]), np.asarray(db)[ok],
                         left=0.0, right=0.0)
    return np.fft.irfft(P * 10 ** (ganho_db / 20), p.size)
