import numpy as np
import pytest

from monitor.ruido import niveis as nv

FS = 48000


def seno(freq=1000.0, rms=1.0, duracao=1.0):
    t = np.arange(int(duracao * FS)) / FS
    return np.sqrt(2) * rms * np.sin(2 * np.pi * freq * t)


def test_seno_de_1pa_eficaz_da_94db():
    assert nv.leq(seno()) == pytest.approx(20 * np.log10(1 / 20e-6), abs=0.01)  # 93,98 dB


def test_fontes_nao_correlacionadas_somam_3db():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(FS * 2), rng.standard_normal(FS * 2)
    assert nv.leq(a + b) - nv.leq(a) == pytest.approx(3.01, abs=0.1)
    assert nv.somar_niveis([85.0, 85.0]) == pytest.approx(88.01, abs=0.01)


def test_fator_de_calibracao():
    x = 0.1 * seno()  # "unidades digitais"
    fator = nv.fator_calibracao(x, 94.0)
    assert nv.leq(x * fator) == pytest.approx(94.0, abs=1e-6)


def test_slow_tem_constante_de_tempo_de_1s():
    p = np.concatenate([np.zeros(FS), seno(duracao=6.0)])
    nivel = nv.ponderacao_temporal(p, FS, nv.TAU_SLOW)
    final = 20 * np.log10(1 / 20e-6)
    # um τ após o degrau, a potência atinge 1 − e^(−1) = 63,2 % do final: −1,99 dB
    assert nivel[2 * FS] == pytest.approx(final + 10 * np.log10(1 - np.exp(-1)), abs=0.1)
    assert nivel[-1] == pytest.approx(final, abs=0.05)


def test_leq_deslizante_de_sinal_estacionario():
    t, nivel = nv.leq_deslizante(seno(duracao=5.0), FS, janela_s=1.0, passo_s=0.5)
    assert t[0] == pytest.approx(0.5)
    assert np.ptp(nivel) < 0.01


def test_media_e_variancia_deslizantes():
    x = 0.5 + 2.0 * np.random.default_rng(2).standard_normal(FS * 4)
    _, media, var = nv.media_variancia_deslizantes(x, FS, janela_s=1.0)
    assert np.allclose(media, 0.5, atol=0.05)
    assert np.allclose(var, 4.0, rtol=0.05)


def test_niveis_estatisticos_ordenados():
    niveis = np.random.default_rng(3).normal(85, 3, 1000)
    est = nv.niveis_estatisticos(niveis)
    assert est["L10"] > est["L50"] > est["L90"]


def test_nivel_de_pico():
    assert nv.nivel_pico(2.0 * np.sin(np.linspace(0, 2 * np.pi, 1001))) == pytest.approx(100.0, abs=0.01)
