import numpy as np
import pytest

from monitor.ruido import espectral as es
from monitor.ruido.sintese import ruido_rosa
from monitor.ruido.tempo_freq import escalograma, espectrograma

FS = 48000


def test_metricas_de_tom_puro_e_de_ruido_branco():
    t = np.arange(FS * 4) / FS
    rng = np.random.default_rng(0)
    f, P = es.psd_welch(np.sin(2 * np.pi * 1000 * t) + 1e-4 * rng.standard_normal(t.size), FS, 4.0)
    m = es.metricas_espectrais(f, P)
    assert m["centroide_hz"] == pytest.approx(1000, abs=20)
    assert m["planura"] < 0.05
    f, P = es.psd_welch(rng.standard_normal(FS * 4), FS, 4.0)
    assert es.metricas_espectrais(f, P)["planura"] > 0.8


def test_bandas_de_ruido_rosa_sao_planas_e_de_ruido_branco_sobem_1db():
    rng = np.random.default_rng(1)
    f, P = es.psd_welch(ruido_rosa(FS * 20, rng), FS, 1.0)
    fc, rosa = es.bandas_terco_oitava(f, P, 100, 5000)
    assert np.max(np.abs(rosa - np.median(rosa))) < 1.5
    f, P = es.psd_welch(rng.standard_normal(FS * 20), FS, 1.0)
    fc, branco = es.bandas_terco_oitava(f, P, 100, 5000)
    inclinacao = np.polyfit(np.arange(fc.size), branco, 1)[0]
    assert inclinacao == pytest.approx(1.0, abs=0.15)  # 10·log10(10^0,1) = 1 dB por banda


def test_f0_e_harmonicas_de_serie_harmonica():
    t = np.arange(FS * 10) / FS
    f0 = 83.3
    x = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 9))
    x = x + 0.01 * np.random.default_rng(2).standard_normal(t.size)
    f, P = es.psd_welch(x, FS, 1.0)
    estimado = es.estimar_f0(f, P)
    assert estimado == pytest.approx(f0, abs=0.2)
    hs = es.harmonicas(f, P, estimado, n=8)
    assert [h["k"] for h in hs] == list(range(1, 9))
    assert all(abs(h["freq_hz"] - h["k"] * f0) <= 2.0 for h in hs)
    picos = es.picos_dominantes(f, P, n=3)
    assert picos[0]["freq_hz"] == pytest.approx(f0, abs=1.0)


def test_espectrograma_e_escalograma_localizam_tom():
    t = np.arange(FS // 2) / FS
    x = np.sin(2 * np.pi * 2000 * t)
    f, _, S = espectrograma(x, FS, janela_s=0.02)
    assert f[np.argmax(S.mean(axis=1))] == pytest.approx(2000, abs=60)
    fw, _, W = escalograma(x, FS, fmin=200, fmax=8000, n_freqs=60)
    assert fw[np.argmax(W.mean(axis=1))] == pytest.approx(2000, rel=0.08)
