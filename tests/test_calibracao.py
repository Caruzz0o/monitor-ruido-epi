import numpy as np
import pytest
from scipy import signal

from monitor.ruido import calibracao as cb
from monitor.ruido.sintese import ruido_rosa

FS = 48000


def test_varredura_vai_de_f1_a_f2():
    x = cb.varredura_exponencial(100, 10000, 2.0, FS, amplitude=1.0)
    fase = np.unwrap(np.angle(signal.hilbert(x)))
    f_inst = np.diff(fase) * FS / (2 * np.pi)
    assert f_inst[int(0.1 * FS)] == pytest.approx(100 * (10000 / 100) ** 0.05, rel=0.02)
    assert f_inst[int(1.9 * FS)] == pytest.approx(100 * (10000 / 100) ** 0.95, rel=0.02)


def test_divisao_espectral_recupera_um_sistema_conhecido():
    """Y = H·X: um passa-faixa de 2ª ordem com 10 ms de atraso deve sair de volta da divisão Y/X."""
    sos = signal.butter(2, [150, 6000], "bandpass", fs=FS, output="sos")
    x = np.concatenate([np.zeros(2000), cb.varredura_exponencial(20, 20000, 3.0, FS), np.zeros(FS)])
    atraso = int(0.010 * FS)
    y = signal.sosfilt(sos, np.concatenate([np.zeros(atraso), x]))[: x.size]
    f, H, h = cb.resposta_em_frequencia(x, y, FS)
    assert cb.instante_do_pico(h, FS) == pytest.approx(0.010, abs=0.002)
    fc, db = cb.suavizar_fracao_oitava(f, H, fracao=6, fmin=50, fmax=15000)
    _, Hv = signal.sosfreqz(sos, worN=fc, fs=FS)
    faixa = (fc > 80) & (fc < 12000)
    assert np.max(np.abs(db[faixa] - 20 * np.log10(np.abs(Hv[faixa])))) < 0.6


def test_dobrar_a_amplitude_soma_6_db():
    x = ruido_rosa(FS * 2, np.random.default_rng(0))
    assert cb.nivel_digital_a(2 * x, FS) - cb.nivel_digital_a(x, FS) == pytest.approx(6.02, abs=0.01)


def test_reta_e_subtracao_do_fundo():
    r = cb.ajustar_reta([-30, -24, -18, -12], [-50, -44, -38, -32])
    assert r["inclinacao"] == pytest.approx(1.0) and r["r2"] == pytest.approx(1.0)
    assert float(cb.tirar_fundo(43.0, 40.0)) == pytest.approx(10 * np.log10(10**4.3 - 10**4.0))
    assert np.isnan(cb.tirar_fundo(39.0, 40.0))


def test_fator_pelo_app_reproduz_o_nivel():
    from monitor.ruido.niveis import leq
    from monitor.ruido.ponderacao import ponderar

    x = 0.05 * ruido_rosa(FS * 2, np.random.default_rng(1))
    fator = cb.fator_pelo_app(x, FS, 72.0)
    assert leq(ponderar(x * fator, FS, "A")) == pytest.approx(72.0, abs=0.01)


def test_resposta_plana_nao_muda_o_sinal():
    p = ruido_rosa(FS, np.random.default_rng(2))
    fc = np.geomspace(20, 20000, 50)
    assert np.allclose(cb.aplicar_resposta(p, FS, fc, np.zeros(50)), p)
