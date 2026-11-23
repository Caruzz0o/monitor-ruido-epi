import numpy as np
import pytest

from monitor.ruido import ponderacao as pd


@pytest.mark.parametrize("curva, tabela", [("A", pd.TABELA_A), ("C", pd.TABELA_C)])
def test_curva_analogica_reproduz_tabela_iec(curva, tabela):
    # a tabela é arredondada a 0,1 dB, então o erro máximo esperado é 0,05 dB
    erro = pd.resposta_analogica_db(pd.FREQ_EXATAS, curva) - tabela
    assert np.max(np.abs(erro)) <= 0.051


@pytest.mark.parametrize("curva", ["A", "C"])
def test_zero_db_em_1khz(curva):
    assert abs(pd.resposta_analogica_db([1000.0], curva)[0]) < 1e-9
    assert abs(pd.resposta_digital_db([1000.0], 48000, curva)[0]) < 1e-9


def test_filtro_digital_acompanha_analogico_ate_5khz():
    sel = pd.FREQ_NOMINAIS <= 5000
    f = pd.FREQ_EXATAS[sel]
    desvio = pd.resposta_digital_db(f, 48000, "A") - pd.resposta_analogica_db(f, "A")
    assert np.max(np.abs(desvio)) < 0.1


def test_warping_diminui_com_taxa_maior():
    def desvio(fs):
        return abs(pd.resposta_digital_db([10000.0], fs, "A")[0] - pd.resposta_analogica_db([10000.0], "A")[0])

    assert desvio(96000) < desvio(48000) < 1.5


def test_seno_de_100hz_atenuado_como_a_curva():
    fs = 48000
    t = np.arange(2 * fs) / fs
    y = pd.ponderar(np.sin(2 * np.pi * 100 * t), fs, "A")[fs:]  # descarta o transitório
    ganho = 20 * np.log10(np.sqrt(np.mean(y**2)) / np.sqrt(0.5))
    assert ganho == pytest.approx(pd.resposta_analogica_db([100.0], "A")[0], abs=0.05)


def test_ponderacao_z_nao_altera():
    x = np.random.default_rng(0).standard_normal(1000)
    assert np.array_equal(pd.ponderar(x, 48000, "Z"), x)


def test_curva_invalida():
    with pytest.raises(ValueError):
        pd.zpk_analogico("B")
