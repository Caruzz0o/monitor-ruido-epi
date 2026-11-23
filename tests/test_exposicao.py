import math

import pytest

from monitor.ruido import exposicao as ex


def test_quadro_da_nr15():
    for nivel, minutos in ex.TABELA_NR15:
        assert ex.tempo_maximo_nr15(nivel) == minutos


def test_nivel_intermediario_usa_o_imediatamente_mais_elevado():
    assert ex.tempo_maximo_nr15(85.5) == 420  # vale o de 86 dB(A)
    assert ex.tempo_maximo_nr15(96.4) == 75  # vale o de 98 dB(A)


def test_abaixo_de_85_sem_limite_e_acima_de_115_proibido():
    assert math.isinf(ex.tempo_maximo_nr15(84.9))
    assert ex.tempo_maximo_nr15(115.1) == 0.0
    assert math.isinf(ex.dose_nr15([116.0], [1.0]))


def test_doses_do_item_6():
    assert ex.dose_nr15([85.0], [480.0]) == pytest.approx(1.0)
    assert ex.dose_nr15([90.0], [240.0]) == pytest.approx(1.0)
    assert ex.dose_nr15([90.0, 85.0], [120.0, 120.0]) == pytest.approx(0.75)
    assert ex.dose_nr15([80.0, 88.0], [180.0, 150.0]) == pytest.approx(0.5)


def test_formula_com_q5_aproxima_o_quadro():
    # o Quadro arredonda alguns tempos: em 112 dB(A) dá 10 min, e a fórmula, 11,4 min (14 %)
    for nivel, minutos in ex.TABELA_NR15:
        assert ex.tempo_maximo_q(nivel, 85.0, 5.0) == pytest.approx(minutos, rel=0.15)
    assert ex.tempo_maximo_q(100.0, 85.0, 5.0) == pytest.approx(60.0)


def test_criterio_de_igual_energia():
    assert ex.dose_q([88.0], [480.0], 85.0, 3.0) == pytest.approx(2.0)
    assert ex.nivel_medio([80.0, 90.0], [240.0, 240.0], q=3.0) == pytest.approx(87.40, abs=0.1)


def test_dose_projetada():
    assert ex.dose_projetada(0.5, 240.0) == pytest.approx(1.0)
