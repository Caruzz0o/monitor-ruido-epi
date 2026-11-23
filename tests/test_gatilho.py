import numpy as np
import pytest

from monitor.sistema.gatilho import ConfigGatilho, GatilhoRuido, VotacaoQuadros, avaliar_deteccao


def test_histerese_e_tempos_minimos():
    niveis = [80] * 20 + [88] * 30 + [84] * 3 + [88] * 10 + [80] * 30
    cfg = ConfigGatilho(limiar_desliga_db=83.0, tempo_liga_s=5, tempo_desliga_s=10)
    estado = GatilhoRuido(cfg).processar(niveis, 1.0)
    assert not estado[:24].any()  # precisa de 5 s seguidos acima de 85
    assert estado[24:72].all()  # 84 dB(A) fica dentro da histerese: continua ligado
    assert not estado[72:].any()  # 10 s abaixo de 83 dB(A) para desligar
    assert int(np.sum(np.diff(estado.astype(int)) != 0)) == 2


def test_nivel_oscilando_em_torno_de_85_nao_liga():
    estado = GatilhoRuido().processar([86, 84] * 30, 1.0)
    assert not estado.any()


def test_acima_de_115_liga_na_hora():
    assert GatilhoRuido().atualizar(116.0, 1.0)


def test_avaliacao_com_atraso_conhecido():
    verdade = np.array([0] * 10 + [1] * 20 + [0] * 10, dtype=bool)
    estado = np.roll(verdade, 3)  # liga e desliga 3 amostras depois
    m = avaliar_deteccao(estado, verdade, 0.5)
    assert m["latencia_liga_s"] == [1.5]
    assert m["latencia_desliga_s"] == [1.5]
    assert m["precisao"] == pytest.approx(17 / 20)
    assert m["recall"] == pytest.approx(17 / 20)
    assert m["comutacoes"] == 2


def test_votacao_n_de_m_ignora_quadros_sem_rosto():
    v = VotacaoQuadros(n=3, m=5)
    assert [v.adicionar(x) for x in (True, False, True, None, True)] == [False, False, False, False, True]
    v.limpar()
    assert not v.adicionar(True)
