from dataclasses import replace

import numpy as np
import pytest

from monitor.ruido import sintese as si
from monitor.ruido.arquivos import ler_wav_calibrado, salvar_wav_calibrado
from monitor.ruido.espectral import estimar_f0, psd_welch
from monitor.ruido.niveis import leq
from monitor.ruido.ponderacao import ponderar


def test_cenario_calibrado_e_ida_e_volta_pelo_wav(tmp_path):
    c = replace(si.CENARIOS_PADRAO[1], duracao_s=8.0)
    p, gab = si.gerar_cenario(c)
    assert leq(ponderar(p, gab["fs"], "A")) == pytest.approx(c.laeq_alvo, abs=0.01)
    assert len(gab["maquinas"]) == c.n_maquinas
    fator = salvar_wav_calibrado(tmp_path / "s2.wav", p, gab["fs"])
    fs, lido = ler_wav_calibrado(tmp_path / "s2.wav", fator)
    assert leq(ponderar(lido, fs, "A")) == pytest.approx(c.laeq_alvo, abs=0.05)


def test_f0_estimado_bate_com_o_gabarito():
    p, gab = si.gerar_cenario(replace(si.CENARIOS_PADRAO[0], duracao_s=20.0))
    f, P = psd_welch(p, gab["fs"], 1.0)
    assert estimar_f0(f, P) == pytest.approx(gab["maquinas"][0]["f0_hz"], abs=0.2)


def test_pressao_sem_componente_continua():
    p, _ = si.gerar_cenario(replace(si.CENARIOS_PADRAO[0], duracao_s=10.0))
    assert abs(np.mean(p)) / np.sqrt(np.mean(p**2)) < 0.01


def test_resposta_impulso_normalizada():
    h = si.resposta_impulso_estrutura(48000)
    assert np.max(np.abs(h)) == pytest.approx(1.0)


def test_rebitadeira_gera_impactos():
    x, tempos = si.rebitadeira(48000 * 60, 48000, np.random.default_rng(0))
    assert len(tempos) >= 3
    assert np.max(np.abs(x)) > 0


def test_linha_do_tempo_e_verdade():
    p, gab = si.gerar_linha_do_tempo(("S1", "S3"), duracao_bloco_s=5.0)
    assert p.size == 10 * gab["fs"]
    assert list(si.verdade_acima_do_limite(gab, [1.0, 6.0])) == [False, True]
