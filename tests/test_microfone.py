import numpy as np
import pytest

from monitor.ruido.microfone import FATOR_NOMINAL, Microfone
from monitor.ruido.niveis import leq
from monitor.ruido.ponderacao import ponderar

FS = 48000


def alimentar(mic, x, bloco=2400):
    for i in range(0, x.size, bloco):
        mic.processar(x[i:i + bloco])


def seno(rms, duracao, freq=1000.0):
    t = np.arange(int(duracao * FS)) / FS
    return np.sqrt(2) * rms * np.sin(2 * np.pi * freq * t)


def test_nivel_de_um_seno_com_fator_conhecido():
    mic = Microfone(fs=FS, fator=1.0)
    alimentar(mic, seno(0.01, 2.0))
    assert mic.nivel(1.0) == pytest.approx(20 * np.log10(0.01 / 20e-6), abs=0.05)  # 53,98 dB


def test_sem_calibracao_usa_fator_nominal():
    mic = Microfone(fs=FS)
    alimentar(mic, seno(0.01, 2.0))
    assert not mic.calibrado
    assert mic.nivel(1.0) == pytest.approx(20 * np.log10(0.01 * FATOR_NOMINAL / 20e-6), abs=0.05)  # 80 dB


def test_filtro_em_blocos_igual_ao_sinal_inteiro():
    x = np.random.default_rng(0).standard_normal(FS * 3) * 0.05
    mic = Microfone(fs=FS, fator=1.0)
    alimentar(mic, x, bloco=1234)
    esperado = leq(ponderar(x, FS, "A")[-FS:])
    assert mic.nivel(1.0) == pytest.approx(esperado, abs=1e-6)


def test_calibracao_leva_o_nivel_ao_valor_de_referencia():
    mic = Microfone(fs=FS)
    alimentar(mic, np.random.default_rng(1).standard_normal(FS * 2) * 0.02)
    mic.calibrar(70.0, duracao_s=1.0, esperar=False)
    assert mic.calibrado
    assert mic.nivel(1.0) == pytest.approx(70.0, abs=0.05)


def test_buffer_circular_guarda_so_a_memoria(tmp_path):
    mic = Microfone(fs=FS, fator=1.0, memoria_s=5.0)
    alimentar(mic, seno(0.01, 7.0))
    assert mic.trecho(3.0).size == 3 * FS
    assert mic.trecho(10.0).size == 5 * FS
    mic.nome = "microfone de teste"
    mic.salvar_calibracao(54.0, tmp_path / "cal.json")
    outro = Microfone(fs=FS)
    outro.nome = "microfone de teste"
    assert outro.carregar_calibracao(tmp_path / "cal.json") and outro.fator == pytest.approx(1.0)
