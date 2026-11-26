import numpy as np
import pytest

from monitor.sistema import pipeline as pl
from monitor.visao import caracteristicas as ca
from monitor.visao import classificador as cl
from monitor.visao.roi import Caixa

FS = 48000


class DetectorFixo:
    """Detector de teste: sempre devolve o mesmo rosto."""

    def detectar(self, img):
        return [Caixa(120, 60, 80, 100)]


def test_niveis_causais_comecam_no_fim_da_primeira_janela():
    t = np.arange(FS * 20) / FS
    p = np.sqrt(2) * np.sin(2 * np.pi * 1000 * t)  # 1 Pa eficaz em 1 kHz: 94 dB(A)
    tempos, niveis = pl.niveis_causais(p, FS, janela_s=10.0, passo_s=1.0)
    assert tempos[0] == pytest.approx(10.0)
    assert np.allclose(niveis[1:], 93.98, atol=0.05)


def test_verificador_sem_modelo_nao_decide():
    r = pl.VerificadorSemModelo(DetectorFixo()).verificar(np.zeros((240, 320, 3), np.uint8))
    assert r.sem_protetor is None
    assert len(r.rostos) == 1 and len(r.orelhas) == 2


def test_verificador_com_classificador_rotula_as_duas_orelhas():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 58)).astype(np.float32)
    y = np.array([0, 1] * 20)
    pad = cl.Padronizador.ajustar(X)
    modelo = cl.treinar(cl.criar("rf", X.shape[1], n_arvores=10), pad.aplicar(X), y)
    quadro = rng.integers(0, 255, (240, 320, 3), np.uint8)
    r = pl.VerificadorClassificador(modelo, pad, ("wavelet2d", "cor"), DetectorFixo()).verificar(quadro)
    assert len(r.rotulos) == 2 and r.sem_protetor in (True, False)
    assert ca.extrair(r.orelhas[0].recortar(quadro), ("wavelet2d", "cor")).size == 58


class ModeloFalso:
    """Imita o getVotes do Random Forest: devolve, em ordem, as chances de "sem protetor" pedidas."""

    def __init__(self, chances=(), resto=0.1):
        self.chances, self.resto = list(chances), resto

    def getVotes(self, X, flags):
        linhas = [[0, 1]]
        for _ in range(len(X)):
            p = self.chances.pop(0) if self.chances else self.resto
            linhas.append([100 - round(100 * p), round(100 * p)])
        return np.array(linhas, np.float32)


class SemPadronizar:
    def aplicar(self, X):
        return X


class DetectorVirando:
    """Rosto fixo com olhos em x = 140 e 180; giro = (x_nariz − 160) / 40."""

    def __init__(self, x_nariz=160.0):
        self.x_nariz = x_nariz

    def detectar(self, img):
        pontos = np.array([[140, 100], [180, 100], [self.x_nariz, 120], [145, 140], [175, 140]], float)
        return [Caixa(120, 60, 80, 100, 0.9, pontos)]


QUADRO = np.zeros((240, 320, 3), np.uint8)


def _verificador(modelo, detector=None):
    return pl.VerificadorClassificador(modelo, SemPadronizar(), ("cor",), detector or DetectorFixo())


def test_um_quadro_errado_nao_vira_a_decisao():
    v = _verificador(ModeloFalso([0.1, 0.1] * 5 + [0.9, 0.1]))
    for k in range(6):
        r = v.verificar(QUADRO, t=0.15 * k)
    assert r.rotulos == [cl.COM_PROTETOR, cl.COM_PROTETOR] and r.sem_protetor is False
    assert 0.25 < r.probabilidades[0] < 0.35  # 0,1 + (1 − e^(−0,15/0,5)) × 0,8 ≈ 0,31

    v = _verificador(ModeloFalso(resto=0.9))  # tirou o protetor de verdade: em 1 s a decisão muda
    v._trilhas = [pl._Trilha(160, 110, 80, 0.0, prob=[0.1, 0.1])]
    for k in range(1, 8):
        r = v.verificar(QUADRO, t=0.15 * k)
    assert r.sem_protetor is True


@pytest.mark.parametrize("chances, esperado", [([0.7, 0.2], False), ([0.7, 0.4], True)])
def test_pessoa_decidida_pela_media_das_orelhas(chances, esperado):
    r = _verificador(ModeloFalso(chances)).verificar(QUADRO, t=0.0)
    assert r.rotulos == [cl.SEM_PROTETOR, cl.COM_PROTETOR if chances[1] < 0.5 else cl.SEM_PROTETOR]
    assert r.sem_protetor is esperado


class DetectorNaBorda:
    """Rosto perto da borda direita: a região da orelha direita fica 47% fora da imagem."""

    def detectar(self, img):
        return [Caixa(230, 60, 80, 100)]


def test_orelha_cortada_pela_borda_nao_entra_na_media():
    # orelha esquerda sem protetor (0,9); se a cortada entrasse com 0,1, a média daria 0,5 e
    # a pessoa sairia "com protetor"
    r = _verificador(ModeloFalso([0.9, 0.1]), DetectorNaBorda()).verificar(QUADRO, t=0.0)
    assert len(r.orelhas) == 1 and r.orelhas[0].x < 230
    assert r.sem_protetor is True


def test_orelha_escondida_com_histerese():
    det = DetectorVirando(x_nariz=172)  # giro 0,3: nariz para a direita, orelha direita escondida
    v = _verificador(ModeloFalso(), det)
    r = v.verificar(QUADRO, t=0.0)
    assert len(r.orelhas) == 1 and r.orelhas[0].x < 120
    det.x_nariz = 168  # giro 0,2: entre os limiares, continua com uma orelha só
    for k in range(1, 20):
        r = v.verificar(QUADRO, t=0.15 * k)
    assert len(r.orelhas) == 1
    det.x_nariz = 160  # de frente de novo
    for k in range(20, 40):
        r = v.verificar(QUADRO, t=0.15 * k)
    assert len(r.orelhas) == 2


def test_faixa_de_status_diz_o_resultado_da_verificacao():
    com = pl.ResultadoEPI(False, [Caixa(200, 100, 60, 80)])
    sem = pl.ResultadoEPI(True, [Caixa(200, 100, 60, 80)])
    sem_rosto = pl.ResultadoEPI(None)
    # ruído alto e todos com protetor: verde, "com EPI" (antes ficava em "verificando")
    assert pl.mensagem_status(False, True, com) == ("Ruido acima do limite: trabalhador com EPI", pl.VERDE)
    assert pl.mensagem_status(False, False, com, modo_teste=True)[0] == "Modo teste: trabalhador com EPI"
    # ainda sem decisão: nenhum rosto, nada verificado ou votação juntando quadros sem protetor
    for resultado in (sem_rosto, None, sem):
        assert pl.mensagem_status(False, True, resultado) == ("Ruido acima do limite: verificando EPI", pl.AMARELO)
    assert pl.mensagem_status(True, True, sem)[1] == pl.VERMELHO
    assert pl.mensagem_status(False, False, None) == ("Ruido abaixo do limite", pl.VERDE)


def test_painel_mantem_tamanho_e_desenha():
    quadro = np.zeros((360, 480, 3), np.uint8)
    faixa = pl.faixa_espectrograma(np.random.default_rng(1).standard_normal(FS * 3), FS, 480, 80)
    resultado = pl.ResultadoEPI(True, [Caixa(200, 100, 60, 80)], [Caixa(170, 120, 30, 40)], [cl.SEM_PROTETOR])
    saida = pl.desenhar_painel(quadro, 90.0, True, True, resultado, faixa)
    assert saida.shape == quadro.shape
    assert saida.any() and not quadro.any()
    teste = pl.desenhar_painel(quadro, 60.0, True, False, None, faixa, observacao="microfone", modo_teste=True)
    assert teste.shape == quadro.shape
