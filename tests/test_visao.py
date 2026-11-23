import cv2
import numpy as np
import pytest
import pywt

from monitor.visao import caracteristicas as ca
from monitor.visao import classificador as cl
from monitor.visao.roi import VISIVEL_MIN, Caixa, DetectorRosto, giro_cabeca, rois_orelhas, rois_por_lado
from monitor.visao.sh17 import contar_marcacoes, extrair_recortes, ler_nomes_classes, rotular_roi


def listras(vertical: bool, rng, lado=64):
    """Textura de teste: listras verticais ou horizontais com ruído, em BGR."""
    periodo = rng.integers(5, 10)
    eixo = np.arange(lado)
    onda = 0.5 + 0.4 * np.sin(2 * np.pi * eixo / periodo + rng.uniform(0, 2 * np.pi))
    img = np.tile(onda, (lado, 1)) if vertical else np.tile(onda[:, None], (1, lado))
    img = np.clip(img + 0.15 * rng.standard_normal((lado, lado)), 0, 1)
    return cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_wavelet_do_opencv_igual_a_do_pywavelets():
    img = np.random.default_rng(0).random((64, 64)).astype(np.float32)
    ca_cv, detalhes_cv = ca.dwt2_haar(img)
    ca_pw, detalhes_pw = pywt.dwt2(img, "haar")
    assert np.allclose(ca_cv, ca_pw, atol=1e-5)
    for a, b in zip(detalhes_cv, detalhes_pw):
        assert np.allclose(a, b, atol=1e-5)


def test_fft2d_invariante_a_deslocamento_circular():
    img = np.random.default_rng(1).random((64, 64)).astype(np.float32)
    a = ca.carac_fft2d(img, janela=False)
    b = ca.carac_fft2d(np.roll(img, (5, 9), axis=(0, 1)), janela=False)
    assert np.allclose(a, b, atol=1e-4)


def test_tamanhos_das_caracteristicas():
    img = listras(True, np.random.default_rng(2))
    assert ca.extrair(img, ("hog",)).size == 1764
    assert ca.extrair(img, ("wavelet2d", "cor")).size == 10 + 48
    assert ca.extrair(img, ("fft2d",)).size == 16
    assert ca.extrair(img, ("pixels",)).size == 256


@pytest.mark.parametrize("tipo", ["svm", "rf"])
def test_classificadores_do_opencv_separam_texturas(tipo):
    rng = np.random.default_rng(3)
    imagens = [listras(i % 2 == 1, rng) for i in range(80)]
    y = np.array([i % 2 for i in range(80)])
    X = np.stack([ca.extrair(im, ("wavelet2d",)) for im in imagens])
    resultado = cl.validacao_cruzada(X, y, tipo=tipo, k=4)
    assert resultado["acuracia"] > 0.9


def test_chance_do_random_forest_concorda_com_a_classe():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 5)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.normal(size=80) > 0).astype(np.int32)
    modelo = cl.treinar(cl.criar("rf", 5, n_arvores=51), X, y)  # nº ímpar de árvores: sem empate
    p = cl.probabilidade_sem(modelo, X)
    assert np.all((p >= 0) & (p <= 1))
    assert np.array_equal((p > 0.5).astype(int), cl.prever(modelo, X))


def test_salvar_e_carregar_modelo(tmp_path):
    rng = np.random.default_rng(4)
    X = np.vstack([rng.normal(0, 1, (30, 5)), rng.normal(3, 1, (30, 5))]).astype(np.float32)
    y = np.array([0] * 30 + [1] * 30)
    pad = cl.Padronizador.ajustar(X)
    modelo = cl.treinar(cl.criar("svm", 5), pad.aplicar(X), y)
    cl.salvar(modelo, pad, tmp_path / "modelo")
    modelo2, pad2 = cl.carregar(tmp_path / "modelo", "svm")
    assert np.array_equal(cl.prever(modelo, pad.aplicar(X)), cl.prever(modelo2, pad2.aplicar(X)))


def test_rois_das_orelhas_ficam_dentro_da_imagem():
    rois = rois_orelhas(Caixa(5, 40, 100, 120), largura=320, altura=240)
    assert len(rois) == 2
    for r in rois:
        assert r.x >= 0 and r.y >= 0 and r.x + r.w <= 320 and r.y + r.h <= 240


def test_orelha_saindo_pela_borda_e_descartada():
    rosto = Caixa(230, 60, 80, 100)  # região da direita: x de 301 a 337, só 19 de 36 px dentro (53%)
    esquerda, direita = rois_por_lado(rosto, 320, 240, visivel_min=VISIVEL_MIN)
    assert esquerda is not None and direita is None
    assert rois_por_lado(rosto, 320, 240)[1].w == 19  # sem o limite, o pedaço cortado seria classificado


def _rosto_com_pontos(x_nariz):
    # olhos em x = 130 e 170 (distância 40), nariz em x_nariz
    pontos = np.array([[130, 120], [170, 120], [x_nariz, 140], [135, 165], [165, 165]], float)
    return Caixa(100, 80, 100, 120, 0.9, pontos)


def test_de_frente_usa_as_duas_orelhas():
    assert giro_cabeca(_rosto_com_pontos(151)) == pytest.approx(0.025)
    assert len(rois_orelhas(_rosto_com_pontos(151), 320, 240)) == 2
    assert len(rois_orelhas(Caixa(100, 80, 100, 120), 320, 240)) == 2  # sem pontos (Haar): as duas


@pytest.mark.parametrize("x_nariz, lado_visivel", [(170, "esquerda"), (130, "direita")])
def test_cabeca_virada_descarta_a_orelha_escondida(x_nariz, lado_visivel):
    rosto = _rosto_com_pontos(x_nariz)  # giro = ±0,5
    rois = rois_orelhas(rosto, 320, 240)
    assert len(rois) == 1
    centro = rois[0].x + rois[0].w / 2
    assert (centro < rosto.x) if lado_visivel == "esquerda" else (centro > rosto.x + rosto.w)
    assert len(rois_orelhas(rosto, 320, 240, giro_max=None)) == 2


def test_deteccao_em_imagem_reduzida_volta_para_a_escala_original(monkeypatch):
    det = DetectorRosto(modelo="nao_existe.onnx", largura_max=320)
    vistas = []

    def falso(img):
        vistas.append(img.shape)
        return [Caixa(100, 50, 40, 60, 0.9, np.full((5, 2), 110.0))]  # coordenadas na imagem reduzida

    monkeypatch.setattr(det, "_detectar", falso)
    caixas = det.detectar(np.zeros((480, 640, 3), np.uint8))
    assert vistas == [(240, 320, 3)]
    assert (caixas[0].x, caixas[0].y, caixas[0].w, caixas[0].h) == (200, 100, 80, 120)
    assert np.allclose(caixas[0].pontos, 220.0)  # os pontos do rosto também voltam para a escala original


def test_detector_sem_modelo_usa_haar_e_nao_inventa_rosto():
    det = DetectorRosto(modelo="nao_existe.onnx")
    assert det.tipo == "haar"
    assert det.detectar(np.zeros((240, 320, 3), np.uint8)) == []


@pytest.mark.parametrize("yaml", [
    "names:\n  0: person\n  1: ear\n  2: ear-mufs\n",
    "names: ['person', 'ear', 'earmuffs']\n",
])
def test_leitura_no_formato_do_sh17(tmp_path, yaml):
    (tmp_path / "data.yaml").write_text(yaml, encoding="utf-8")
    pasta_img = tmp_path / "images" / "train"
    pasta_rot = tmp_path / "labels" / "train"
    pasta_img.mkdir(parents=True)
    pasta_rot.mkdir(parents=True)
    cv2.imwrite(str(pasta_img / "a.jpg"), np.random.default_rng(5).integers(0, 255, (200, 300, 3), np.uint8))
    (pasta_rot / "a.txt").write_text("0 0.5 0.5 0.9 0.9\n1 0.3 0.3 0.1 0.15\n2 0.7 0.6 0.12 0.2\n")
    assert ler_nomes_classes(tmp_path)[1] == "ear"
    recortes, rotulos, origens = extrair_recortes(tmp_path)
    assert list(rotulos) == [cl.SEM_PROTETOR, cl.COM_PROTETOR]
    assert all(r.ndim == 3 and r.shape[0] > 8 for r in recortes)
    assert origens[0].startswith("a.jpg")


def sh17_falso(raiz, n_imagens=6, orelhas_por_imagem=3):
    """Dataset no formato do Kaggle (sem .yaml): ear = 1, ear-mufs = 2, um abafador por imagem."""
    rng = np.random.default_rng(6)
    (raiz / "images").mkdir(parents=True)
    (raiz / "labels").mkdir(parents=True)
    for i in range(n_imagens):
        cv2.imwrite(str(raiz / "images" / f"f{i}.jpg"), rng.integers(0, 255, (300, 400, 3), np.uint8))
        linhas = ["0 0.5 0.5 0.9 0.9", "6 0.5 0.9 0.1 0.1", "2 0.8 0.2 0.12 0.15"]  # 6 = foot, não conta
        linhas += [f"1 {0.15 + 0.2 * k:.2f} 0.6 0.1 0.12" for k in range(orelhas_por_imagem)]
        (raiz / "labels" / f"f{i}.txt").write_text("\n".join(linhas))


def test_sh17_sem_yaml_usa_ordem_publicada_e_equilibra_as_classes(tmp_path):
    sh17_falso(tmp_path)
    assert contar_marcacoes(tmp_path) == {"orelha": 18, "abafador": 6, "imagens": 6}
    _, rotulos, origens = extrair_recortes(tmp_path, razao_orelhas=1.0)
    assert int(np.sum(rotulos == cl.COM_PROTETOR)) == 6
    assert int(np.sum(rotulos == cl.SEM_PROTETOR)) == 6
    _, rotulos, _ = extrair_recortes(tmp_path, razao_orelhas=None)
    assert int(np.sum(rotulos == cl.SEM_PROTETOR)) == 18


def test_rotulo_da_regiao_pela_marcacao_do_sh17():
    roi = (100, 100, 200, 200)  # região de 100 × 100 px
    abafador = [(80, 60, 260, 240)]  # cobre a região toda
    orelha = [(130, 120, 160, 170)]  # orelha inteira dentro da região
    assert rotular_roi(roi, abafador, []) == cl.COM_PROTETOR
    assert rotular_roi(roi, [], orelha) == cl.SEM_PROTETOR
    assert rotular_roi(roi, abafador, orelha) is None  # as duas coisas: ambígua
    assert rotular_roi(roi, [(190, 190, 300, 300)], []) is None  # abafador só encosta (1 %)


def test_validacao_por_grupos_nao_mistura_a_mesma_foto():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, 4)).astype(np.float32)
    y = np.array([0, 1] * 30)
    grupos = [f"foto{i // 4}" for i in range(60)]  # 15 fotos, 4 recortes cada
    r = cl.validacao_cruzada(X, y, tipo="rf", k=5, grupos=grupos, n_arvores=10)
    assert len(r["f1_dobras"]) == 5
    assert 0.0 <= r["acuracia_balanceada"] <= 1.0
