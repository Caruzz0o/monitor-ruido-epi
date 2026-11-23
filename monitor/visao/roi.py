"""Localização do rosto e das regiões das orelhas com OpenCV.

Detector principal: YuNet (rede neural do OpenCV Zoo, via cv2.FaceDetectorYN). Se
o arquivo do modelo não existir, usa as cascatas de Haar frontal e de perfil que
já vêm com o OpenCV. As orelhas ficam nas laterais do rosto, e é ali que o
abafador tipo concha aparece.

Quando a pessoa vira o rosto, a orelha do lado para onde o nariz aponta fica atrás da
cabeça. Os pontos do YuNet (olhos e nariz) dizem para que lado a cabeça virou, e a
região dessa orelha escondida é descartada: classificá-la seria classificar cabelo ou
fundo, o que gerava alarme falso de "sem protetor".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
MODELO_YUNET = RAIZ / "modelos" / "face_detection_yunet_2023mar.onnx"
# Medido em 1.045 marcações de orelha/abafador do SH17 perto de rostos do YuNet: com
# |giro| > 0,2 a orelha do lado escondido aparece marcada em menos de 8% dos casos,
# enquanto a do lado visível continua no mesmo lugar (cerca de 0,08 altura de rosto
# para fora da caixa), qualquer que seja o giro.
GIRO_MAX = 0.2
# Quando a pessoa chega à borda da imagem, a região da orelha fica cortada e o recorte é
# esticado até o tamanho fixo das características. Medido nos 1.116 recortes do SH17 no
# enquadramento da câmera (lado de fora cortado): com 100% da região o modelo acerta 100%
# dos "com protetor"; com 80%, 92%; com 70%, 86%; com 50%, 72%. Na demo, abaixo de 80%
# visível a orelha é descartada, como a orelha escondida pela cabeça virada.
VISIVEL_MIN = 0.8


@dataclass
class Caixa:
    x: int
    y: int
    w: int
    h: int
    score: float = 1.0
    # pontos do YuNet, em pixels: olho, olho, ponta do nariz, canto da boca, canto da boca
    pontos: np.ndarray | None = field(default=None, compare=False, repr=False)

    def recortar(self, img: np.ndarray) -> np.ndarray:
        return img[self.y:self.y + self.h, self.x:self.x + self.w]


def limitar(c: Caixa, largura: int, altura: int) -> Caixa | None:
    """Corta a caixa nas bordas da imagem; None se não sobrar área."""
    x0, y0 = max(0, c.x), max(0, c.y)
    x1, y1 = min(largura, c.x + c.w), min(altura, c.y + c.h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return Caixa(x0, y0, x1 - x0, y1 - y0, c.score, c.pontos)


class DetectorRosto:
    def __init__(self, modelo=MODELO_YUNET, limiar: float = 0.7, largura_max: int | None = 320):
        self.modelo = Path(modelo)
        self.largura_max = largura_max
        if self.modelo.exists():
            self.tipo = "yunet"
            self._yunet = cv2.FaceDetectorYN.create(str(self.modelo), "", (320, 320), limiar, 0.3, 5000)
        else:
            self.tipo = "haar"
            base = Path(cv2.data.haarcascades)
            self._frontal = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
            self._perfil = cv2.CascadeClassifier(str(base / "haarcascade_profileface.xml"))

    def detectar(self, img_bgr: np.ndarray) -> list[Caixa]:
        """Rostos na imagem, em coordenadas da imagem original.

        Imagens mais largas que largura_max são reduzidas antes da detecção: o custo
        cai com a área (640 → 320 px é cerca de 4 vezes menos pixels) e o rosto de
        quem está diante da câmera continua grande o bastante para o detector.
        """
        altura, largura = img_bgr.shape[:2]
        escala = 1.0
        img = img_bgr
        if self.largura_max and largura > self.largura_max:
            escala = self.largura_max / largura
            img = cv2.resize(img_bgr, (self.largura_max, max(1, round(altura * escala))), interpolation=cv2.INTER_AREA)
        caixas = self._detectar(img)
        if escala != 1.0:
            caixas = [Caixa(int(c.x / escala), int(c.y / escala), int(c.w / escala), int(c.h / escala), c.score,
                            None if c.pontos is None else c.pontos / escala)
                      for c in caixas]
        return [c for c in (limitar(c, largura, altura) for c in caixas) if c is not None]

    def _detectar(self, img_bgr: np.ndarray) -> list[Caixa]:
        altura, largura = img_bgr.shape[:2]
        if self.tipo == "yunet":
            self._yunet.setInputSize((largura, altura))
            _, faces = self._yunet.detect(img_bgr)
            if faces is None:
                return []
            return [Caixa(int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[-1]), f[4:14].reshape(5, 2).copy())
                    for f in faces]
        cinza = cv2.equalizeHist(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
        brutas = []
        for cascata, espelhar in ((self._frontal, False), (self._perfil, False), (self._perfil, True)):
            img = cv2.flip(cinza, 1) if espelhar else cinza  # a cascata de perfil vê um lado só
            for x, y, w, h in cascata.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)):
                x = largura - x - w if espelhar else x
                brutas.append([int(x), int(y), int(w), int(h)])
        manter = cv2.dnn.NMSBoxes(brutas, [1.0] * len(brutas), 0.5, 0.3) if brutas else []
        return [Caixa(*brutas[i]) for i in np.array(manter).ravel()]


def giro_cabeca(rosto: Caixa) -> float | None:
    """Quanto a cabeça está virada, pelos pontos do rosto.

    (x do nariz − x médio dos olhos) / distância horizontal entre os olhos: perto de 0 de
    frente; positivo com o nariz apontando para a direita da imagem. None sem os pontos
    (detector de Haar).
    """
    if rosto.pontos is None:
        return None
    olhos = rosto.pontos[:2, 0]
    d = abs(olhos[0] - olhos[1])
    if d < 1:
        return None
    return float((rosto.pontos[2, 0] - olhos.mean()) / d)


def lado_escondido(giro: float) -> int:
    """Lado da orelha que fica atrás da cabeça: 0 = esquerda da imagem, 1 = direita.

    O nariz aponta para o lado da orelha escondida.
    """
    return 1 if giro > 0 else 0


def rois_por_lado(rosto: Caixa, largura: int, altura: int, frac_largura: float = 0.45,
                  frac_altura: float = 0.6, so_visiveis: bool = False,
                  giro_max: float = GIRO_MAX, visivel_min: float = 0.0) -> list[Caixa | None]:
    """[esquerda, direita]: regiões laterais do rosto, na altura das orelhas.

    None se a região cair fora da imagem, se menos de visivel_min da área dela ficar
    dentro da imagem (orelha saindo pela borda) ou, com so_visiveis, se for a orelha
    escondida pela cabeça virada (|giro| > giro_max).
    """
    w = max(4, int(frac_largura * rosto.w))
    h = max(4, int(frac_altura * rosto.h))
    y = rosto.y + int(0.2 * rosto.h)
    esquerda = Caixa(rosto.x - int(0.75 * w), y, w, h)
    direita = Caixa(rosto.x + rosto.w - int(0.25 * w), y, w, h)
    lados = []
    for inteira in (esquerda, direita):
        dentro = limitar(inteira, largura, altura)
        if dentro is not None and dentro.w * dentro.h < visivel_min * inteira.w * inteira.h:
            dentro = None
        lados.append(dentro)
    giro = giro_cabeca(rosto) if so_visiveis else None
    if giro is not None and abs(giro) > giro_max:
        lados[lado_escondido(giro)] = None
    return lados


def rois_orelhas(rosto: Caixa, largura: int, altura: int, frac_largura: float = 0.45,
                 frac_altura: float = 0.6, giro_max: float | None = GIRO_MAX,
                 visivel_min: float = 0.0) -> list[Caixa]:
    """Regiões à esquerda e à direita do rosto, na altura das orelhas.

    Com a cabeça virada (|giro| > giro_max), devolve só a região da orelha visível; com
    visivel_min, deixa de fora a região cortada pela borda da imagem.
    """
    lados = rois_por_lado(rosto, largura, altura, frac_largura, frac_altura,
                          so_visiveis=giro_max is not None, giro_max=giro_max or GIRO_MAX,
                          visivel_min=visivel_min)
    return [c for c in lados if c is not None]
