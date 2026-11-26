"""Pipeline áudio + vídeo: o nível de ruído aciona a verificação visual do protetor.

O áudio é processado em janelas (LAeq causal); o gatilho decide quando verificar;
o verificador (OpenCV) localiza rostos e orelhas e, quando há modelo treinado,
classifica cada orelha. A chance de "sem protetor" de cada orelha passa por um
filtro passa-baixas de 1ª ordem (o mesmo 1/(1 + sτ) da resposta SLOW do áudio, na
forma discreta), e o rosto é decidido pela média das orelhas visíveis. Por fim, a
votação em N de M quadros gera o alerta. O painel é
desenhado com OpenCV sobre o próprio vídeo.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np

from ..ruido.niveis import leq_deslizante
from ..ruido.ponderacao import ponderar
from ..ruido.tempo_freq import espectrograma
from ..visao import caracteristicas as carac
from ..visao.classificador import COM_PROTETOR, SEM_PROTETOR, probabilidade_sem
from ..visao.roi import (GIRO_MAX, VISIVEL_MIN, DetectorRosto, giro_cabeca, lado_escondido, rois_orelhas,
                         rois_por_lado)

TAU_S = 0.5  # constante de tempo do filtro de cada orelha (SLOW do áudio: 1 s)
GIRO_ENTRA, GIRO_SAI = 0.25, 0.15  # histerese em volta do GIRO_MAX: a orelha não some e volta a cada quadro
ESQUECER_S = 1.0  # rosto que some por menos que isso continua com o histórico (o detector às vezes falha num quadro)


@dataclass
class ResultadoEPI:
    sem_protetor: bool | None  # None = não deu para decidir (nenhum rosto, ou ainda sem modelo)
    rostos: list = field(default_factory=list)
    orelhas: list = field(default_factory=list)
    rotulos: list = field(default_factory=list)  # um por orelha: 1 = sem protetor, 0 = com protetor
    probabilidades: list = field(default_factory=list)  # um por orelha: chance de sem protetor, já filtrada


class VerificadorEPI(Protocol):
    def verificar(self, quadro_bgr: np.ndarray, t: float | None = None) -> ResultadoEPI: ...


class VerificadorSemModelo:
    """Localiza rostos e orelhas, mas ainda não classifica (até haver um modelo treinado)."""

    def __init__(self, detector: DetectorRosto | None = None):
        self.detector = detector or DetectorRosto()

    def verificar(self, quadro_bgr: np.ndarray, t: float | None = None) -> ResultadoEPI:
        altura, largura = quadro_bgr.shape[:2]
        rostos = self.detector.detectar(quadro_bgr)
        orelhas = [o for r in rostos for o in rois_orelhas(r, largura, altura, visivel_min=VISIVEL_MIN)]
        return ResultadoEPI(None, rostos, orelhas)


def passa_baixas(anterior: float | None, novo: float, alfa: float) -> float:
    """y[n] = y[n-1] + alfa (x[n] - y[n-1]): filtro de 1ª ordem, com alfa = 1 - exp(-dt/tau)."""
    return novo if anterior is None else anterior + alfa * (novo - anterior)


@dataclass
class _Trilha:
    """Um rosto acompanhado de um quadro para o outro (pelo centro da caixa)."""

    cx: float
    cy: float
    largura: float
    t: float
    giro: float | None = None  # giro da cabeça, filtrado
    escondido: int | None = None  # lado da orelha escondida (0 = esquerda da imagem, 1 = direita); None = de frente
    prob: list = field(default_factory=lambda: [None, None])  # chance de sem protetor, filtrada, por lado


class VerificadorClassificador(VerificadorSemModelo):
    """Classifica cada região de orelha com um modelo do cv2.ml (SVM ou Random Forest)."""

    def __init__(self, modelo, padronizador, tipos=("wavelet2d", "cor"), detector: DetectorRosto | None = None,
                 tau_s: float = TAU_S):
        super().__init__(detector)
        self.modelo = modelo
        self.padronizador = padronizador
        self.tipos = tuple(tipos)
        self.tau_s = tau_s
        self._trilhas: list[_Trilha] = []

    def reiniciar(self) -> None:
        """Esquece o histórico (ao trocar de imagem ou de vídeo)."""
        self._trilhas = []

    def _trilha_de(self, rosto, livres: list[_Trilha], t: float) -> tuple[_Trilha, float]:
        cx, cy = rosto.x + rosto.w / 2, rosto.y + rosto.h / 2
        perto = [tr for tr in livres if math.hypot(tr.cx - cx, tr.cy - cy) < 0.5 * max(tr.largura, rosto.w)]
        if perto:
            trilha = min(perto, key=lambda tr: math.hypot(tr.cx - cx, tr.cy - cy))
            livres.remove(trilha)
            alfa = 1.0 - math.exp(-max(t - trilha.t, 0.0) / self.tau_s)
        else:
            trilha, alfa = _Trilha(cx, cy, rosto.w, t), 1.0
        trilha.cx, trilha.cy, trilha.largura, trilha.t = cx, cy, rosto.w, t
        return trilha, alfa

    def verificar(self, quadro_bgr: np.ndarray, t: float | None = None) -> ResultadoEPI:
        t = time.monotonic() if t is None else t
        altura, largura = quadro_bgr.shape[:2]
        rostos = self.detector.detectar(quadro_bgr)
        r = ResultadoEPI(None, rostos)
        livres, atuais, pedidos = list(self._trilhas), [], []
        for rosto in rostos:
            trilha, alfa = self._trilha_de(rosto, livres, t)
            giro = giro_cabeca(rosto)
            if giro is not None:
                nova = trilha.giro is None
                trilha.giro = passa_baixas(trilha.giro, giro, alfa)
                if abs(trilha.giro) > (GIRO_MAX if nova else GIRO_ENTRA):
                    trilha.escondido = lado_escondido(trilha.giro)
                elif nova or abs(trilha.giro) < GIRO_SAI:
                    trilha.escondido = None
            # orelha escondida pela cabeça ou saindo pela borda da imagem: não classifica
            for lado, roi in enumerate(rois_por_lado(rosto, largura, altura, visivel_min=VISIVEL_MIN)):
                if roi is None or lado == trilha.escondido:
                    trilha.prob[lado] = None  # quando a orelha voltar a aparecer, começa do zero
                else:
                    pedidos.append((trilha, lado, roi, alfa))
            atuais.append(trilha)

        if pedidos:
            X = np.stack([carac.extrair(roi.recortar(quadro_bgr), self.tipos) for _, _, roi, _ in pedidos])
            chances = probabilidade_sem(self.modelo, self.padronizador.aplicar(X))
            for (trilha, lado, roi, alfa), p in zip(pedidos, chances):
                trilha.prob[lado] = passa_baixas(trilha.prob[lado], float(p), alfa)
                r.orelhas.append(roi)
                r.probabilidades.append(trilha.prob[lado])
                r.rotulos.append(SEM_PROTETOR if trilha.prob[lado] > 0.5 else COM_PROTETOR)
            # cada pessoa: média das orelhas visíveis; alerta se alguma pessoa estiver sem protetor
            medias = [np.mean([p for p in tr.prob if p is not None]) for tr in atuais
                      if any(p is not None for p in tr.prob)]
            r.sem_protetor = bool(any(m > 0.5 for m in medias))
        self._trilhas = atuais + [tr for tr in livres if t - tr.t < ESQUECER_S]
        return r


def niveis_causais(p, fs: float, janela_s: float = 1.0, passo_s: float = 1.0, curva: str = "A"):
    """LAeq em janelas deslizantes, datado no FIM de cada janela (o que um sistema em tempo real conhece)."""
    t, nivel = leq_deslizante(ponderar(p, fs, curva), fs, janela_s, passo_s)
    return t + janela_s / 2, nivel


def extrair_audio(video, wav_saida, fs: int = 48000) -> None:
    """Extrai o áudio de um vídeo para WAV mono com o ffmpeg (precisa estar no PATH)."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise FileNotFoundError("ffmpeg não encontrado no PATH")
    subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(fs),
                    str(wav_saida)], check=True)


# ----------------------------------------------------------------- painel (OpenCV)
VERDE = (76, 175, 80)
AMARELO = (0, 190, 255)
VERMELHO = (40, 40, 220)
BRANCO = (255, 255, 255)
ESCURO = (40, 40, 40)
_FONTE = cv2.FONT_HERSHEY_SIMPLEX  # fontes Hershey não têm acentos: textos do painel sem acento


def faixa_espectrograma(p_trecho, fs: float, largura: int, altura: int, fmax: float = 8000.0,
                        faixa_db: float = 60.0) -> np.ndarray:
    """Espectrograma do áudio recente como imagem colorida (cv2.applyColorMap)."""
    f, _, s = espectrograma(p_trecho, fs, janela_s=0.04, sobreposicao=0.5)
    s = s[f <= fmax]
    s = np.clip((s - (s.max() - faixa_db)) / faixa_db, 0, 1)
    img = cv2.resize((np.flipud(s) * 255).astype(np.uint8), (largura, altura), interpolation=cv2.INTER_LINEAR)
    return cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)


def mensagem_status(alerta: bool, gatilho_ativo: bool, resultado: ResultadoEPI | None = None,
                    modo_teste: bool = False) -> tuple[str, tuple]:
    """Texto e cor da faixa de status no topo do painel.

    Com o ruído acima do limite (ou no modo teste), a faixa diz o resultado da verificação: vermelha com
    o alerta, verde quando todas as pessoas vistas estão com protetor e amarela enquanto ainda não há
    decisão (nenhum rosto, ou a votação ainda juntando quadros). As fontes Hershey não têm acentos.
    """
    if alerta:
        return "ALERTA: trabalhador sem protetor auricular", VERMELHO
    if not (gatilho_ativo or modo_teste):
        return "Ruido abaixo do limite", VERDE
    inicio = "Modo teste" if modo_teste else "Ruido acima do limite"
    if resultado is not None and resultado.sem_protetor is False:
        return f"{inicio}: trabalhador com EPI", VERDE
    return f"{inicio}: verificando EPI", AMARELO


def desenhar_painel(quadro: np.ndarray, nivel_db: float, gatilho_ativo: bool, alerta: bool,
                    resultado: ResultadoEPI | None = None, faixa: np.ndarray | None = None,
                    limiar_db: float = 85.0, escala_db=(40.0, 110.0), observacao: str | None = None,
                    modo_teste: bool = False) -> np.ndarray:
    saida = quadro.copy()
    altura, largura = saida.shape[:2]
    if faixa is not None:
        faixa = cv2.resize(faixa, (largura, faixa.shape[0]))
        saida[altura - faixa.shape[0]:, :] = faixa
        cv2.putText(saida, "espectrograma (ultimos 3 s)", (8, altura - faixa.shape[0] + 16), _FONTE, 0.45,
                    BRANCO, 1, cv2.LINE_AA)
        altura -= faixa.shape[0]

    # medidor de nível com a marca do limite
    x0, y0, bw, bh = 14, 64, 22, max(40, altura - 110)
    lo, hi = escala_db
    frac = float(np.clip((nivel_db - lo) / (hi - lo), 0, 1))
    cv2.rectangle(saida, (x0, y0), (x0 + bw, y0 + bh), ESCURO, -1)
    cv2.rectangle(saida, (x0, y0 + int(bh * (1 - frac))), (x0 + bw, y0 + bh),
                  VERMELHO if nivel_db >= limiar_db else VERDE, -1)
    y_lim = y0 + int(bh * (1 - (limiar_db - lo) / (hi - lo)))
    cv2.line(saida, (x0 - 5, y_lim), (x0 + bw + 5, y_lim), BRANCO, 2)
    cv2.putText(saida, f"{limiar_db:.0f}", (x0 + bw + 8, y_lim + 5), _FONTE, 0.45, BRANCO, 1, cv2.LINE_AA)
    cv2.putText(saida, f"{nivel_db:5.1f} dB(A)", (x0, y0 + bh + 20), _FONTE, 0.6, BRANCO, 2, cv2.LINE_AA)
    if observacao:
        cv2.putText(saida, observacao, (x0, y0 + bh + 40), _FONTE, 0.45, BRANCO, 1, cv2.LINE_AA)

    if resultado is not None:
        for r in resultado.rostos:
            cv2.rectangle(saida, (r.x, r.y), (r.x + r.w, r.y + r.h), BRANCO, 1)
        for i, o in enumerate(resultado.orelhas):
            rot = resultado.rotulos[i] if i < len(resultado.rotulos) else None
            cor = AMARELO if rot is None else (VERMELHO if rot == SEM_PROTETOR else VERDE)
            cv2.rectangle(saida, (o.x, o.y), (o.x + o.w, o.y + o.h), cor, 2)

    texto, cor = mensagem_status(alerta, gatilho_ativo, resultado, modo_teste)
    cv2.rectangle(saida, (0, 0), (largura, 40), cor, -1)
    cv2.putText(saida, texto, (12, 27), _FONTE, 0.7, ESCURO if cor == AMARELO else BRANCO, 2, cv2.LINE_AA)
    return saida
