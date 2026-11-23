"""Classificadores do OpenCV (cv2.ml): SVM e Random Forest.

Quem treina e classifica é o OpenCV. O scikit-learn entra só para dividir os
dados (validação cruzada estratificada) e calcular as métricas.

Rótulos: 1 = sem protetor (orelha visível, classe de alerta); 0 = com protetor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SEM_PROTETOR = 1
COM_PROTETOR = 0


@dataclass
class Padronizador:
    """Escore-z com média e desvio do conjunto de treino (o SVM precisa de escalas parecidas)."""

    media: np.ndarray
    desvio: np.ndarray

    @classmethod
    def ajustar(cls, X) -> "Padronizador":
        X = np.asarray(X, np.float32)
        desvio = X.std(axis=0)
        desvio[desvio < 1e-8] = 1.0
        return cls(X.mean(axis=0), desvio)

    def aplicar(self, X) -> np.ndarray:
        return ((np.asarray(X, np.float32) - self.media) / self.desvio).astype(np.float32)


def criar_svm(n_caracteristicas: int, C: float = 1.0, gamma: float | None = None):
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(C)
    svm.setGamma(gamma if gamma is not None else 1.0 / n_caracteristicas)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 2000, 1e-6))
    return svm


def criar_rf(n_arvores: int = 200, profundidade: int = 12, min_amostras: int = 2):
    rf = cv2.ml.RTrees_create()
    rf.setMaxDepth(profundidade)
    rf.setMinSampleCount(min_amostras)
    rf.setActiveVarCount(0)  # 0 = raiz quadrada do número de características por nó
    rf.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, n_arvores, 0))
    return rf


def criar(tipo: str, n_caracteristicas: int, **parametros):
    if tipo == "svm":
        return criar_svm(n_caracteristicas, **parametros)
    if tipo == "rf":
        return criar_rf(**parametros)
    raise ValueError(f"tipo de classificador desconhecido: {tipo!r} (use 'svm' ou 'rf')")


def treinar(modelo, X, y):
    modelo.train(np.asarray(X, np.float32), cv2.ml.ROW_SAMPLE, np.asarray(y, np.int32))
    return modelo


def prever(modelo, X) -> np.ndarray:
    _, r = modelo.predict(np.asarray(X, np.float32))
    return np.rint(r.ravel()).astype(int)


def probabilidade_sem(modelo, X) -> np.ndarray:
    """Chance de "sem protetor" (0 a 1) para cada linha de X.

    Random Forest: fração das árvores que votaram em "sem protetor". Os outros
    classificadores dão só a classe, e aí a saída é 0 ou 1.
    """
    X = np.asarray(X, np.float32)
    if hasattr(modelo, "getVotes"):
        votos = np.asarray(modelo.getVotes(X, 0), float)  # 1ª linha: as classes; depois, votos por amostra
        colunas = np.rint(votos[0]).astype(int)
        contagem = votos[1:]
        sem = contagem[:, colunas == SEM_PROTETOR].sum(axis=1)
        return sem / np.maximum(contagem.sum(axis=1), 1)
    return (prever(modelo, X) == SEM_PROTETOR).astype(float)


def metricas(y_verdade, y_previsto) -> dict:
    """Métricas com a classe positiva = sem protetor."""
    yt, yp = np.asarray(y_verdade), np.asarray(y_previsto)
    return {
        "acuracia": float(accuracy_score(yt, yp)),
        "acuracia_balanceada": float(balanced_accuracy_score(yt, yp)),
        "precisao": float(precision_score(yt, yp, pos_label=SEM_PROTETOR, zero_division=0)),
        "recall": float(recall_score(yt, yp, pos_label=SEM_PROTETOR, zero_division=0)),
        "f1": float(f1_score(yt, yp, pos_label=SEM_PROTETOR, zero_division=0)),
        "matriz_confusao": confusion_matrix(yt, yp, labels=[COM_PROTETOR, SEM_PROTETOR]).tolist(),
    }


def validacao_cruzada(X, y, tipo: str = "svm", k: int = 5, semente: int = 0, grupos=None, **parametros) -> dict:
    """Validação cruzada estratificada em k dobras; padronização ajustada só no treino.

    Com grupos (ex.: a foto de origem de cada recorte), recortes do mesmo grupo nunca
    ficam um no treino e outro no teste, o que inflaria o resultado.
    """
    X = np.asarray(X, np.float32)
    y = np.asarray(y, np.int32)
    if grupos is not None and len(set(grupos)) >= k:
        divisoes = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=semente).split(X, y, grupos)
    else:
        divisoes = StratifiedKFold(n_splits=k, shuffle=True, random_state=semente).split(X, y)
    verdade, previsto, f1_dobras = [], [], []
    for treino, teste in divisoes:
        pad = Padronizador.ajustar(X[treino])
        modelo = treinar(criar(tipo, X.shape[1], **parametros), pad.aplicar(X[treino]), y[treino])
        yp = prever(modelo, pad.aplicar(X[teste]))
        f1_dobras.append(float(f1_score(y[teste], yp, pos_label=SEM_PROTETOR, zero_division=0)))
        verdade.append(y[teste])
        previsto.append(yp)
    resultado = metricas(np.concatenate(verdade), np.concatenate(previsto))
    resultado["f1_dobras"] = f1_dobras
    return resultado


def salvar(modelo, padronizador: Padronizador, base) -> None:
    """Grava o modelo (YAML do OpenCV) e o padronizador (.npz) com o mesmo nome-base."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(str(base.with_suffix(".yml")))
    np.savez(base.with_suffix(".npz"), media=padronizador.media, desvio=padronizador.desvio)


def carregar(base, tipo: str):
    base = Path(base)
    carregador = cv2.ml.SVM_load if tipo == "svm" else cv2.ml.RTrees_load
    dados = np.load(base.with_suffix(".npz"))
    return carregador(str(base.with_suffix(".yml"))), Padronizador(dados["media"], dados["desvio"])
