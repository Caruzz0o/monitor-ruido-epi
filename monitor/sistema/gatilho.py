"""Gatilho com histerese: decide quando o ruído exige a verificação do protetor.

Liga quando o nível fica ≥ limiar_liga por tempo_liga segundos seguidos; desliga
quando fica < limiar_desliga por tempo_desliga segundos. A faixa entre os dois
limiares (histerese) e os tempos mínimos evitam que o estado fique oscilando
quando o nível passeia em torno de 85 dB(A). Acima de 115 dB(A) liga na hora
(NR-15, Anexo 1, item 5).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class ConfigGatilho:
    """Padrões escolhidos por varredura na linha do tempo sintética (LAeq de 1 s como entrada).

    Foram ajustados nos mesmos dados sintéticos em que são avaliados: precisam ser
    validados em gravações reais antes de qualquer conclusão.
    """

    limiar_liga_db: float = 85.0
    limiar_desliga_db: float = 84.5
    tempo_liga_s: float = 3.0
    tempo_desliga_s: float = 5.0
    limiar_imediato_db: float = 115.0


class GatilhoRuido:
    def __init__(self, cfg: ConfigGatilho | None = None):
        self.cfg = cfg or ConfigGatilho()
        self.ativo = False
        self._acima = 0.0
        self._abaixo = 0.0

    def atualizar(self, nivel_db: float, dt: float) -> bool:
        c = self.cfg
        if nivel_db >= c.limiar_imediato_db:
            self.ativo, self._abaixo = True, 0.0
        elif not self.ativo:
            self._acima = self._acima + dt if nivel_db >= c.limiar_liga_db else 0.0
            if self._acima >= c.tempo_liga_s - 1e-9:
                self.ativo, self._abaixo = True, 0.0
        else:
            self._abaixo = self._abaixo + dt if nivel_db < c.limiar_desliga_db else 0.0
            if self._abaixo >= c.tempo_desliga_s - 1e-9:
                self.ativo, self._acima = False, 0.0
        return self.ativo

    def processar(self, niveis_db, dt: float) -> np.ndarray:
        return np.array([self.atualizar(float(n), dt) for n in niveis_db], dtype=bool)


def _bordas(x: np.ndarray, subida: bool) -> np.ndarray:
    d = np.diff(x.astype(int), prepend=int(x[0]))
    return np.nonzero(d == (1 if subida else -1))[0]


def avaliar_deteccao(estado, verdade, dt: float) -> dict:
    """Compara o estado do gatilho com a verdade, amostra a amostra.

    Latência de ligar: tempo entre o início de um trecho acima do limite e o
    gatilho ligar; de desligar: entre o fim do trecho e o gatilho desligar.
    """
    e = np.asarray(estado, dtype=bool)
    v = np.asarray(verdade, dtype=bool)
    vp, fp, fn = int(np.sum(e & v)), int(np.sum(e & ~v)), int(np.sum(~e & v))
    precisao = vp / (vp + fp) if vp + fp else 0.0
    recall = vp / (vp + fn) if vp + fn else 0.0

    def latencias(subida: bool):
        saida = []
        for i in _bordas(v, subida):
            alvo = np.nonzero(e[i:] == subida)[0]
            if alvo.size:
                saida.append(float(alvo[0] * dt))
        return saida

    return {
        "precisao": precisao,
        "recall": recall,
        "f1": 2 * precisao * recall / (precisao + recall) if precisao + recall else 0.0,
        "latencia_liga_s": latencias(True),
        "latencia_desliga_s": latencias(False),
        "comutacoes": int(np.sum(np.diff(e.astype(int)) != 0)),
    }


class VotacaoQuadros:
    """Alerta quando há "sem protetor" em pelo menos n dos últimos m quadros verificados."""

    def __init__(self, n: int = 6, m: int = 10):
        self.n = n
        self._janela: deque[bool] = deque(maxlen=m)

    def adicionar(self, sem_protetor: bool | None) -> bool:
        if sem_protetor is not None:  # quadro sem rosto não conta como voto
            self._janela.append(bool(sem_protetor))
        return sum(self._janela) >= self.n

    def limpar(self) -> None:
        self._janela.clear()
