"""Exposição ocupacional ao ruído pela NR-15, Anexo 1, e comparação entre fatores de troca.

Regras do Anexo 1 usadas aqui:
  item 2  medição com ponderação "A" e resposta lenta (SLOW);
  item 4  nível intermediário: vale a máxima exposição do nível imediatamente mais elevado;
  item 5  acima de 115 dB(A) a exposição não é permitida sem proteção adequada;
  item 6  efeito combinado: se C1/T1 + C2/T2 + ... + Cn/Tn > 1, a exposição está
          acima do limite de tolerância (Cn = tempo exposto ao nível n,
          Tn = máxima exposição diária permissível a esse nível).
"""

from __future__ import annotations

import math

import numpy as np

# Quadro do Anexo 1 da NR-15: (nível em dB(A), máxima exposição diária permissível em minutos)
TABELA_NR15 = (
    (85, 480), (86, 420), (87, 360), (88, 300), (89, 270), (90, 240), (91, 210),
    (92, 180), (93, 160), (94, 135), (95, 120), (96, 105), (98, 75), (100, 60),
    (102, 45), (104, 35), (105, 30), (106, 25), (108, 20), (110, 15), (112, 10),
    (114, 8), (115, 7),
)
JORNADA_MIN = 480.0


def tempo_maximo_nr15(nivel_dba: float) -> float:
    """Máxima exposição diária permissível (minutos) para um nível em dB(A).

    Abaixo de 85 dB(A) o Quadro não impõe limite (retorna infinito). Acima de
    115 dB(A) a exposição não é permitida sem proteção adequada (retorna 0).
    O nível é arredondado a 0,1 dB, a resolução usual dos medidores.
    """
    nivel = round(float(nivel_dba), 1)
    if nivel < TABELA_NR15[0][0]:
        return math.inf
    if nivel > TABELA_NR15[-1][0]:
        return 0.0
    for nivel_tabela, minutos in TABELA_NR15:
        if nivel <= nivel_tabela:
            return float(minutos)
    return 0.0  # inalcançável


def dose_nr15(niveis_dba, duracoes_min) -> float:
    """Dose diária pelo item 6 do Anexo 1: D = Σ Cn/Tn (1,0 = 100 % do limite)."""
    dose = 0.0
    for nivel, c in zip(np.atleast_1d(niveis_dba), np.atleast_1d(duracoes_min)):
        t = tempo_maximo_nr15(nivel)
        if c <= 0 or math.isinf(t):
            continue
        if t == 0.0:
            return math.inf
        dose += float(c) / t
    return dose


def tempo_maximo_q(nivel_dba, criterio: float = 85.0, q: float = 5.0, jornada_min: float = JORNADA_MIN):
    """Tempo permitido pela fórmula contínua T(L) = jornada / 2^((L − criterio)/q), em minutos.

    Com q = 5 dB a fórmula aproxima o Quadro da NR-15; com q = 3 dB corresponde
    ao critério de igual energia.
    """
    return jornada_min / 2 ** ((np.asarray(nivel_dba, dtype=float) - criterio) / q)


def dose_q(niveis_dba, duracoes_min, criterio: float = 85.0, q: float = 5.0,
           limiar: float | None = None, jornada_min: float = JORNADA_MIN) -> float:
    """Dose pela fórmula contínua; níveis abaixo do limiar (se dado) não contam."""
    niveis = np.atleast_1d(np.asarray(niveis_dba, dtype=float))
    c = np.atleast_1d(np.asarray(duracoes_min, dtype=float))
    if limiar is not None:
        c = np.where(niveis >= limiar, c, 0.0)
    return float(np.sum(c / tempo_maximo_q(niveis, criterio, q, jornada_min)))


def nivel_medio(niveis_dba, duracoes_min, q: float = 3.0) -> float:
    """Nível médio para o fator de troca q.

    Lmed = (q/log10 2)·log10( Σ ti·10^(Li·log10(2)/q) / Σ ti ).
    Com q ≈ 3 dB é o Leq (igual energia); com q = 5 dB é a média usada na NR-15.
    """
    niveis = np.atleast_1d(np.asarray(niveis_dba, dtype=float))
    t = np.atleast_1d(np.asarray(duracoes_min, dtype=float))
    k = math.log10(2) / q
    return float(np.log10(np.sum(t * 10 ** (k * niveis)) / np.sum(t)) / k)


def dose_projetada(dose: float, duracao_min: float, jornada_min: float = JORNADA_MIN) -> float:
    """Projeta para a jornada inteira a dose medida num período parcial."""
    return dose * jornada_min / duracao_min
