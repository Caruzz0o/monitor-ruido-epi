"""Figuras do artigo com os dois ensaios do microfone: com e sem os efeitos de voz do Windows.

Lê as tabelas gravadas pelo script 08 (modo compartilhado = caminho normal do Windows, com
supressão de ruído e cancelamento de eco; modo exclusivo = direto do driver) e gera:
  fig06a_microfone_linearidade.png  microfone calibrado × app de decibelímetro (homogeneidade)
  fig06b_microfone_resposta.png     |H(jω)| das 3 varreduras e a diferença entre elas (invariância)
"""

import csv
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from monitor import graficos as g  # noqa: E402
from monitor.ruido import calibracao as cb  # noqa: E402

MODOS = {"compartilhado": ("com os efeitos do Windows", g.LARANJA, "s"),
         "exclusivo": ("modo exclusivo (sem os efeitos)", g.AZUL, "o")}


def ler_linearidade(modo):
    linhas = list(csv.DictReader(open(g.PASTA_TABELAS / f"microfone_linearidade_{modo}.csv", encoding="utf-8")))
    com_app = [l for l in linhas if l["app_db_a"]]
    mic = np.array([float(l["nivel_medido_db"]) for l in com_app])
    app = np.array([float(l["app_db_a"]) for l in com_app])
    return mic, app


def ler_resposta(modo):
    linhas = list(csv.reader(open(g.PASTA_TABELAS / f"microfone_resposta_{modo}.csv", encoding="utf-8")))
    d = np.array([[float(x) if x else np.nan for x in l] for l in linhas[1:]])
    info = json.loads((g.PASTA_TABELAS / f"microfone_resposta_{modo}.json").read_text(encoding="utf-8"))
    return d[:, 0], d[:, 1:], info


def main():
    g.aplicar_estilo()

    # (a) linearidade: o microfone calibrado deve seguir a diagonal do app
    fig, ax = plt.subplots(figsize=(g.UMA_COLUNA, 2.9), constrained_layout=True)
    todos = []
    for modo, (nome, cor, marca) in MODOS.items():
        mic, app = ler_linearidade(modo)
        reta = cb.ajustar_reta(mic, app)
        calibrado = mic + np.mean(app - mic)  # um único fator de calibração para todos os degraus
        todos += list(app)
        ax.plot(app, calibrado, marca, color=cor, mfc="none" if modo == "compartilhado" else cor, ms=5,
                label=f"{nome}\ninclinação {g.virgula(reta['inclinacao'], 2)}, "
                      f"desvio máx. {g.virgula(reta['desvio_max_db'], 1)} dB")
    lim = (min(todos) - 3, max(todos) + 3)
    ax.plot(lim, lim, ":", color=g.TINTA_SUAVE, lw=0.9, label="linear (microfone = app)")
    ax.set(xlim=lim, ylim=lim, xlabel="app de decibelímetro (dB(A))", ylabel="microfone calibrado (dB(A))")
    ax.set_title("Homogeneidade: degraus de +6 dB")
    ax.legend(fontsize=6, loc="lower right")
    print(f"figura: {g.salvar(fig, 'fig06a_microfone_linearidade')}")

    # (b) resposta em frequência e invariância no tempo
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(g.DUAS_COLUNAS, 2.7), constrained_layout=True)
    for modo, (nome, cor, _) in MODOS.items():
        f, R, info = ler_resposta(modo)
        atraso = np.mean(info["atraso_ms"])
        ax1.fill_between(f, np.nanmin(R, axis=1), np.nanmax(R, axis=1), color=cor, alpha=0.25, lw=0)
        ax1.semilogx(f, np.nanmedian(R, axis=1), color=cor, lw=1.0, label=f"{nome} (atraso {atraso:.0f} ms)")
        ax2.semilogx(f, np.nanmax(R, axis=1) - np.nanmin(R, axis=1), color=cor, lw=1.0, label=nome)
    ax1.set(xlabel="frequência (Hz)", ylabel="|H(jω)| relativo a 1 kHz (dB)", xlim=(20, 20000), ylim=(-55, 28))
    ax1.set_title("|H(jω)| = |Y(jω)/X(jω)|, 3 varreduras")
    ax1.legend(fontsize=6.5, loc="upper center")
    ax2.axhline(1.0, color=g.TINTA_SUAVE, lw=0.8, ls=":")
    ax2.axvspan(20, 500, color=g.FAIXA_NEUTRA, lw=0)
    ax2.text(100, 21, "alto-falante do\nnotebook fraco", fontsize=6.5, color=g.TINTA_2, ha="center")
    ax2.set(xlabel="frequência (Hz)", ylabel="diferença entre as 3 medidas (dB)", xlim=(20, 20000), ylim=(0, 34))
    ax2.set_title("Invariância: diferença entre medidas iguais")
    ax2.legend(fontsize=6.5, loc="upper right")
    print(f"figura: {g.salvar(fig, 'fig06b_microfone_resposta')}")


if __name__ == "__main__":
    main()
