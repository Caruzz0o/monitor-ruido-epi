"""Diagrama de blocos do sistema (fig01), no padrão dos livros de Sinais e Sistemas.

Cada bloco é uma operação sobre o sinal; o nome do sinal vai sobre cada seta.

    python scripts/10_fluxograma.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor import graficos as g  # noqa: E402

ALTURA = 6.0  # altura das caixas, em unidades do eixo


def bloco(ax, x0, x1, y, texto, legenda=None, tam=7.5, dentro=None):
    ax.add_patch(Rectangle((x0, y - ALTURA / 2), x1 - x0, ALTURA, fill=False, ec="black", lw=0.8))
    if dentro:  # segunda linha, menor, dentro da caixa
        ax.text((x0 + x1) / 2, y + 0.9, texto, ha="center", va="center", fontsize=tam)
        ax.text((x0 + x1) / 2, y - 1.5, dentro, ha="center", va="center", fontsize=6.5)
    else:
        ax.text((x0 + x1) / 2, y, texto, ha="center", va="center", fontsize=tam)
    if legenda:
        ax.text((x0 + x1) / 2, y - ALTURA / 2 - 1.2, legenda, ha="center", va="top", fontsize=6.5)


def seta(ax, x0, y0, x1, y1, sinal=None, lado="cima"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, mutation_scale=7, shrinkA=0, shrinkB=0))
    if sinal and lado == "cima":
        ax.text((x0 + x1) / 2, y0 + 0.8, sinal, ha="center", va="bottom", fontsize=7)
    elif sinal:
        ax.text(x0 + 1.0, (y0 + y1) / 2, sinal, ha="left", va="center", fontsize=7)


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                         "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(g.DUAS_COLUNAS, 2.2))
    ax.set(xlim=(0, 100), ylim=(-6, 30))
    ax.axis("off")

    # cadeia de medição do áudio
    y1 = 22
    caixas = [(7, 19, "Microfone", "modo exclusivo"),
              (25.5, 35.5, "$H_A(z)$", "ponderação A"),
              (42, 50, r"$(\cdot)^2$", "quadrado"),
              (57.5, 68.5, r"$\frac{1}{N}\sum(\cdot)$", "média em 1 s"),
              (75, 88, r"$10\,\log_{10}\frac{(\cdot)}{p_0^2}$", "nível em dB(A)")]
    sinais = ["$x[n]$", "$x_A[n]$", "$x_A^2[n]$", "$P_A[k]$"]
    seta(ax, 0.5, y1, 7, y1, "$p(t)$")
    for (x0, x1, txt, leg) in caixas:
        bloco(ax, x0, x1, y1, txt, leg)
    for (_, a, _, _), (b, _, _, _), s in zip(caixas, caixas[1:], sinais):
        seta(ax, a, y1, b, y1, s)
    # a saída L_Aeq[k] desce e entra no gatilho, no começo da segunda linha
    ax.plot([88, 97, 97, 2, 2], [y1, y1, 13.5, 13.5, 6], color="black", lw=0.8)
    ax.text(92.5, y1 + 0.8, "$L_{Aeq}[k]$", ha="center", va="bottom", fontsize=7)

    # gatilho e verificação do protetor
    y2 = 6
    seta(ax, 2, y2, 9, y2)
    bloco(ax, 9, 24, y2, "Gatilho", dentro="(histerese)")
    seta(ax, 24, y2, 34, y2, "$g[k]$")
    bloco(ax, 34, 60, y2, "Verificação do protetor", dentro="(wavelet 2D e Random Forest)")
    seta(ax, 60, y2, 72, y2, "alerta")
    seta(ax, 47, -5.5, 47, y2 - ALTURA / 2, "quadro da câmera", lado="direita")

    print(g.salvar(fig, "fig01_fluxograma"))


if __name__ == "__main__":
    main()
