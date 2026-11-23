"""Estilo das figuras do artigo (matplotlib): paleta validada e tamanhos do template IEEE.

Paleta categórica sempre na mesma ordem (azul, laranja, verde-água, amarelo),
validada para daltonismo. Verde-água e amarelo têm contraste baixo sobre o branco:
quando aparecem, vão com legenda ou rótulo direto. Mapas de intensidade
(espectrograma, escalograma) usam uma rampa de um só tom, do claro ao escuro.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

RAIZ = Path(__file__).resolve().parents[1]
PASTA_FIGURAS = RAIZ / "figuras"
PASTA_TABELAS = RAIZ / "tabelas"

UMA_COLUNA = 3.5  # largura em polegadas (IEEE, uma coluna)
DUAS_COLUNAS = 7.16  # largura em polegadas (IEEE, página inteira)

AZUL, LARANJA, AQUA, AMARELO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SERIES = (AZUL, LARANJA, AQUA, AMARELO)
TINTA, TINTA_2, TINTA_SUAVE = "#0b0b0b", "#52514e", "#898781"
GRADE, EIXO = "#e1e0d9", "#c3c2b7"
CRITICO = "#d03b3b"  # estado "acima do limite"; sempre acompanhado de rótulo
FAIXA_NEUTRA = "#f0efec"

MAPA_SEQUENCIAL = LinearSegmentedColormap.from_list(
    "azul_sequencial",
    ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)


def aplicar_estilo() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "text.color": TINTA,
        "axes.edgecolor": EIXO,
        "axes.labelcolor": TINTA_2,
        "xtick.color": TINTA_2,
        "ytick.color": TINTA_2,
        "axes.grid": True,
        "grid.color": GRADE,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.0,
        "legend.frameon": False,
        "axes.prop_cycle": cycler(color=SERIES),
        "axes.formatter.use_locale": False,
    })


def salvar(fig, nome: str) -> Path:
    PASTA_FIGURAS.mkdir(exist_ok=True)
    caminho = PASTA_FIGURAS / f"{nome}.png"
    fig.savefig(caminho)
    plt.close(fig)
    return caminho


def mosaico(recortes, rotulos, nomes: dict, titulo: str, n: int = 8, semente: int = 0, lado: int = 96):
    """Figura com n exemplos de recortes de cada classe (uma linha por classe)."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(semente)
    rotulos = np.asarray(rotulos)
    fig, axs = plt.subplots(len(nomes), n, figsize=(DUAS_COLUNAS, 1.1 * len(nomes)), constrained_layout=True,
                            squeeze=False)
    for linha, (classe, nome) in enumerate(nomes.items()):
        idx = np.nonzero(rotulos == classe)[0]
        escolha = rng.choice(idx, size=min(n, idx.size), replace=False) if idx.size else []
        for k in range(n):
            ax = axs[linha, k]
            ax.axis("off")
            if k < len(escolha):
                rec = cv2.resize(recortes[escolha[k]], (lado, lado), interpolation=cv2.INTER_AREA)
                ax.imshow(cv2.cvtColor(rec, cv2.COLOR_BGR2RGB))
        axs[linha, 0].set_title(nome, loc="left", fontsize=7.5, fontweight="bold")
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    return fig


def virgula(valor: float, casas: int = 1) -> str:
    """Número com vírgula decimal (padrão brasileiro) e sinal de menos tipográfico."""
    return f"{valor:.{casas}f}".replace(".", ",").replace("-", "−")


def rotulo_freq(f: float) -> str:
    """'31,5', '1k', '1,25k' ... para eixos de bandas."""
    if f >= 1000:
        v = f / 1000
        return (f"{v:g}".replace(".", ",")) + "k"
    return f"{f:g}".replace(".", ",")
