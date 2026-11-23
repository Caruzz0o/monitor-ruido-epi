"""Treina e compara o classificador "com/sem protetor" nos recortes do SH17.

Uso:
  python scripts/06_classificador_sh17.py --sh17 dados/sh17 [--razao 1.0] [--salvar-recortes]

1. Conta as marcações de orelha e de abafador e recorta com classes equilibradas
   (todos os abafadores e o mesmo número de orelhas, sorteadas).
2. Para cada conjunto de características (pixels, fft2d, wavelet2d, hog, cor, wavelet2d+cor)
   roda validação cruzada de 5 dobras com o SVM e o Random Forest do OpenCV; recortes da
   mesma foto ficam sempre na mesma dobra.
3. Grava tabelas/classificador.csv, figuras/fig05a_recortes.png (exemplos dos recortes),
   figuras/fig05b_classificador.png e o melhor modelo em modelos/epi_<características>_<clf>.

O SH17 (CC BY-NC-SA 4.0, ~14 GB) é baixado pelo grupo no Kaggle:
https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection
"""

import argparse
import csv
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from monitor import graficos as g  # noqa: E402
from monitor.visao import caracteristicas as ca  # noqa: E402
from monitor.visao import classificador as cl  # noqa: E402
from monitor.visao.sh17 import contar_marcacoes, extrair_recortes  # noqa: E402

CONJUNTOS = {
    "pixels": ("pixels",),
    "fft2d": ("fft2d",),
    "wavelet2d": ("wavelet2d",),
    "hog": ("hog",),
    "cor": ("cor",),
    "wavelet2d+cor": ("wavelet2d", "cor"),
}
ROTULO = {cl.SEM_PROTETOR: "sem protetor (orelha)", cl.COM_PROTETOR: "com protetor (abafador)"}
NOME_EXIBICAO = {"pixels": "pixels", "fft2d": "FFT-2D", "wavelet2d": "wavelet 2D", "hog": "HOG",
                 "cor": "cor (HSV)", "wavelet2d+cor": "wavelet 2D + cor"}


def figura_recortes(recortes, y):
    """Exemplos de recortes de cada classe, para o artigo e para conferir os rótulos."""
    return g.mosaico(recortes, y, ROTULO, "Recortes do SH17 usados no classificador (redimensionados para 96 × 96 px)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sh17", required=True, help="pasta do SH17 (com images/ e labels/)")
    ap.add_argument("--razao", type=float, default=1.0, help="orelhas por abafador (1,0 = classes equilibradas)")
    ap.add_argument("--limite", type=int, help="máximo de recortes por classe")
    ap.add_argument("--k", type=int, default=5, help="dobras da validação cruzada")
    ap.add_argument("--idx-orelha", type=int, nargs="*", help="índices da classe 'ear', se preciso forçar")
    ap.add_argument("--idx-abafador", type=int, nargs="*", help="índices da classe 'earmuffs'")
    ap.add_argument("--salvar-recortes", action="store_true", help="grava os recortes em dados/recortes/")
    a = ap.parse_args()

    total = contar_marcacoes(a.sh17, a.idx_orelha, a.idx_abafador)
    print(f"marcações no dataset: {total['orelha']} orelhas, {total['abafador']} abafadores "
          f"(em {total['imagens']} imagens)")
    recortes, y, origens = extrair_recortes(a.sh17, limite_por_classe=a.limite, razao_orelhas=a.razao,
                                            idx_orelha=a.idx_orelha, idx_abafador=a.idx_abafador,
                                            destino=RAIZ / "dados" / "recortes" if a.salvar_recortes else None)
    n_sem, n_com = int(np.sum(y == cl.SEM_PROTETOR)), int(np.sum(y == cl.COM_PROTETOR))
    grupos = [o.split("#")[0] for o in origens]
    print(f"recortes usados: {n_sem} sem protetor, {n_com} com protetor, de {len(set(grupos))} fotos")
    if min(n_sem, n_com) < 2 * a.k:
        sys.exit("poucos recortes em uma das classes para a validação cruzada")

    # lista exata do que foi usado: vai para o git no lugar das imagens (que não cabem lá)
    g.PASTA_TABELAS.mkdir(exist_ok=True)
    with open(g.PASTA_TABELAS / "recortes_sh17.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["imagem", "linha_do_rotulo", "classe", "largura_px", "altura_px"])
        for origem, classe, rec in zip(origens, y, recortes):
            imagem, linha = origem.split("#")
            w.writerow([imagem, linha, "sem_protetor" if classe == cl.SEM_PROTETOR else "com_protetor",
                        rec.shape[1], rec.shape[0]])

    g.aplicar_estilo()
    print(f"figura: {g.salvar(figura_recortes(recortes, y), 'fig05a_recortes')}")

    linhas, melhor = [], None
    for nome, tipos in CONJUNTOS.items():
        X = np.stack([ca.extrair(r, tipos) for r in recortes])
        for clf in ("svm", "rf"):
            r = cl.validacao_cruzada(X, y, tipo=clf, k=a.k, grupos=grupos)
            linha = {"caracteristicas": nome, "classificador": clf, "n_caracteristicas": X.shape[1],
                     **{k: round(v, 4) for k, v in r.items() if isinstance(v, float)},
                     "f1_desvio": round(float(np.std(r["f1_dobras"])), 4),
                     "matriz_confusao": r["matriz_confusao"]}
            linhas.append(linha)
            print(f"{nome:<14}{clf:<4} acurácia {r['acuracia']:.3f}  F1 {r['f1']:.3f} "
                  f"(±{np.std(r['f1_dobras']):.3f})  matriz [com, sem] {r['matriz_confusao']}")
            if melhor is None or r["f1"] > melhor[0]:
                melhor = (r["f1"], nome, clf, X)

    g.PASTA_TABELAS.mkdir(exist_ok=True)
    with open(g.PASTA_TABELAS / "classificador.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    fig, ax = plt.subplots(figsize=(g.DUAS_COLUNAS, 2.6), constrained_layout=True)
    x = np.arange(len(CONJUNTOS))
    for desloc, clf, cor, rotulo in ((-0.2, "svm", g.AZUL, "SVM (cv2.ml)"),
                                     (0.2, "rf", g.LARANJA, "Random Forest (cv2.ml)")):
        valores = [next(l["f1"] for l in linhas if l["caracteristicas"] == n and l["classificador"] == clf)
                   for n in CONJUNTOS]
        ax.bar(x + desloc, valores, 0.38, color=cor, label=rotulo)
    ax.axhline(0.5, color=g.TINTA_SUAVE, lw=0.8, ls=":", label="acaso (classes equilibradas)")
    ax.set_xticks(x, [NOME_EXIBICAO[n] for n in CONJUNTOS])
    ax.set(ylim=(0, 1.15), ylabel="F1 (classe sem protetor)")
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title(f"SH17: {n_sem} orelhas e {n_com} abafadores, {a.k} dobras por foto. Melhor: "
                 f"{NOME_EXIBICAO[melhor[1]]} + {melhor[2].upper()}, F1 = {g.virgula(melhor[0], 2)}")
    ax.legend(loc="upper center", ncols=3)  # faixa acima das barras, que ficam abaixo de 0,9
    print(f"figura: {g.salvar(fig, 'fig05b_classificador')}")

    _, nome, clf, X = melhor
    pad = cl.Padronizador.ajustar(X)
    modelo = cl.treinar(cl.criar(clf, X.shape[1]), pad.aplicar(X), y)
    base = RAIZ / "modelos" / f"epi_{nome}_{clf}"
    cl.salvar(modelo, pad, base)
    print(f"melhor modelo salvo em {base}.yml\npara a demo: python scripts/05_demo_camera.py --microfone "
          f"--modelo {base.relative_to(RAIZ)} --tipo {clf} --carac {','.join(CONJUNTOS[nome])}")


if __name__ == "__main__":
    main()
