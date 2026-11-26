"""Modelo de protetor no mesmo enquadramento da webcam, a partir do SH17.

O script 06 treina com os recortes justos marcados no SH17. A demo, porém, recorta as
laterais do rosto encontrado pelo detector. Este script gera recortes do SH17 exatamente
como a demo faz (rosto → regiões das orelhas), rotula cada região pelas marcações do
dataset e:
  1. mede quanto o modelo do script 06 acerta nesse enquadramento;
  2. treina e compara os classificadores com esses recortes (validação cruzada por foto);
  3. salva o melhor como modelos/epi_camera_<características>_<classificador>.

Uso:
  python scripts/07_modelo_para_camera.py --sh17 dados/sh17
Gera tabelas/classificador_camera.csv, tabelas/recortes_camera_sh17.csv,
figuras/fig05c_recortes_camera.png e figuras/fig05d_camera.png.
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
from monitor.visao.sh17 import recortes_estilo_camera  # noqa: E402

CONJUNTOS = {
    "pixels": ("pixels",),
    "fft2d": ("fft2d",),
    "wavelet2d": ("wavelet2d",),
    "hog": ("hog",),
    "cor": ("cor",),
    "wavelet2d+cor": ("wavelet2d", "cor"),
}
NOME_EXIBICAO = {"pixels": "pixels", "fft2d": "FFT-2D", "wavelet2d": "wavelet 2D", "hog": "HOG",
                 "cor": "cor (HSV)", "wavelet2d+cor": "wavelet 2D + cor"}
ROTULO = {cl.SEM_PROTETOR: "sem protetor (região da orelha)", cl.COM_PROTETOR: "com protetor (região da orelha)"}
PASTA_CLASSE = {cl.SEM_PROTETOR: "sem_protetor", cl.COM_PROTETOR: "com_protetor"}
CACHE = RAIZ / "dados" / "recortes" / "camera"  # fora do git; o script 99 apaga junto com o SH17
EMPATE_F1 = 0.01  # diferenças menores que isso são empate técnico
TRANSFORMADAS = ("fft2d", "wavelet2d")  # no empate, prefere o conjunto com transformada (conteúdo da disciplina)


def carregar_cache():
    recortes, rotulos, origens = [], [], []
    for classe, nome in PASTA_CLASSE.items():
        for arq in sorted((CACHE / nome).glob("*.png")):
            img = cv2.imread(str(arq))
            if img is not None:
                recortes.append(img)
                rotulos.append(classe)
                origens.append(arq.stem.replace("__", "#", 1))
    return recortes, np.array(rotulos, dtype=np.int32), origens


def salvar_cache(recortes, y, origens):
    for classe, nome in PASTA_CLASSE.items():
        (CACHE / nome).mkdir(parents=True, exist_ok=True)
        for antigo in (CACHE / nome).glob("*.png"):  # não misturar com recortes de uma versão anterior
            antigo.unlink()
    for rec, classe, origem in zip(recortes, y, origens):
        cv2.imwrite(str(CACHE / PASTA_CLASSE[int(classe)] / f"{origem.replace('#', '__')}.png"), rec)


def equilibrar(y, origens, semente=0):
    """Índices de um sorteio equilibrado: a classe maior é sorteada até ficar do tamanho da menor.

    Ordena pelas origens antes de sortear, para o resultado ser o mesmo com os recortes
    vindos do cache ou gerados na hora.
    """
    ordem = np.array(sorted(range(len(origens)), key=lambda i: origens[i]))
    rng = np.random.default_rng(semente)
    idx_com, idx_sem = ordem[y[ordem] == cl.COM_PROTETOR], ordem[y[ordem] == cl.SEM_PROTETOR]
    n = min(idx_com.size, idx_sem.size)
    return np.sort(np.concatenate([rng.choice(idx_com, n, replace=False), rng.choice(idx_sem, n, replace=False)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sh17", required=True, help="pasta do SH17 (com images/ e labels/)")
    ap.add_argument("--k", type=int, default=5, help="dobras da validação cruzada")
    ap.add_argument("--sorteios", type=int, default=5,
                    help="sorteios das regiões sem protetor (a comparação usa a média deles)")
    ap.add_argument("--max-imagens-orelha", type=int, default=800, help="imagens só com orelhas a examinar")
    ap.add_argument("--modelo-justo", default="modelos/epi_hog_svm", help="modelo do script 06 a comparar")
    ap.add_argument("--tipo-justo", default="svm", choices=("svm", "rf"))
    ap.add_argument("--carac-justo", default="hog")
    ap.add_argument("--refazer", action="store_true", help="refaz os recortes mesmo se já estiverem guardados")
    ap.add_argument("--so-figuras", action="store_true",
                    help="só refaz as figuras fig05c e fig05d com a tabela já salva (não treina nem troca o modelo)")
    a = ap.parse_args()

    if CACHE.exists() and not a.refazer:
        recortes, y, origens = carregar_cache()
        print(f"recortes guardados em {CACHE} (use --refazer para gerar de novo)")
    else:
        print("gerando recortes no enquadramento da câmera (detecção de rosto em cada foto)...")
        recortes, y, origens = recortes_estilo_camera(a.sh17, max_imagens_orelha=a.max_imagens_orelha)
        salvar_cache(recortes, y, origens)
    print(f"regiões rotuladas: {int(np.sum(y == cl.SEM_PROTETOR))} sem protetor, "
          f"{int(np.sum(y == cl.COM_PROTETOR))} com protetor")
    # Há bem mais regiões sem protetor; cada sorteio pega delas o mesmo número das com protetor.
    # Um sorteio só muda a ordem dos métodos de uma rodada para outra, por isso a média de vários.
    recortes_todos, y_todos = recortes, y
    grupos_todos = np.array([o.split("#")[0] for o in origens])  # foto de origem
    sorteios = [equilibrar(y_todos, origens, semente=s) for s in range(a.sorteios)]
    idx0 = sorteios[0]  # o 1º sorteio vai para a figura de exemplos, a tabela de recortes e o modelo final
    recortes, y, origens = [recortes_todos[i] for i in idx0], y_todos[idx0], [origens[i] for i in idx0]
    n_cada = int(np.sum(y == cl.COM_PROTETOR))
    print(f"após equilibrar: {n_cada} de cada classe, de {len(set(grupos_todos[idx0]))} fotos; "
          f"{a.sorteios} sorteios das regiões sem protetor")
    if n_cada < 2 * a.k:
        sys.exit("poucas regiões rotuladas para a validação cruzada")

    g.PASTA_TABELAS.mkdir(exist_ok=True)
    with open(g.PASTA_TABELAS / "recortes_camera_sh17.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["imagem", "regiao", "classe", "largura_px", "altura_px"])
        for origem, classe, rec in zip(origens, y, recortes):
            imagem, regiao = origem.split("#")
            w.writerow([imagem, regiao, "sem_protetor" if classe == cl.SEM_PROTETOR else "com_protetor",
                        rec.shape[1], rec.shape[0]])

    g.aplicar_estilo()
    print(f"figura: {g.salvar(g.mosaico(recortes, y, ROTULO, 'Regiões das orelhas no enquadramento da câmera'), 'fig05c_recortes_camera')}")

    # 1. o modelo dos recortes justos, aplicado neste enquadramento
    base = RAIZ / a.modelo_justo
    transferido = None
    if base.with_suffix(".yml").exists():
        modelo, pad = cl.carregar(base, a.tipo_justo)
        X = np.stack([ca.extrair(r, tuple(a.carac_justo.split(","))) for r in recortes])
        transferido = cl.metricas(y, cl.prever(modelo, pad.aplicar(X)))
        print(f"modelo do script 06 ({base.name}) neste enquadramento: acurácia {transferido['acuracia']:.3f}, "
              f"F1 {transferido['f1']:.3f}, matriz [com, sem] {transferido['matriz_confusao']}")

    if a.so_figuras:
        with open(g.PASTA_TABELAS / "classificador_camera.csv", encoding="utf-8") as arq:
            linhas = [{**l, "f1": float(l["f1"]), "f1_desvio": float(l["f1_desvio"])} for l in csv.DictReader(arq)]
        figura_f1(linhas, transferido)
        return

    # 2. treinado com recortes neste enquadramento: k dobras (por foto) em cada sorteio, média dos sorteios
    linhas = []
    usados = np.unique(np.concatenate(sorteios))
    for nome, tipos in CONJUNTOS.items():
        X_todos = np.zeros((len(recortes_todos), ca.extrair(recortes_todos[usados[0]], tipos).size), np.float32)
        for i in usados:
            X_todos[i] = ca.extrair(recortes_todos[i], tipos)
        for clf in ("svm", "rf"):
            rs = [cl.validacao_cruzada(X_todos[idx], y_todos[idx], tipo=clf, k=a.k, semente=s,
                                       grupos=list(grupos_todos[idx]))
                  for s, idx in enumerate(sorteios)]
            f1_dobras = [f for r in rs for f in r["f1_dobras"]]
            media = {k: round(float(np.mean([r[k] for r in rs])), 4) for k, v in rs[0].items() if isinstance(v, float)}
            matriz = np.sum([r["matriz_confusao"] for r in rs], axis=0).tolist()
            linhas.append({"caracteristicas": nome, "classificador": clf, **media,
                           "f1_desvio": round(float(np.std(f1_dobras)), 4),
                           "f1_desvio_sorteios": round(float(np.std([r["f1"] for r in rs])), 4),
                           "matriz_confusao_somada": matriz})
            print(f"{nome:<14}{clf:<4} acurácia {media['acuracia']:.3f}  F1 {media['f1']:.3f} "
                  f"(±{np.std(f1_dobras):.3f} nas dobras, ±{np.std([r['f1'] for r in rs]):.3f} entre sorteios)  "
                  f"matriz somada [com, sem] {matriz}", flush=True)

    # escolha: o maior F1; em empate técnico, primeiro o conjunto que usa uma transformada,
    # depois o Random Forest, que dá a chance de "sem protetor" (fração de votos) usada no
    # filtro passa-baixas e na média das orelhas da demo (o SVM dá só 0 ou 1)
    maior = max(l["f1"] for l in linhas)
    empatados = [l for l in linhas if l["f1"] >= maior - EMPATE_F1]
    com_transformada = [l for l in empatados if any(t in l["caracteristicas"] for t in TRANSFORMADAS)]
    empatados = com_transformada or empatados
    escolhido = max([l for l in empatados if l["classificador"] == "rf"] or empatados, key=lambda l: l["f1"])
    melhor = (escolhido["f1"], escolhido["caracteristicas"], escolhido["classificador"],
              np.stack([ca.extrair(r, CONJUNTOS[escolhido["caracteristicas"]]) for r in recortes]))
    print(f"escolhido: {escolhido['caracteristicas']} + {escolhido['classificador']} (F1 {escolhido['f1']:.3f}; "
          f"maior F1 {maior:.3f}; empatados: {[(l['caracteristicas'], l['classificador']) for l in empatados]})")
    with open(g.PASTA_TABELAS / "classificador_camera.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    figura_f1(linhas, transferido)

    _, nome, clf, X = melhor
    pad = cl.Padronizador.ajustar(X)
    modelo = cl.treinar(cl.criar(clf, X.shape[1]), pad.aplicar(X), y)
    for antigo in (RAIZ / "modelos").glob("epi_camera_*"):  # um só modelo de câmera, para o --modelo auto
        antigo.unlink()
    base = RAIZ / "modelos" / f"epi_camera_{nome}_{clf}"
    cl.salvar(modelo, pad, base)
    print(f"modelo para a câmera salvo em {base}.yml\npara a demo: python scripts/05_demo_camera.py --microfone "
          f"--modelo {base.relative_to(RAIZ)} --tipo {clf} --carac {','.join(CONJUNTOS[nome])}")


def figura_f1(linhas, transferido):
    """fig05d: F1 de cada combinação de características e classificador (barras: desvio nas dobras)."""
    fig, ax = plt.subplots(figsize=(g.DUAS_COLUNAS, 2.4), constrained_layout=True)
    x = np.arange(len(CONJUNTOS))
    for desloc, clf, cor, rotulo in ((-0.2, "svm", g.AZUL, "SVM"), (0.2, "rf", g.LARANJA, "Random Forest")):
        sel = [next(l for l in linhas if l["caracteristicas"] == n and l["classificador"] == clf) for n in CONJUNTOS]
        ax.bar(x + desloc, [l["f1"] for l in sel], 0.38, color=cor, label=rotulo,
               yerr=[l["f1_desvio"] for l in sel], error_kw={"elinewidth": 0.7, "capsize": 2, "ecolor": g.TINTA})
    ax.axhline(0.5, color=g.TINTA_SUAVE, lw=0.8, ls=":", label="acaso")
    if transferido is not None:
        ax.axhline(transferido["f1"], color=g.TINTA, lw=1.0, ls="--", label="treino com recortes justos")
    ax.set_xticks(x, [NOME_EXIBICAO[n] for n in CONJUNTOS])
    ax.set(ylim=(0, 1.1), ylabel="F1 (sem protetor)")
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(loc="upper center", ncols=4, fontsize=6.5)
    print(f"figura: {g.salvar(fig, 'fig05d_camera')}")


if __name__ == "__main__":
    main()
