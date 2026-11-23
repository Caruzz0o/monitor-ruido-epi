"""Figura 4: o gatilho na linha do tempo e a dose numa jornada simulada.

fig04a_gatilho  LAeq de 1 s (causal) e LAS na linha do tempo S1→S2→S5→S2→S3→S5→S4→S1,
                contra o gabarito; compara o gatilho com histerese a um gatilho
                ingênuo (LAS ≥ 85 dB(A), sem histerese nem tempo mínimo)
fig04b_dose     dose acumulada numa jornada de 8 h: Quadro da NR-15 (q = 5 dB)
                × critério de igual energia (q = 3 dB)
Grava tabelas/gatilho.csv e tabelas/dose_jornada.csv.
"""

import csv
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from monitor import graficos as g  # noqa: E402
from monitor.dados import carregar_gabarito, carregar_sintetico  # noqa: E402
from monitor.ruido import exposicao as ex  # noqa: E402
from monitor.ruido import niveis as nv  # noqa: E402
from monitor.ruido.ponderacao import ponderar  # noqa: E402
from monitor.ruido.sintese import verdade_acima_do_limite  # noqa: E402
from monitor.sistema.gatilho import ConfigGatilho, GatilhoRuido, avaliar_deteccao  # noqa: E402

JANELA_S = 1.0
# Jornada de 8 h (480 min) com almoço das 12:00 às 13:00, fora da jornada
JORNADA = (
    ("07:00", 90, "S2"), ("08:30", 90, "S3"), ("10:00", 15, "pausa"), ("10:15", 75, "S4"),
    ("11:30", 30, "S3"), ("13:00", 90, "S3"), ("14:30", 60, "S1"), ("15:30", 30, "S2"),
)
NIVEL_PAUSA = 65.0  # suposição para o local de pausa


def faixas(estado, t, dt):
    """Intervalos (início, duração) em que o estado é verdadeiro, para broken_barh."""
    e = np.asarray(estado, dtype=bool)
    saida, i = [], 0
    while i < e.size:
        if e[i]:
            j = i
            while j + 1 < e.size and e[j + 1]:
                j += 1
            saida.append((float(t[i] - dt / 2), float((j - i + 1) * dt)))
            i = j + 1
        else:
            i += 1
    return saida


def figura_gatilho():
    fs, p, gab = carregar_sintetico("linha_do_tempo")
    pa = ponderar(p, fs, "A")
    passo = fs // 10
    las = nv.ponderacao_temporal(pa, fs, nv.TAU_SLOW)[::passo]
    t_las = np.arange(las.size) * passo / fs
    t10, l10 = nv.leq_deslizante(pa, fs, JANELA_S, 1.0)
    t10 = t10 + JANELA_S / 2  # o valor só é conhecido no fim da janela

    cfg = ConfigGatilho()
    estado = GatilhoRuido(cfg).processar(l10, 1.0)
    verdade = verdade_acima_do_limite(gab, t10)
    m = avaliar_deteccao(estado, verdade, 1.0)
    ingenuo = las >= cfg.limiar_liga_db
    m_ing = avaliar_deteccao(ingenuo, verdade_acima_do_limite(gab, t_las), 0.1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(g.DUAS_COLUNAS, 4.4), sharex=True, constrained_layout=True,
                                   gridspec_kw={"height_ratios": [3, 1.3]})
    piso = float(np.floor(np.min(las[t_las > 2]) - 3))
    for b in gab["blocos"]:
        if b["acima_do_limite"]:
            ax1.axvspan(b["inicio_s"], b["fim_s"], color=g.CRITICO, alpha=0.07, lw=0)
        ax1.text((b["inicio_s"] + b["fim_s"]) / 2, 104.5, f"{b['cenario']} · {g.virgula(b['laeq_alvo'], 0)} dB(A)",
                 ha="center", va="top", fontsize=7, color=g.TINTA_2)
    ax1.plot(t_las, las, color=g.AQUA, lw=0.5, label="LAS (resposta lenta)")
    ax1.plot(t10, l10, color=g.AZUL, lw=1.0, label="LAeq de 1 s, entrada do gatilho")
    ax1.axhline(cfg.limiar_liga_db, color=g.CRITICO, lw=1.0, ls="--", label="liga: 85 dB(A), limite da NR-15")
    ax1.axhline(cfg.limiar_desliga_db, color=g.TINTA_SUAVE, lw=0.8, ls=":",
                label=f"desliga: {g.virgula(cfg.limiar_desliga_db)} dB(A)")
    ax1.set(ylim=(piso, 106), ylabel="Nível (dB(A))")
    ax1.set_title("(a) Linha do tempo sintética: blocos de 1 min com LAeq conhecido (faixas claras: acima do limite)")
    ax1.legend(loc="lower center", ncols=2, fontsize=6.5, facecolor="white", frameon=True, edgecolor="none",
               framealpha=1.0)

    linhas = [("gabarito", faixas(verdade, t10, 1.0), g.TINTA_SUAVE),
              ("gatilho com histerese", faixas(estado, t10, 1.0), g.AZUL),
              ("LAS ≥ 85 sem histerese", faixas(ingenuo, t_las, 0.1), g.LARANJA)]
    for k, (_, fx, cor) in enumerate(linhas):
        ax2.broken_barh(fx, (2 - k - 0.32, 0.64), facecolors=cor)
    ax2.set_yticks([2, 1, 0], [nome for nome, _, _ in linhas])
    ax2.set(xlim=(0, t_las[-1]), ylim=(-0.6, 2.6), xlabel="tempo (s)")
    ax2.grid(axis="y", visible=False)
    ax2.set_title(f"(b) Com histerese: {m['comutacoes']} comutações, F1 = {g.virgula(m['f1'], 2)}. "
                  f"Sem histerese: {m_ing['comutacoes']} comutações, F1 = {g.virgula(m_ing['f1'], 2)}")
    return fig, m, m_ing


def figura_dose():
    gab = carregar_gabarito()
    nivel = {k: v["laeq_wav"] for k, v in gab["cenarios"].items()}
    nivel["pausa"] = NIVEL_PAUSA

    fig, ax = plt.subplots(figsize=(g.DUAS_COLUNAS, 2.9), constrained_layout=True)
    acum5 = acum3 = 0.0
    tabela, fim_anterior = [], None
    for ini, dur, cen in JORNADA:
        h, mi = (int(v) for v in ini.split(":"))
        t0 = h + mi / 60
        L = nivel[cen]
        t5 = ex.tempo_maximo_nr15(L)
        t3 = float(ex.tempo_maximo_q(L, 85.0, 3.0))
        taxa5 = 0.0 if np.isinf(t5) else 1.0 / t5
        horas = t0 + np.arange(dur + 1) / 60
        minutos = np.arange(dur + 1)
        if fim_anterior is not None and fim_anterior[0] < t0:  # intervalo de almoço: a dose não muda
            ax.plot([fim_anterior[0], t0], [100 * acum5, 100 * acum5], color=g.AZUL, lw=0.8, ls=":")
            ax.plot([fim_anterior[0], t0], [100 * acum3, 100 * acum3], color=g.LARANJA, lw=0.8, ls=":")
        ax.plot(horas, 100 * (acum5 + minutos * taxa5), color=g.AZUL, lw=1.6)
        ax.plot(horas, 100 * (acum3 + minutos / t3), color=g.LARANJA, lw=1.6)
        tabela.append({"inicio": ini, "duracao_min": dur, "cenario": cen, "nivel_dba": L,
                       "t_max_nr15_min": None if np.isinf(t5) else t5, "dose_parcial_nr15": round(dur * taxa5, 4),
                       "t_max_q3_min": round(t3, 1), "dose_parcial_q3": round(dur / t3, 4)})
        acum5 += dur * taxa5
        acum3 += dur / t3
        ax.axvline(t0, color=g.GRADE, lw=0.6, zorder=0)
        ax.text(t0 + dur / 120, 4, f"{cen}\n{g.virgula(L, 0)}" if cen != "pausa" else "pausa", ha="center",
                va="bottom", fontsize=6.5, color=g.TINTA_2)
        fim_anterior = (t0 + dur / 60,)

    ax.axvspan(12, 13, color=g.FAIXA_NEUTRA, lw=0, zorder=0)
    ax.text(12.5, 60, "almoço\n(fora da\njornada)", ha="center", va="center", fontsize=6.5, color=g.TINTA_2)
    ax.axhline(100, color=g.CRITICO, lw=1.0, ls="--")
    ax.text(7.05, 103, "100 % = limite de tolerância", fontsize=6.5, color=g.CRITICO, va="bottom")
    ax.text(16.05, 100 * acum5, f"NR-15 (q = 5 dB): {100 * acum5:.0f} %", va="center", fontsize=7, color=g.TINTA)
    ax.text(16.05, 100 * acum3, f"igual energia (q = 3 dB): {100 * acum3:.0f} %", va="center", fontsize=7,
            color=g.TINTA)
    ax.plot([], [], color=g.AZUL, lw=1.6, label="Quadro da NR-15, Anexo 1 (q = 5 dB)")
    ax.plot([], [], color=g.LARANJA, lw=1.6, label="critério de igual energia (q = 3 dB)")
    ax.set_xticks(range(7, 17), [f"{h:02d}:00" for h in range(7, 17)])
    ax.set(xlim=(7, 16), ylim=(0, max(110, 100 * acum3 + 15)), xlabel="hora do dia",
           ylabel="dose acumulada (%)")
    ax.set_title("(c) Jornada simulada de 8 h com os níveis medidos nos cenários (rótulos: cenário e dB(A))")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93))

    niveis = [nivel[c] for _, _, c in JORNADA]
    duracoes = [d for _, d, _ in JORNADA]
    resumo = {
        "dose_nr15": ex.dose_nr15(niveis, duracoes),
        "dose_q3": ex.dose_q(niveis, duracoes, 85.0, 3.0),
        "nivel_medio_q5": ex.nivel_medio(niveis, duracoes, 5.0),
        "leq_q3": ex.nivel_medio(niveis, duracoes, 3.0),
    }
    return fig, tabela, resumo


def main() -> None:
    g.aplicar_estilo()
    fig, m, m_ing = figura_gatilho()
    print(f"figura: {g.salvar(fig, 'fig04a_gatilho')}")
    fig, tabela, resumo = figura_dose()
    print(f"figura: {g.salvar(fig, 'fig04b_dose')}")

    g.PASTA_TABELAS.mkdir(exist_ok=True)
    with open(g.PASTA_TABELAS / "gatilho.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["gatilho", "precisao", "recall", "f1", "comutacoes", "latencia_liga_s", "latencia_desliga_s"])
        for nome, r in (("histerese", m), ("ingenuo_LAS", m_ing)):
            w.writerow([nome, round(r["precisao"], 4), round(r["recall"], 4), round(r["f1"], 4), r["comutacoes"],
                        ";".join(f"{v:.1f}" for v in r["latencia_liga_s"]),
                        ";".join(f"{v:.1f}" for v in r["latencia_desliga_s"])])
    with open(g.PASTA_TABELAS / "dose_jornada.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=list(tabela[0]))
        w.writeheader()
        w.writerows(tabela)

    for nome, r in (("histerese", m), ("sem histerese (LAS)", m_ing)):
        print(f"gatilho {nome}: precisão {r['precisao']:.3f}, recall {r['recall']:.3f}, F1 {r['f1']:.3f}, "
              f"{r['comutacoes']} comutações, latência liga {r['latencia_liga_s']}, desliga {r['latencia_desliga_s']}")
    print(f"dose NR-15 = {100 * resumo['dose_nr15']:.1f} %, dose q=3 = {100 * resumo['dose_q3']:.1f} %, "
          f"nível médio q=5 = {resumo['nivel_medio_q5']:.1f} dB(A), Leq q=3 = {resumo['leq_q3']:.1f} dB(A)")


if __name__ == "__main__":
    main()
