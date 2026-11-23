"""Figura 3: o ruído no tempo, na frequência e em tempo-frequência.

fig03a_tempo        S1: forma de onda, zoom nas agulhadas, média e variância deslizantes
fig03b_espectro     S1: DEP de Welch com harmônicas k·f0; S3: fundamentais das 8 máquinas
fig03c_bandas       S3: níveis em 1/3 de oitava, dB(Z) × dB(A)
fig03d_tempo_freq   S4: espectrograma e zoom num impacto, STFT × wavelet contínua
Grava tabelas/caracterizacao.csv com as métricas de cada cenário.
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
from scipy import signal  # noqa: E402

from monitor import graficos as g  # noqa: E402
from monitor.dados import carregar_sintetico  # noqa: E402
from monitor.ruido import espectral as es  # noqa: E402
from monitor.ruido import niveis as nv  # noqa: E402
from monitor.ruido.ponderacao import ponderar  # noqa: E402
from monitor.ruido.tempo_freq import escalograma, espectrograma  # noqa: E402


def sombrear_ligada(ax, intervalos, rotulo=True):
    for i, (a, b) in enumerate(intervalos):
        ax.axvspan(a, b, color=g.FAIXA_NEUTRA, lw=0, zorder=0,
                   label="máquina ligada (gabarito)" if (rotulo and i == 0) else None)


def figura_tempo(fs, p, gab):
    maq = gab["maquinas"][0]
    f0 = maq["f0_hz"]
    t = np.arange(p.size) / fs
    fig, axs = plt.subplots(4, 1, figsize=(g.DUAS_COLUNAS, 6.4), constrained_layout=True)

    bloco = int(0.005 * fs)  # envoltória mín./máx. a cada 5 ms (o sinal tem 2,9 milhões de amostras)
    seg = p[: p.size - p.size % bloco].reshape(-1, bloco)
    tc = (np.arange(seg.shape[0]) + 0.5) * bloco / fs
    axs[0].fill_between(tc, seg.min(axis=1), seg.max(axis=1), color=g.AZUL, lw=0)
    axs[0].set(xlim=(0, t[-1]), ylabel="p(t) (Pa)")
    axs[0].set_title("(a) Pressão sonora de uma máquina (S1): o pedal liga e desliga a costura")

    a, b = next((a, b) for a, b in maq["intervalos_ligada_s"] if b - a > 1.5)
    t0 = a + 1.0
    sel = (t >= t0) & (t < t0 + 0.06)
    tz, pz = (t[sel] - t0) * 1000, p[sel]
    axs[1].plot(tz, pz, color=g.AZUL, lw=0.7)
    picos, _ = signal.find_peaks(np.abs(pz), distance=int(0.8 * fs / f0))
    picos = picos[np.argsort(np.abs(pz[picos]))[::-1][:2]]
    if picos.size == 2:
        x1, x2 = np.sort(tz[picos])
        y = 1.08 * np.max(np.abs(pz))
        axs[1].annotate("", xy=(x1, y), xytext=(x2, y), arrowprops={"arrowstyle": "<->", "color": g.TINTA_2, "lw": 0.8})
        axs[1].text((x1 + x2) / 2, y * 1.04, f"T0 = 1/f0 = {g.virgula(1000 / f0)} ms", ha="center", va="bottom",
                    fontsize=7, color=g.TINTA_2)
        axs[1].set_ylim(-1.25 * np.max(np.abs(pz)), 1.35 * np.max(np.abs(pz)))
    axs[1].set(xlim=(0, 60), xlabel="tempo a partir de t0 (ms)", ylabel="p(t) (Pa)")
    axs[1].set_title("(b) Zoom de 60 ms: cada agulhada excita as ressonâncias da estrutura")

    tm, media, var = nv.media_variancia_deslizantes(p, fs, janela_s=0.5, passo_s=0.05)
    lim_media = max(5.0, 1.3 * float(np.max(np.abs(media))) * 1000)
    sombrear_ligada(axs[2], maq["intervalos_ligada_s"], rotulo=False)
    axs[2].plot(tm, media * 1000, color=g.AZUL, lw=0.9)
    axs[2].set(xlim=(0, t[-1]), ylim=(-lim_media, lim_media), ylabel="média (mPa)")
    axs[2].set_title("(c) Média em janelas de 0,5 s: fica perto de zero (faixas cinza: máquina ligada, pelo gabarito)")
    sombrear_ligada(axs[3], maq["intervalos_ligada_s"], rotulo=False)
    axs[3].plot(tm, var, color=g.AZUL, lw=0.9)
    axs[3].set(xlim=(0, t[-1]), xlabel="tempo (s)", ylabel="variância (Pa²)")
    axs[3].set_title("(d) Variância em janelas de 0,5 s: segue os ciclos da máquina, o ruído não é estacionário")
    return fig, {"cv_variancia": float(np.std(var) / np.mean(var)), "media_max_mpa": float(np.max(np.abs(media)) * 1000)}


def figura_espectro(fs1, p1, gab1, fs3, p3, gab3):
    f, P = es.psd_welch(p1, fs1, 1.0)
    _, PA = es.psd_welch(ponderar(p1, fs1, "A"), fs1, 1.0)
    f0 = gab1["maquinas"][0]["f0_hz"]
    f0e = es.estimar_f0(f, P)
    hs = es.harmonicas(f, P, f0e, n=15)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(g.DUAS_COLUNAS, 2.9), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [2.2, 1]})
    ax1.semilogx(f[1:], es.psd_db(P[1:]), color=g.AZUL, lw=0.7, label="sem ponderação, dB(Z)")
    ax1.semilogx(f[1:], es.psd_db(PA[1:]), color=g.LARANJA, lw=0.7, label="com ponderação A")
    ax1.plot([h["freq_hz"] for h in hs], [h["nivel_db"] for h in hs], ls="none", marker="o", ms=3.5,
             mfc="none", mec=g.TINTA, mew=0.7, label=f"harmônicas k·f0, k = 1 a {len(hs)}")
    topo = float(np.max(es.psd_db(P[1:]))) + 6
    for i, r in enumerate(gab1["maquinas"][0]["ressonancias_hz"]):
        ax1.axvline(r, color=g.TINTA_SUAVE, lw=0.6, ls=":", zorder=1)
    ax1.text(gab1["maquinas"][0]["ressonancias_hz"][0], topo - 1, "ressonâncias da estrutura ", ha="right",
             va="top", fontsize=6.5, color=g.TINTA_SUAVE)
    ax1.set(xlim=(20, 20000), ylim=(topo - 85, topo), xlabel="Frequência (Hz)",
            ylabel="DEP (dB re (20 µPa)²/Hz)")
    ax1.set_title(f"(a) S1: f0 estimado {g.virgula(f0e, 2)} Hz, gabarito {g.virgula(f0, 2)} Hz")
    ax1.legend(loc="upper right", facecolor="white", frameon=True, edgecolor="none", framealpha=1.0)

    # S3: as fundamentais das 8 máquinas aparecem como picos entre 60 e 100 Hz
    f3, P3 = es.psd_welch(p3, fs3, 0.25)  # resolução de 0,25 Hz para separar máquinas próximas
    verdade = np.array(sorted(m["f0_hz"] for m in gab3["maquinas"]))
    faixa = (f3 >= 58) & (f3 <= 100)
    nivel = es.psd_db(P3[faixa])
    idx, _ = signal.find_peaks(nivel, prominence=3.0, distance=int(0.6 / 0.25))
    detectados = f3[faixa][idx]
    casados = {}
    for v in verdade:
        if detectados.size:
            j = int(np.argmin(np.abs(detectados - v)))
            if abs(detectados[j] - v) <= 0.5:
                casados[v] = float(detectados[j])
    ax2.plot(f3[faixa], nivel, color=g.AZUL, lw=0.7)
    ax2.plot(list(casados.values()), es.psd_db(P3[np.searchsorted(f3, list(casados.values()))]), ls="none",
             marker="o", ms=3.5, mfc="none", mec=g.TINTA, mew=0.7)
    y_topo = float(np.max(nivel)) + 4
    ax2.plot(verdade, np.full(verdade.size, y_topo), ls="none", marker="v", ms=4, color=g.TINTA_2)
    ax2.set(xlim=(58, 100), ylim=(y_topo - 40, y_topo + 3), xlabel="Frequência (Hz)")
    ax2.set_title(f"(b) S3: {len(casados)} de {verdade.size} máquinas\n(▼ f0 do gabarito, ○ pico detectado)")
    erro = [abs(casados[v] - v) for v in casados]
    return fig, {"f0_estimado_s1": f0e, "f0_gabarito_s1": f0, "harmonicas_s1": len(hs),
                 "maquinas_identificadas_s3": len(casados), "erro_medio_f0_s3_hz": float(np.mean(erro)) if erro else None}


def figura_bandas(fs, p):
    f, P = es.psd_welch(p, fs, 1.0)
    _, PA = es.psd_welch(ponderar(p, fs, "A"), fs, 1.0)
    fc, lz = es.bandas_terco_oitava(f, P, 25, 10000)
    _, la = es.bandas_terco_oitava(f, PA, 25, 10000)
    lzeq, laeq = nv.leq(p), nv.leq(ponderar(p, fs, "A"))
    x = np.arange(fc.size)
    fig, ax = plt.subplots(figsize=(g.DUAS_COLUNAS, 2.6), constrained_layout=True)
    ax.fill_between(x, la, lz, where=lz > la, color=g.AZUL, alpha=0.08, lw=0, label="atenuação da ponderação A")
    ax.plot(x, lz, color=g.AZUL, marker="o", ms=3, lw=1.0, label=f"dB(Z): total {g.virgula(lzeq)} dB")
    ax.plot(x, la, color=g.LARANJA, marker="o", ms=3, lw=1.0, label=f"dB(A): total {g.virgula(laeq)} dB(A)")
    ax.set_xticks(x, [g.rotulo_freq(v) for v in fc], rotation=90)
    ax.set(xlim=(-0.5, x[-1] + 0.5), xlabel="Frequência central da banda de 1/3 de oitava (Hz)",
           ylabel="Nível da banda (dB)")
    ax.set_title(f"(c) S3, 8 máquinas: a ponderação A atenua os graves; a banda mais forte em dB(A) é a de "
                 f"{g.rotulo_freq(float(fc[np.argmax(la)]))} Hz")
    ax.legend(loc="lower right")
    return fig, {"LZeq_s3": lzeq, "LAeq_s3": laeq, "banda_dominante_A_hz": float(fc[np.argmax(la)]),
                 "banda_dominante_Z_hz": float(fc[np.argmax(lz)])}


def largura_menos6db(t, linha_db, t_centro, busca_s=0.02):
    """Duração (s) em que a linha fica a até 6 dB do seu pico perto de t_centro."""
    perto = np.nonzero(np.abs(t - t_centro) <= busca_s)[0]
    pk = perto[np.argmax(linha_db[perto])]
    limiar = linha_db[pk] - 6
    esq, dir_ = pk, pk
    while esq > 0 and linha_db[esq - 1] >= limiar:
        esq -= 1
    while dir_ < linha_db.size - 1 and linha_db[dir_ + 1] >= limiar:
        dir_ += 1
    passo = t[1] - t[0]
    return float(t[dir_] - t[esq] + passo)


def figura_tempo_frequencia(fs, p, gab):
    duracao = 20.0
    f, tt, S = espectrograma(p[: int(duracao * fs)], fs, janela_s=0.05, sobreposicao=0.75)
    sel = (f >= 40) & (f <= 10000)
    vmax = float(S[sel].max())
    eventos = [e for e in gab["eventos_rebitadeira_s"] if e < duracao]

    fig = plt.figure(figsize=(g.DUAS_COLUNAS, 5.2), constrained_layout=True)
    grade = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    ax1 = fig.add_subplot(grade[0, :])
    m = ax1.pcolormesh(tt, f[sel], S[sel], cmap=g.MAPA_SEQUENCIAL, vmin=vmax - 60, vmax=vmax, shading="auto",
                       rasterized=True)
    ax1.set_yscale("log")
    ax1.plot(eventos, np.full(len(eventos), 9000), ls="none", marker="v", ms=5, color=g.TINTA,
             label="impacto da rebitadeira (gabarito)")
    ax1.set(ylim=(40, 10000), xlim=(0, duracao), xlabel="tempo (s)", ylabel="Frequência (Hz)")
    ax1.set_xticks(np.arange(0, duracao + 1, 2))
    ax1.set_title("(a) S4: espectrograma (STFT, janela de 50 ms), ciclos das máquinas e impactos")
    ax1.legend(loc="lower right", facecolor="white", frameon=True, edgecolor="none")
    fig.colorbar(m, ax=ax1, label="DEP (dB re (20 µPa)²/Hz)", pad=0.01)

    te = next(e for e in eventos if 1.0 < e < duracao - 1.0)
    i0, i1 = int((te - 0.15) * fs), int((te + 0.15) * fs)
    trecho = p[i0:i1]
    f2, t2, S2 = espectrograma(trecho, fs, janela_s=0.05, sobreposicao=0.9)
    t2 = t2 - 0.15
    fw, tw, W = escalograma(trecho, fs, fmin=50, fmax=8000, n_freqs=90)
    tw = tw - 0.15
    Wdb = 10 * np.log10(W / W.max() + 1e-12)
    S2rel = S2 - S2[(f2 >= 50) & (f2 <= 8000)].max()

    alvo = 4000.0
    larg_stft = largura_menos6db(t2, S2[np.argmin(np.abs(f2 - alvo))], 0.0)
    larg_cwt = largura_menos6db(tw, Wdb[np.argmin(np.abs(fw - alvo))], 0.0)

    ax2 = fig.add_subplot(grade[1, 0])
    s2 = (f2 >= 50) & (f2 <= 8000)
    ax2.pcolormesh(t2 * 1000, f2[s2], S2rel[s2], cmap=g.MAPA_SEQUENCIAL, vmin=-50, vmax=0, shading="auto",
                   rasterized=True)
    ax2.set_yscale("log")
    ax2.set(ylim=(50, 8000), xlim=(-125, 125), xlabel="tempo em torno do impacto (ms)", ylabel="Frequência (Hz)")
    ax2.set_title(f"(b) STFT: impacto com {g.virgula(larg_stft * 1000, 0)} ms em 4 kHz")
    ax3 = fig.add_subplot(grade[1, 1], sharey=ax2)
    m3 = ax3.pcolormesh(tw * 1000, fw, Wdb, cmap=g.MAPA_SEQUENCIAL, vmin=-50, vmax=0, shading="auto", rasterized=True)
    ax3.set(xlim=(-125, 125), xlabel="tempo em torno do impacto (ms)")
    ax3.set_title(f"(c) Wavelet: impacto com {g.virgula(larg_cwt * 1000, 1)} ms em 4 kHz")
    fig.colorbar(m3, ax=[ax2, ax3], label="dB relativo ao máximo", pad=0.01)
    for ax in (ax2, ax3):
        ax.axhline(alvo, color=g.TINTA_SUAVE, lw=0.6, ls=":")
    return fig, {"impacto_s": te, "largura_stft_4k_ms": larg_stft * 1000, "largura_cwt_4k_ms": larg_cwt * 1000}


def metricas_cenario(nome):
    fs, p, gab = carregar_sintetico(nome)
    pa = ponderar(p, fs, "A")
    las = nv.ponderacao_temporal(pa, fs, nv.TAU_SLOW)[:: fs // 10]
    f, P = es.psd_welch(p, fs, 1.0)
    return {
        "cenario": nome,
        "laeq_db_a": round(nv.leq(pa), 2),
        "lzeq_db": round(nv.leq(p), 2),
        "lcpeak_db": round(nv.nivel_pico(ponderar(p, fs, "C")), 2),
        **{k: round(v, 2) for k, v in nv.niveis_estatisticos(las).items()},
        **{k: round(v, 3) for k, v in es.metricas_espectrais(f, P).items()},
    }


def main() -> None:
    g.aplicar_estilo()
    fs1, p1, gab1 = carregar_sintetico("S1")
    fs3, p3, gab3 = carregar_sintetico("S3")
    fs4, p4, gab4 = carregar_sintetico("S4")
    resumo = {}
    for nome, (fig, info) in {
        "fig03a_tempo": figura_tempo(fs1, p1, gab1),
        "fig03b_espectro": figura_espectro(fs1, p1, gab1, fs3, p3, gab3),
        "fig03c_bandas": figura_bandas(fs3, p3),
        "fig03d_tempo_freq": figura_tempo_frequencia(fs4, p4, gab4),
    }.items():
        print(f"figura: {g.salvar(fig, nome)}")
        resumo.update(info)
    for k, v in resumo.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    linhas = [metricas_cenario(n) for n in ("S1", "S2", "S5", "S3", "S4")]
    g.PASTA_TABELAS.mkdir(exist_ok=True)
    with open(g.PASTA_TABELAS / "caracterizacao.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    for linha in linhas:
        print("  " + ", ".join(f"{k}={v}" for k, v in linha.items()))


if __name__ == "__main__":
    main()
