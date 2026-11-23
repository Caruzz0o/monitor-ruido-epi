"""Figura 2: ponderação A obtida de H(s) e o erro da transformada bilinear.

(a) curvas A e C analógicas, o filtro A digital (bilinear, 48 kHz) e os valores
    nominais da IEC 61672-1;
(b) desvio do filtro digital em relação à curva analógica para fs = 48 e 96 kHz.
Também grava tabelas/ponderacao_A.csv e tabelas/polos_zeros_A.csv.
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
from monitor.ruido import ponderacao as pd  # noqa: E402

TAXAS = (48000, 96000)


def main() -> None:
    g.aplicar_estilo()
    f = np.geomspace(10, 20000, 800)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(g.DUAS_COLUNAS, 2.7), constrained_layout=True)
    ax1.semilogx(f, pd.resposta_analogica_db(f, "A"), color=g.AZUL, lw=1.6, label="A analógica, $H_A(s)$")
    ax1.semilogx(f, pd.resposta_digital_db(f, 48000, "A"), color=g.LARANJA, lw=1.0,
                 label="A digital (bilinear, 48 kHz)")
    ax1.semilogx(f, pd.resposta_analogica_db(f, "C"), color=g.AQUA, lw=1.0, label="C analógica, $H_C(s)$")
    ax1.plot(pd.FREQ_EXATAS, pd.TABELA_A, ls="none", marker="o", ms=2.6, color=g.TINTA,
             label="A nominal (IEC 61672-1)")
    ax1.set(xlim=(10, 20000), ylim=(-75, 8), xlabel="Frequência (Hz)", ylabel="Ganho (dB)")
    ax1.set_title("(a) Ponderações em frequência")
    ax1.legend(loc="lower right")

    linhas = {}
    for fs, cor in zip(TAXAS, (g.AZUL, g.LARANJA)):
        fv = f[f < 0.999 * fs / 2]
        desvio = pd.resposta_digital_db(fv, fs, "A") - pd.resposta_analogica_db(fv, "A")
        ax2.semilogx(fv, desvio, color=cor, lw=1.2, label=f"fs = {fs // 1000} kHz")
        linhas[fs] = pd.resposta_digital_db(pd.FREQ_EXATAS, fs, "A")
    d10k = float(pd.resposta_digital_db([10000.0], 48000, "A")[0] - pd.resposta_analogica_db([10000.0], "A")[0])
    ax2.annotate(f"{g.virgula(d10k)} dB em 10 kHz", xy=(10000, d10k), xytext=(900, -9),
                 fontsize=7, color=g.TINTA_2, arrowprops={"arrowstyle": "-", "color": g.TINTA_SUAVE, "lw": 0.6})
    ax2.axhline(0, color=g.EIXO, lw=0.8)
    ax2.set(xlim=(10, 20000), ylim=(-16, 1.5), xlabel="Frequência (Hz)",
            ylabel="Filtro digital − analógico (dB)")
    ax2.set_title("(b) Erro de compressão da bilinear (warping)")
    ax2.legend(loc="lower left")
    caminho = g.salvar(fig, "fig02_ponderacao_A")

    g.PASTA_TABELAS.mkdir(exist_ok=True)
    analog = pd.resposta_analogica_db(pd.FREQ_EXATAS, "A")
    with open(g.PASTA_TABELAS / "ponderacao_A.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["f_nominal_hz", "iec_nominal_db", "analogica_db", "digital_48k_db", "desvio_48k_db",
                    "digital_96k_db", "desvio_96k_db"])
        for i, fn in enumerate(pd.FREQ_NOMINAIS):
            w.writerow([fn, pd.TABELA_A[i], round(analog[i], 3), round(linhas[48000][i], 3),
                        round(linhas[48000][i] - analog[i], 3), round(linhas[96000][i], 3),
                        round(linhas[96000][i] - analog[i], 3)])

    z, p, k = pd.zpk_analogico("A")
    zd, pdig, kd = pd.zpk_digital(48000, "A")
    with open(g.PASTA_TABELAS / "polos_zeros_A.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["tipo", "plano_s_rad_s", "freq_hz", "plano_z_48k"])
        for s, zz in zip(np.sort(z), np.sort(zd.real)[::-1][: len(z)]):
            w.writerow(["zero", round(float(s.real), 3), 0.0, round(float(zz), 6)])
        for s, zz in zip(np.sort(p.real)[::-1], np.sort(pdig.real)[::-1]):
            w.writerow(["polo", round(float(s), 3), round(float(-s / (2 * np.pi)), 3), round(float(zz), 6)])

    banda = (pd.FREQ_NOMINAIS >= 10) & (pd.FREQ_NOMINAIS <= 5000)
    print(f"analógica × tabela IEC: máx |dif| = {np.max(np.abs(analog - pd.TABELA_A)):.3f} dB")
    print(f"digital 48 kHz × analógica, bandas de 10 Hz a 5 kHz: máx |dif| = "
          f"{np.max(np.abs(linhas[48000][banda] - analog[banda])):.3f} dB")
    print(f"desvio em 10 kHz: 48 kHz {d10k:+.2f} dB | 96 kHz "
          f"{float(linhas[96000][pd.FREQ_NOMINAIS == 10000][0] - analog[pd.FREQ_NOMINAIS == 10000][0]):+.2f} dB")
    print(f"ganho analógico k_A = {k:.6e}")
    print(f"figura: {caminho}")


if __name__ == "__main__":
    main()
