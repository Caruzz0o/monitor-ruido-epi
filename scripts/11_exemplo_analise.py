import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa
from monitor.dados import carregar_sintetico
from monitor.ruido import espectral as es
from monitor.ruido import niveis as nv
from monitor.ruido.ponderacao import ponderar
from monitor.ruido.tempo_freq import (escalograma,
                                      espectrograma)
from monitor.sistema.gatilho import GatilhoRuido

fs, p, gab = carregar_sintetico("S1")  # Pa, 48 kHz
pA = ponderar(p, fs, "A")  # ponderação A
t, L = nv.leq_deslizante(pA, fs, janela_s=1.0)
tm, med, var = nv.media_variancia_deslizantes(
    p, fs, janela_s=0.5, passo_s=0.05)
f, P = es.psd_welch(p, fs, resolucao_hz=1.0)
f0 = es.estimar_f0(f, P)  # frequência fundamental
harm = es.harmonicas(f, P, f0, n=15)
fA, PA = es.psd_welch(pA, fs, resolucao_hz=1.0)
fc, Lb = es.bandas_terco_oitava(fA, PA, 25, 10000)
fe, te, S = espectrograma(p, fs, janela_s=0.05,
                          sobreposicao=0.75)  # STFT
fw, tw, W = escalograma(p[:int(fs)], fs, 20, 8000)
gatilho = GatilhoRuido()  # histerese
estado = [gatilho.atualizar(Lk, 1.0) for Lk in L]

forte = max(harm, key=lambda h: h["nivel_db"])["k"]
print(f"LAeq = {nv.leq(pA):.2f} dB(A), f0 = {f0:.2f} Hz, harmônica mais forte: k = {forte}")
