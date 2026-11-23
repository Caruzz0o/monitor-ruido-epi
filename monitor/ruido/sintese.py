"""Ruído sintético de uma linha de costura de bonés, com gabarito.

Uma máquina de costura é modelada com o conteúdo da disciplina:

  agulhadas   trem de impulsos com frequência instantânea f0(t) = pontos por minuto ÷ 60;
  estrutura   resposta ao impulso h(t), soma de ressonâncias de 2ª ordem
              H(s) = ωn² / (s² + 2ζωn·s + ωn²); o ruído de impacto é trem * h (convolução);
  eixo/motor  série de Fourier com harmônicas de f0(t);
  pedal       ciclos liga/desliga com rampas de aceleração, então f0 varia no tempo.

A linha soma N máquinas independentes e um ruído de fundo rosa. A rebitadeira de
ilhós gera impactos isolados. Cada cenário é calibrado para um LAeq-alvo, e o
gabarito guarda tudo o que foi sorteado (f0 de cada máquina, ciclos, impactos).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy import signal

from .niveis import leq
from .ponderacao import ponderar

FS_PADRAO = 48000
LIMITE_NR15_DBA = 85.0


@dataclass(frozen=True)
class Ressonancia:
    freq_hz: float
    amortecimento: float  # ζ
    amplitude: float


RESSONANCIAS_PADRAO = (
    Ressonancia(650.0, 0.04, 1.0),
    Ressonancia(1800.0, 0.03, 0.6),
    Ressonancia(3400.0, 0.02, 0.35),
    Ressonancia(5200.0, 0.015, 0.2),
)


@dataclass(frozen=True)
class Cenario:
    nome: str
    descricao: str
    n_maquinas: int
    laeq_alvo: float
    duracao_s: float = 60.0
    rebitadeira: bool = False
    fundo_rel_db: float = -15.0  # ruído de fundo em relação às máquinas
    semente: int = 0


CENARIOS_PADRAO = (
    Cenario("S1", "1 máquina de costura (posição do operador)", 1, 78.0, semente=1),
    Cenario("S2", "linha com 3 máquinas", 3, 83.0, semente=2),
    Cenario("S3", "linha com 8 máquinas", 8, 88.0, semente=3),
    Cenario("S4", "8 máquinas e rebitadeira de ilhós", 8, 93.0, rebitadeira=True, semente=4),
    Cenario("S5", "linha com 5 máquinas, perto do limite", 5, 86.0, semente=5),
)
# inclui blocos perto do limite (S5), o caso em que a decisão é difícil
SEQUENCIA_PADRAO = ("S1", "S2", "S5", "S2", "S3", "S5", "S4", "S1")


def resposta_impulso_estrutura(fs: float, ressonancias=RESSONANCIAS_PADRAO, duracao_s: float = 0.06) -> np.ndarray:
    """h(t) = Σ A·e^(−ζωn·t)·sen(ωd·t), a resposta ao impulso de sistemas de 2ª ordem (normalizada)."""
    t = np.arange(int(round(duracao_s * fs))) / fs
    h = np.zeros_like(t)
    for r in ressonancias:
        wn = 2 * np.pi * r.freq_hz
        wd = wn * np.sqrt(1 - r.amortecimento**2)
        h += r.amplitude * np.exp(-r.amortecimento * wn * t) * np.sin(wd * t)
    return h / np.max(np.abs(h))


def ciclos_pedal(duracao_s: float, rng, ligado_s=(2.0, 8.0), desligado_s=(0.8, 4.0)) -> list[tuple[float, float]]:
    """Intervalos (início, fim), em segundos, em que o operador mantém o pedal acionado."""
    intervalos = []
    t = rng.uniform(0.0, desligado_s[1])
    while t < duracao_s:
        d = rng.uniform(*ligado_s)
        intervalos.append((float(t), float(min(t + d, duracao_s))))
        t += d + rng.uniform(*desligado_s)
    return intervalos


def perfil_f0(t, intervalos, f0_hz: float, rampa_s: float = 0.25) -> np.ndarray:
    """f0(t): sobe em rampa até f0_hz ao acionar o pedal e desce até zero ao soltá-lo."""
    f = np.zeros_like(t)
    for a, b in intervalos:
        env = np.minimum(np.clip((t - a) / rampa_s, 0, 1), np.clip((b + rampa_s - t) / rampa_s, 0, 1))
        f = np.maximum(f, f0_hz * env)
    return f


def maquina_costura(duracao_s: float, fs: float, f0_hz: float, rng, ressonancias=RESSONANCIAS_PADRAO,
                    intervalos=None, jitter: float = 0.01, n_harmonicas: int = 6, peso_motor: float = 0.5):
    """Ruído de uma máquina. Retorna (x, intervalos ligada, instantes das agulhadas em s)."""
    n = int(round(duracao_s * fs))
    t = np.arange(n) / fs
    if intervalos is None:
        intervalos = ciclos_pedal(duracao_s, rng)
    f_inst = perfil_f0(t, intervalos, f0_hz)
    fase = np.cumsum(f_inst) / fs  # em ciclos

    # agulhadas: uma por ciclo completo, com pequena irregularidade (jitter)
    idx = np.nonzero(np.diff(np.floor(fase)) > 0)[0] + 1
    desvio = np.round(rng.normal(0.0, jitter / f0_hz, idx.size) * fs).astype(int)
    idx_j = np.clip(idx + desvio, 0, n - 1)
    amp = (f_inst[idx] / f0_hz) * (1 + 0.1 * rng.standard_normal(idx.size))
    trem = np.zeros(n)
    np.add.at(trem, idx_j, amp)
    impacto = signal.fftconvolve(trem, resposta_impulso_estrutura(fs, ressonancias))[:n]

    # eixo e motor: série de Fourier na fase acumulada (a fundamental acompanha f0(t))
    motor = np.zeros(n)
    for k in range(1, n_harmonicas + 1):
        motor += k**-1.2 * np.sin(2 * np.pi * k * fase + rng.uniform(0, 2 * np.pi))
    motor *= f_inst / f0_hz

    def unit(v):
        r = np.sqrt(np.mean(v**2))
        return v / r if r > 0 else v

    return unit(impacto) + peso_motor * unit(motor), intervalos, idx_j / fs


def ruido_rosa(n: int, rng) -> np.ndarray:
    """Ruído rosa (−3 dB por oitava): ruído branco filtrado por um IIR de 3ª ordem (filtro de Kellet)."""
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1.0, -2.494956002, 2.017265875, -0.522189400]
    descarte = 4800
    x = signal.lfilter(b, a, rng.standard_normal(n + descarte))[descarte:]
    return x / np.sqrt(np.mean(x**2))


def rebitadeira(n: int, fs: float, rng, intervalo_medio_s: float = 6.0):
    """Impactos da prensa de ilhós: estalo de banda larga mais um baque grave. Retorna (x, instantes)."""
    x = np.zeros(n)
    dur = int(0.15 * fs)
    tt = np.arange(dur) / fs
    baque = np.exp(-tt / 0.03) * np.sin(2 * np.pi * 180.0 * tt)
    tempos = []
    t = rng.exponential(intervalo_medio_s)
    while t < n / fs - 0.2:
        i = int(t * fs)
        estalo = rng.standard_normal(dur) * np.exp(-tt / 0.004)
        x[i:i + dur] += 4.0 * estalo + 2.0 * baque
        tempos.append(round(float(t), 4))
        t += rng.exponential(intervalo_medio_s) + 0.5
    return x, tempos


def gerar_cenario(c: Cenario, fs: int = FS_PADRAO):
    """Gera um cenário calibrado. Retorna (p em Pa, gabarito)."""
    rng = np.random.default_rng(c.semente)
    n = int(round(c.duracao_s * fs))
    total = np.zeros(n)
    maquinas = []
    for i in range(c.n_maquinas):
        ppm = rng.uniform(4000.0, 5500.0)  # pontos por minuto (faixa típica, a confirmar)
        f0 = ppm / 60.0
        ganho_db = 0.0 if i == 0 else -rng.uniform(3.0, 9.0)  # a máquina 0 é a do operador
        ress = tuple(replace(r, freq_hz=r.freq_hz * rng.uniform(0.92, 1.08)) for r in RESSONANCIAS_PADRAO)
        x, intervalos, _ = maquina_costura(c.duracao_s, fs, f0, rng, ressonancias=ress)
        total += 10 ** (ganho_db / 20) * x
        maquinas.append({
            "pontos_por_minuto": round(ppm, 1),
            "f0_hz": round(f0, 4),
            "ganho_db": round(ganho_db, 2),
            "ressonancias_hz": [round(r.freq_hz, 1) for r in ress],
            "intervalos_ligada_s": [[round(a, 3), round(b, 3)] for a, b in intervalos],
        })
    rms_maquinas = float(np.sqrt(np.mean(total**2)))
    total += ruido_rosa(n, rng) * rms_maquinas * 10 ** (c.fundo_rel_db / 20)
    eventos = []
    if c.rebitadeira:
        impactos, eventos = rebitadeira(n, fs, rng)
        total += impactos * rms_maquinas

    # pressão acústica não tem componente contínua: passa-altas de 20 Hz (como o microfone).
    # Sem ele, a área positiva de h(t) deixaria um nível DC enquanto a máquina está ligada.
    total = signal.sosfilt(signal.butter(2, 20.0, "highpass", fs=fs, output="sos"), total)

    # calibração: um ganho único leva o LAeq ao valor-alvo (a ponderação A é linear)
    p = total * 10 ** ((c.laeq_alvo - leq(ponderar(total, fs, "A"))) / 20)
    gabarito = {
        **asdict(c),
        "fs": fs,
        "maquinas": maquinas,
        "eventos_rebitadeira_s": eventos,
        "laeq_calibrado": round(leq(ponderar(p, fs, "A")), 3),
    }
    return p, gabarito


def gerar_linha_do_tempo(sequencia=SEQUENCIA_PADRAO, duracao_bloco_s: float = 60.0, fs: int = FS_PADRAO,
                         cenarios=CENARIOS_PADRAO, semente: int = 100, rampa_s: float = 0.01):
    """Concatena blocos de cenários (ex.: S1 → S2 → S3 …) para testar o gatilho.

    Cada bloco tem LAeq conhecido, então a verdade é "acima do limite" quando o
    LAeq-alvo do bloco é ≥ 85 dB(A). Retorna (p em Pa, gabarito).
    """
    por_nome = {c.nome: c for c in cenarios}
    nr = max(1, int(rampa_s * fs))
    janela = np.ones(int(round(duracao_bloco_s * fs)))
    janela[:nr] = np.linspace(0, 1, nr)
    janela[-nr:] = np.linspace(1, 0, nr)
    partes, blocos = [], []
    for i, nome in enumerate(sequencia):
        c = replace(por_nome[nome], duracao_s=duracao_bloco_s, semente=semente + i)
        p, gab = gerar_cenario(c, fs)
        partes.append(p * janela)
        inicio = i * duracao_bloco_s
        blocos.append({
            "inicio_s": inicio,
            "fim_s": inicio + duracao_bloco_s,
            "cenario": nome,
            "laeq_alvo": c.laeq_alvo,
            "acima_do_limite": bool(c.laeq_alvo >= LIMITE_NR15_DBA),
            "laeq_calibrado": gab["laeq_calibrado"],
        })
    gabarito = {"fs": fs, "duracao_bloco_s": duracao_bloco_s, "sequencia": list(sequencia), "blocos": blocos}
    return np.concatenate(partes), gabarito


def verdade_acima_do_limite(gabarito_linha: dict, t) -> np.ndarray:
    """Para cada instante t (s), True se o bloco em vigor está acima do limite."""
    t = np.asarray(t, dtype=float)
    verdade = np.zeros(t.shape, dtype=bool)
    for b in gabarito_linha["blocos"]:
        verdade |= (t >= b["inicio_s"]) & (t < b["fim_s"]) & b["acima_do_limite"]
    return verdade
