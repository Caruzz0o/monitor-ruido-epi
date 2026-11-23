"""Ensaio do microfone como sistema linear: linearidade, calibração e resposta em frequência.

O computador toca sinais conhecidos pelo alto-falante e grava pelo microfone ao mesmo tempo.
Um app de decibelímetro no celular, ao lado do microfone, dá a referência em dB(A).

  python scripts/08_ensaio_microfone.py dispositivos
  python scripts/08_ensaio_microfone.py linearidade      ruído rosa em 5 volumes (cada degrau dobra a amplitude)
  python scripts/08_ensaio_microfone.py varredura        varredura 20 Hz–20 kHz, 3 vezes: H(jω) e h(t)
  python scripts/08_ensaio_microfone.py gravar --segundos 30 --nome ambiente
Opções comuns: --entrada N / --saida N (índices de "dispositivos"); --simular roda sem placa
de som, com um microfone de mentira, só para conferir as contas e os gráficos.

Antes: desligue os "aprimoramentos de áudio" do microfone no Windows e deixe o volume do
computador fixo do começo ao fim.
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402
from scipy.io import wavfile  # noqa: E402

from monitor import graficos as g  # noqa: E402
from monitor.dados import carregar_sintetico  # noqa: E402
from monitor.ruido import calibracao as cb  # noqa: E402
from monitor.ruido.microfone import ARQUIVO_CALIBRACAO  # noqa: E402
from monitor.ruido.niveis import leq  # noqa: E402
from monitor.ruido.ponderacao import resposta_analogica_db  # noqa: E402
from monitor.ruido.sintese import ruido_rosa  # noqa: E402

FS = 48000
NIVEIS_DB = (-38.0, -32.0, -26.0, -20.0, -14.0)  # RMS re fundo de escala; 6 dB = amplitude em dobro
F1, F2 = 20.0, 20000.0
ACOMODAR_S = 1.0  # descarta o começo de cada gravação (o alto-falante e o filtro A se acomodam)
FOLGA_INICIO_S, FOLGA_FIM_S = 0.3, 1.0  # silêncio antes e depois do sinal (latência e cauda)
PASTA_BRUTOS = RAIZ / "dados" / "brutos"  # fora do git


# ------------------------------------------------------------------ placa de som (ou simulação)
def equivalente_wasapi(indice: int, tipo: str) -> int:
    """O mesmo aparelho na API WASAPI (a lista MME corta os nomes em 31 letras)."""
    import sounddevice as sd

    nome = sd.query_devices(indice)["name"]
    canais = "max_input_channels" if tipo == "input" else "max_output_channels"
    for i, d in enumerate(sd.query_devices()):
        if (sd.query_hostapis(d["hostapi"])["name"] == "Windows WASAPI" and d[canais] > 0
                and (d["name"].startswith(nome) or nome.startswith(d["name"]))):
            return i
    raise SystemExit(f"não achei '{nome}' na API WASAPI; rode sem --exclusivo")


class PlacaDeSom:
    """Toca e grava ao mesmo tempo.

    Modo compartilhado (padrão do Windows): o som do microfone passa pelos efeitos do sistema
    (supressão de ruído, cancelamento de eco, ganho automático). Modo exclusivo (WASAPI): o
    programa fala direto com o driver, sem esses efeitos de software.
    """

    def __init__(self, entrada=None, saida=None, fs=FS, exclusivo=False):
        import sounddevice as sd

        self.sd = sd
        self.entrada = sd.default.device[0] if entrada is None else entrada
        self.saida = sd.default.device[1] if saida is None else saida
        self.extra = None
        self.modo = "exclusivo" if exclusivo else "compartilhado"
        if exclusivo:
            self.entrada = equivalente_wasapi(self.entrada, "input")
            self.saida = equivalente_wasapi(self.saida, "output")
            self.extra = sd.WasapiSettings(exclusive=True)
            fs = int(sd.query_devices(self.entrada)["default_samplerate"])  # o formato nativo é obrigatório
        self.fs = fs
        d_ent, d_sai = sd.query_devices(self.entrada), sd.query_devices(self.saida)
        self.nome_entrada, self.nome_saida = d_ent["name"], d_sai["name"]
        self.canais_entrada = d_ent["max_input_channels"] if exclusivo else 1
        self.canais_saida = d_sai["max_output_channels"] if exclusivo else min(2, d_sai["max_output_channels"])

    def _extra(self, duplex=True):
        if self.extra is None:
            return {}
        return {"extra_settings": (self.extra, self.extra) if duplex else self.extra}

    def tocar_e_gravar(self, x):
        dados = np.column_stack([x] * self.canais_saida).astype(np.float32)
        y = self.sd.playrec(dados, samplerate=self.fs, channels=self.canais_entrada,
                            device=(self.entrada, self.saida), dtype="float32", blocking=True, **self._extra())
        return y[:, 0].astype(float)  # 1º microfone do conjunto (somar os dois criaria interferência)

    def gravar(self, segundos):
        y = self.sd.rec(int(segundos * self.fs), samplerate=self.fs, channels=self.canais_entrada,
                        device=self.entrada, dtype="float32", blocking=True, **self._extra(duplex=False))
        return y[:, 0].astype(float)


class PlacaSimulada:
    """Microfone de mentira: graves e agudos atenuados, 12 ms de atraso, ruído de fundo e ganho fixo."""

    nome_entrada, nome_saida = "microfone simulado", "alto-falante simulado"

    def __init__(self, fs=FS, semente=0):
        self.fs = fs
        self.rng = np.random.default_rng(semente)
        self.sos = signal.butter(2, [120, 12000], "bandpass", fs=fs, output="sos")
        self.atraso = int(0.012 * fs)
        self.ganho = 0.3  # 0 dBFS no alto-falante → −10,5 dB no microfone

    def _sala(self, x):
        y = self.ganho * signal.sosfilt(self.sos, np.concatenate([np.zeros(self.atraso), x]))[: x.size]
        return y + 10 ** (-70 / 20) * self.rng.standard_normal(x.size)  # fundo da sala

    def tocar_e_gravar(self, x):
        return self._sala(np.asarray(x, float))

    def gravar(self, segundos):
        return self._sala(np.zeros(int(segundos * self.fs)))


def listar_dispositivos():
    """Microfones e alto-falantes (só a API MME do Windows, para a lista não repetir cada aparelho)."""
    import sounddevice as sd

    ent, sai = sd.default.device
    print("\n  nº  tipo          aparelho")
    for i, d in enumerate(sd.query_devices()):
        if sd.query_hostapis(d["hostapi"])["name"] != "MME" or "Mapeador" in d["name"]:
            continue
        tipo = "microfone" if d["max_input_channels"] else "alto-falante"
        padrao = "   <- padrão do Windows" if i in (ent, sai) else ""
        print(f"  {i:>2}  {tipo:<13} {d['name']}{padrao}")
    return ent, sai


def abrir_placa(a):
    if a.simular:
        return PlacaSimulada()
    if getattr(a, "_placa", None) is not None:  # "tudo": a mesma escolha vale para os dois ensaios
        return a._placa
    if a.entrada is None or a.saida is None:
        ent, sai = listar_dispositivos()
        print("\nO alto-falante precisa tocar no ambiente (não use fone de ouvido como saída).")
        if a.entrada is None:
            n = perguntar(f"Número do MICROFONE a calibrar (Enter = {ent}):")
            a.entrada = int(n) if n is not None else ent
        if a.saida is None:
            n = perguntar(f"Número do ALTO-FALANTE (Enter = {sai}):")
            a.saida = int(n) if n is not None else sai
    a._placa = PlacaDeSom(int(a.entrada), int(a.saida), exclusivo=a.exclusivo)
    print(f"modo: {a._placa.modo}" + (" (sem os efeitos de áudio do Windows)" if a.exclusivo else ""))
    return a._placa


def perguntar(texto, simulado=None):
    """input() que aceita vírgula; com --simular devolve o valor simulado; Enter vazio = None."""
    if simulado is not None:
        print(f"{texto} {simulado:.1f} (simulado)")
        return simulado
    try:
        resposta = input(texto + " ").strip().replace(",", ".")
    except EOFError:
        return None
    try:
        return float(resposta) if resposta else None
    except ValueError:
        print("  valor não entendido; deixado em branco")
        return None


def esperar_enter(texto, simulado):
    if simulado:
        return
    try:
        input(texto)
    except EOFError:
        pass


def com_folgas(x, fs):
    return np.concatenate([np.zeros(int(FOLGA_INICIO_S * fs)), x, np.zeros(int(FOLGA_FIM_S * fs))])


# ------------------------------------------------------------------ 1. linearidade e calibração
def linearidade(a):
    placa = abrir_placa(a)
    fs = placa.fs
    print(f"microfone: {placa.nome_entrada}\nalto-falante: {placa.nome_saida}")
    print("Ponha o celular com o app de decibelímetro (dB(A)) encostado no microfone do computador.")

    rosa = np.clip(ruido_rosa(int(a.segundos * fs), np.random.default_rng(1)), -4, 4)  # RMS 1, pico ≤ 4
    esperar_enter("\n1) Volume: Enter toca o degrau mais alto por 3 s. Ajuste o volume do computador para um "
                  "som forte mas confortável e NÃO mexa mais nele. [Enter]", a.simular)
    placa.tocar_e_gravar(com_folgas(rosa[: 3 * fs] * 10 ** (NIVEIS_DB[-1] / 20), fs))

    esperar_enter("\n2) Silêncio: Enter grava 5 s do ruído de fundo (fique em silêncio). [Enter]", a.simular)
    fundo = placa.gravar(5.0)[int(ACOMODAR_S * fs):]
    fundo_db = cb.nivel_digital_a(fundo, fs)
    app_fundo = perguntar("   Valor médio do app no silêncio, em dB(A) (Enter se não tiver):",
                          round(fundo_db + 100.0, 1) if a.simular else None)

    linhas = []
    for k, nivel in enumerate(NIVEIS_DB, 1):
        esperar_enter(f"\n3.{k}) Degrau {k}/{len(NIVEIS_DB)}: zere a média (AVG) do app e aperte Enter "
                      f"para tocar {a.segundos:g} s. [Enter]", a.simular)
        y = placa.tocar_e_gravar(com_folgas(rosa * 10 ** (nivel / 20), fs))
        trecho = y[int((FOLGA_INICIO_S + ACOMODAR_S) * fs): int((FOLGA_INICIO_S + a.segundos) * fs)]
        medido = cb.nivel_digital_a(trecho, fs)
        corte = float(np.max(np.abs(y)))
        simulado = round(medido + 100.0, 1) if a.simular else None  # app de mentira: 100 dB acima da escala digital
        app = perguntar("   Valor MÉDIO do app neste degrau, em dB(A) (Enter se não tiver):", simulado)
        linhas.append({"nivel_tocado_db": nivel, "nivel_medido_db": round(medido, 2),
                       "medido_sem_fundo_db": round(float(cb.tirar_fundo(medido, fundo_db)), 2),
                       "app_db_a": app, "pico_gravado": round(corte, 3),
                       "fator_pa_por_unidade": cb.fator_pelo_app(trecho, fs, app) if app is not None else None})
        aviso = "  (ATENÇÃO: gravação saturou; baixe o volume e repita)" if corte > 0.98 else ""
        print(f"   tocado {nivel:+.0f} dB → medido {medido:+.1f} dB re 1 (fundo {fundo_db:+.1f}){aviso}")

    # o teste da homogeneidade: cada degrau dobra a amplitude, então o nível deve subir 6,02 dB
    medidos = np.array([l["nivel_medido_db"] for l in linhas])
    incrementos = np.diff(medidos)
    apps = [l["app_db_a"] for l in linhas]
    inc_app = [round(b - a_, 2) for a_, b in zip(apps[:-1], apps[1:]) if a_ is not None and b is not None]
    print("\naumento a cada degrau, microfone: " + "  ".join(f"{d:+.1f}" for d in incrementos) + " dB (ideal +6,0)")
    if inc_app:
        print("aumento a cada degrau, app:       " + "  ".join(f"{d:+.1f}" for d in inc_app) + " dB")
    abaixo = [l["nivel_tocado_db"] for l in linhas if l["nivel_medido_db"] < fundo_db]
    if abaixo:
        print(f"ATENÇÃO: com o ruído tocando, o nível ficou ABAIXO do silêncio nos degraus {abaixo}. Num sistema "
              "linear isso é impossível (as potências se somam): há processamento apagando o ruído "
              "(supressão de ruído ou cancelamento de eco).")

    resumo = {"microfone": placa.nome_entrada, "alto_falante": placa.nome_saida, "modo": getattr(placa, "modo", "simulado"),
              "fundo_db": round(fundo_db, 2), "app_fundo_db_a": app_fundo,
              "incrementos_microfone_db": [round(float(d), 2) for d in incrementos], "incrementos_app_db": inc_app,
              "degraus_abaixo_do_fundo": abaixo}

    # informativo: medido × tocado, só com degraus 10 dB acima do silêncio (o fundo da sala atrapalha)
    validos = [l for l in linhas if l["nivel_medido_db"] - fundo_db >= 10 and l["pico_gravado"] <= 0.98]
    resumo["degraus_10db_acima_do_fundo"] = len(validos)
    if len(validos) >= 3:
        reta = cb.ajustar_reta([l["nivel_tocado_db"] for l in validos], [l["medido_sem_fundo_db"] for l in validos])
        resumo["reta_medido_x_tocado"] = reta
        print(f"medido × tocado: inclinação {reta['inclinacao']:.3f} dB/dB (ideal 1), maior desvio "
              f"{reta['desvio_max_db']:.2f} dB")

    # critério principal: microfone × app. Os dois ouvem o mesmo som (sinal + fundo), então num
    # microfone linear app = medido + constante em todos os degraus, qualquer que seja o fundo.
    linear = False
    com_app = [l for l in linhas if l["app_db_a"] is not None and l["pico_gravado"] <= 0.98]
    if len(com_app) >= 3:
        reta_app = cb.ajustar_reta([l["nivel_medido_db"] for l in com_app], [l["app_db_a"] for l in com_app])
        fator = float(10 ** np.mean(np.log10([l["fator_pa_por_unidade"] for l in com_app])))
        offset = [l["app_db_a"] - l["nivel_medido_db"] for l in com_app]
        linear = abs(reta_app["inclinacao"] - 1) <= 0.10 and reta_app["desvio_max_db"] <= 1.5  # app: ±1–2 dB
        resumo.update({"reta_app_x_medido": reta_app, "fator_pa_por_unidade": fator,
                       "offset_db_media": float(np.mean(offset)), "offset_db_desvio": float(np.std(offset))})
        print(f"microfone × app: inclinação {reta_app['inclinacao']:.3f} (ideal 1), maior desvio "
              f"{reta_app['desvio_max_db']:.2f} dB → {'LINEAR' if linear else 'NÃO linear'}; "
              f"calibração {np.mean(offset):+.1f} dB (±{np.std(offset):.1f}) → fator {fator:.4g} Pa por unidade")
    else:
        print("menos de 3 valores do app: sem teste de linearidade nem calibração")
    resumo["linear"] = linear
    if len(com_app) >= 3:
        if not a.simular and linear:
            ARQUIVO_CALIBRACAO.parent.mkdir(parents=True, exist_ok=True)
            ARQUIVO_CALIBRACAO.write_text(json.dumps({
                "microfone": placa.nome_entrada, "modo": placa.modo, "fs": fs, "fator_pa_por_unidade": fator,
                "referencia_db_a": float(np.mean([l["app_db_a"] for l in com_app])),
                "origem": "08_ensaio_microfone linearidade", "data": datetime.now().isoformat(timespec="seconds"),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"calibração salva em {ARQUIVO_CALIBRACAO.relative_to(RAIZ)}")
        elif not a.simular:
            print("calibração NÃO salva: um fator único só vale se o microfone for linear")

    sufixo = "_simulado" if a.simular else f"_{placa.modo}"
    g.PASTA_TABELAS.mkdir(exist_ok=True)
    with open(g.PASTA_TABELAS / f"microfone_linearidade{sufixo}.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    (g.PASTA_TABELAS / f"microfone_linearidade{sufixo}.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    figura_linearidade(linhas, resumo, fundo_db, sufixo)


def figura_linearidade(linhas, resumo, fundo_db, sufixo):
    g.aplicar_estilo()
    fig, ax = plt.subplots(figsize=(g.UMA_COLUNA, 2.6), constrained_layout=True)
    tocado = np.array([l["nivel_tocado_db"] for l in linhas])
    medido = np.array([l["nivel_medido_db"] for l in linhas])
    ax.plot(tocado, medido - medido[-1], "o", color=g.AZUL, label="microfone (relativo ao degrau mais alto)")
    ax.axhline(fundo_db - medido[-1], color=g.TINTA_SUAVE, lw=0.8, ls="--", label="nível do silêncio (fundo)")
    if "reta_medido_x_tocado" in resumo:
        r = resumo["reta_medido_x_tocado"]
        ax.plot(tocado, r["inclinacao"] * tocado + r["intercepto"] - medido[-1], color=g.AZUL, lw=1,
                label=f"reta: inclinação {g.virgula(r['inclinacao'], 3)}")
    app = [(l["nivel_tocado_db"], l["app_db_a"]) for l in linhas if l["app_db_a"] is not None]
    if len(app) >= 2:
        t_app, v_app = np.array(app).T
        ax.plot(t_app, v_app - v_app[-1], "s", mfc="none", color=g.LARANJA, label="app do celular (relativo)")
    ax.plot(tocado, tocado - tocado[-1], ":", color=g.TINTA_SUAVE, lw=0.9, label="sistema linear ideal (1 dB/dB)")
    ax.set(xlabel="nível tocado (dB re fundo de escala)", ylabel="variação do nível (dB)")
    ax.set_title("Homogeneidade: cada degrau dobra a amplitude (+6 dB)")
    ax.legend(fontsize=6.5, loc="upper left")
    print(f"figura: {g.salvar(fig, 'fig06a_linearidade' + sufixo)}")


# ------------------------------------------------------------------ 2. resposta em frequência
def varredura(a):
    placa = abrir_placa(a)
    fs = placa.fs
    print(f"microfone: {placa.nome_entrada}\nalto-falante: {placa.nome_saida}")
    x = cb.varredura_exponencial(F1, F2, a.segundos, fs, amplitude=10 ** (a.nivel / 20))
    esperar_enter(f"\nVão tocar {a.repeticoes} varreduras de {a.segundos:g} s (um apito do grave ao agudo). "
                  "Mesmo volume do ensaio anterior; fique em silêncio. [Enter]", a.simular)
    respostas, impulsos = [], []
    for k in range(a.repeticoes):
        y = placa.tocar_e_gravar(com_folgas(x, fs))
        f, H, h = cb.resposta_em_frequencia(com_folgas(x, fs), y, fs)
        fc, db = cb.suavizar_fracao_oitava(f, H, fracao=6, fmin=F1, fmax=F2)
        respostas.append(cb.normalizar_em(fc, db))
        impulsos.append(h)
        print(f"  varredura {k + 1}: pico de h(t) em {1000 * cb.instante_do_pico(h, fs):.1f} ms; "
              f"maior valor gravado {np.max(np.abs(y)):.2f}")
        time.sleep(0.5)
    respostas = np.array(respostas)
    faixa = (fc >= 100) & (fc <= 10000)
    variacao = float(np.nanmax(np.abs(respostas[:, faixa] - respostas[:, faixa].mean(axis=0))))
    print(f"invariância no tempo: as {a.repeticoes} medidas diferem no máximo {variacao:.2f} dB entre 100 Hz e 10 kHz")
    print("  → INVARIANTE no tempo" if variacao <= 1.0 else "  → o sistema MUDOU entre medidas iguais: não é invariante no tempo (processamento adaptativo)")

    # efeito da resposta do microfone no LAeq dos cenários sintéticos
    media = np.nanmean(respostas, axis=0)
    efeitos = []
    for nome in ("S1", "S2", "S5", "S3", "S4"):
        fs_c, p, _ = carregar_sintetico(nome)
        filtrado = cb.aplicar_resposta(p, fs_c, fc, media)
        from monitor.ruido.ponderacao import ponderar
        efeitos.append({"cenario": nome, "laeq_original": round(leq(ponderar(p, fs_c, "A")), 2),
                        "laeq_pelo_microfone": round(leq(ponderar(filtrado, fs_c, "A")), 2)})
        efeitos[-1]["diferenca_db"] = round(efeitos[-1]["laeq_pelo_microfone"] - efeitos[-1]["laeq_original"], 2)
        print(f"  {nome}: LAeq {efeitos[-1]['laeq_original']:.1f} → {efeitos[-1]['laeq_pelo_microfone']:.1f} dB(A) "
              f"({efeitos[-1]['diferenca_db']:+.1f} dB) se medido com esta resposta, sem correção")

    sufixo = "_simulado" if a.simular else f"_{placa.modo}"
    with open(g.PASTA_TABELAS / f"microfone_resposta{sufixo}.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["frequencia_hz"] + [f"H_db_rep{k + 1}" for k in range(len(respostas))])
        for i, fi in enumerate(fc):
            w.writerow([round(fi, 2)] + [None if np.isnan(r[i]) else round(r[i], 3) for r in respostas])
    (g.PASTA_TABELAS / f"microfone_resposta{sufixo}.json").write_text(json.dumps({
        "microfone": placa.nome_entrada, "alto_falante": placa.nome_saida, "repeticoes": a.repeticoes,
        "variacao_max_db_100hz_10khz": round(variacao, 3),
        "atraso_ms": [round(1000 * cb.instante_do_pico(h, fs), 2) for h in impulsos], "efeito_laeq": efeitos,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    figura_resposta(fc, respostas, impulsos[0], fs, variacao, sufixo)


def figura_resposta(fc, respostas, h, fs, variacao, sufixo):
    g.aplicar_estilo()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(g.DUAS_COLUNAS, 2.6), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    for k, r in enumerate(respostas):
        ax1.semilogx(fc, r, color=g.AZUL, lw=1.0 if k == 0 else 0.7, alpha=1.0 if k == 0 else 0.6,
                     label="medida (alto-falante + sala + microfone)" if k == 0 else None)
    ax1.semilogx(fc, resposta_analogica_db(fc, "A"), "--", color=g.LARANJA, lw=1.0, label="ponderação A (referência)")
    ax1.set(xlabel="frequência (Hz)", ylabel="|H(jω)| relativo a 1 kHz (dB)", ylim=(-50, 15), xlim=(F1, F2))
    ax1.plot([], [], " ", label=f"{len(respostas)} medidas: diferença máx. {g.virgula(variacao, 1)} dB (100 Hz–10 kHz)")
    ax1.set_title("Resposta em frequência H(jω) = Y(jω)/X(jω)")
    ax1.legend(fontsize=6.5, loc="lower center")
    pico = int(np.argmax(np.abs(h)))
    janela = slice(max(0, pico - int(0.002 * fs)), pico + int(0.010 * fs))
    t_ms = (np.arange(h.size)[janela] - pico) / fs * 1000
    ax2.plot(t_ms, h[janela] / np.max(np.abs(h)), color=g.AZUL, lw=0.8)
    ax2.set(xlabel="tempo após a chegada do som (ms)", ylabel="h(t) normalizada")
    ax2.set_title("Resposta ao impulso (IFFT de H)")
    print(f"figura: {g.salvar(fig, 'fig06b_resposta_microfone' + sufixo)}")


# ------------------------------------------------------------------ 3. gravação livre
def gravar(a):
    placa = abrir_placa(a)
    fs = placa.fs
    print(f"microfone: {placa.nome_entrada}")
    esperar_enter(f"Enter grava {a.segundos:g} s (zere a média do app ao apertar). [Enter]", a.simular)
    y = placa.gravar(a.segundos)
    app = perguntar("Valor MÉDIO do app no período, em dB(A) (Enter se não tiver):", 60.0 if a.simular else None)
    PASTA_BRUTOS.mkdir(parents=True, exist_ok=True)
    base = PASTA_BRUTOS / f"{a.nome}_{datetime.now():%Y%m%d_%H%M%S}"
    wavfile.write(str(base.with_suffix(".wav")), fs, y.astype(np.float32))
    nivel = cb.nivel_digital_a(y[int(ACOMODAR_S * fs):], fs)
    info = {"microfone": placa.nome_entrada, "fs": fs, "segundos": a.segundos, "nivel_digital_a_db": round(nivel, 2),
            "app_db_a": app}
    if ARQUIVO_CALIBRACAO.exists():
        cal = json.loads(ARQUIVO_CALIBRACAO.read_text(encoding="utf-8"))
        if cal.get("microfone") == placa.nome_entrada:
            info["laeq_calibrado_db_a"] = round(nivel + 20 * np.log10(cal["fator_pa_por_unidade"] / 2e-5), 2)
    base.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gravado: {base.with_suffix('.wav').relative_to(RAIZ)}  {info}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ensaio", choices=("dispositivos", "tudo", "linearidade", "varredura", "gravar"),
                    help="'tudo' = linearidade e depois varredura, com os mesmos aparelhos")
    ap.add_argument("--entrada", help="índice do microfone (veja 'dispositivos')")
    ap.add_argument("--saida", help="índice do alto-falante (veja 'dispositivos')")
    ap.add_argument("--segundos", type=float, help="duração de cada degrau / varredura / gravação")
    ap.add_argument("--nivel", type=float, default=-12.0, help="amplitude da varredura em dB re fundo de escala")
    ap.add_argument("--repeticoes", type=int, default=3)
    ap.add_argument("--nome", default="gravacao")
    ap.add_argument("--simular", action="store_true", help="sem placa de som (confere as contas e os gráficos)")
    ap.add_argument("--exclusivo", action="store_true",
                    help="WASAPI exclusivo: grava direto do driver, sem os efeitos de áudio do Windows")
    a = ap.parse_args()
    if a.ensaio == "dispositivos":
        listar_dispositivos()
        return
    if a.ensaio == "tudo":
        segundos = a.segundos
        a.segundos = segundos or 8.0
        linearidade(a)
        a.segundos = segundos or 6.0
        print("\n" + "-" * 60)
        varredura(a)
        print("\nPronto. Os gráficos estão em figuras/ (fig06a e fig06b) e os números em tabelas/microfone_*.")
        return
    a.segundos = a.segundos or {"linearidade": 8.0, "varredura": 6.0, "gravar": 30.0}[a.ensaio]
    {"linearidade": linearidade, "varredura": varredura, "gravar": gravar}[a.ensaio](a)


if __name__ == "__main__":
    main()
