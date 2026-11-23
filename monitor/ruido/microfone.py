"""Microfone ao vivo: captura contínua, ponderação A e nível em dB(A) a cada instante.

O som chega da placa de áudio em blocos de 50 ms (biblioteca sounddevice). Cada bloco
passa pelo mesmo filtro de ponderação A usado nos arquivos, guardando o estado do
filtro entre um bloco e outro, como se o sinal fosse contínuo. O nível exibido é o
LAeq do último segundo.

Calibração: o microfone do computador não sabe onde fica o zero da escala em pascals.
Sem calibrar, usamos um fator típico de microfone MEMS (0 dBFS ≈ 120 dB), só como
estimativa. Para valores próximos dos reais, faça um ruído constante, leia o valor
num decibelímetro (ou app de celular) e chame calibrar(valor).
"""

from __future__ import annotations

import json
import queue
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import signal

from .niveis import P0, potencia_para_db
from .ponderacao import filtro_digital

RAIZ = Path(__file__).resolve().parents[2]
ARQUIVO_CALIBRACAO = RAIZ / "modelos" / "calibracao_microfone.json"
FATOR_NOMINAL = P0 * 10 ** (120 / 20)  # 20 Pa por unidade: estimativa, 0 dBFS ≈ 120 dB


def listar_microfones() -> list[dict]:
    import sounddevice as sd

    return [{"indice": i, "nome": d["name"], "canais": d["max_input_channels"],
             "fs": int(d["default_samplerate"]), "api": sd.query_hostapis(d["hostapi"])["name"]}
            for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


def equivalente_wasapi(dispositivo=None) -> int:
    """Índice do mesmo microfone na API WASAPI (a lista MME corta os nomes em 31 letras)."""
    import sounddevice as sd

    nome = sd.query_devices(dispositivo, "input")["name"]
    for i, d in enumerate(sd.query_devices()):
        if (sd.query_hostapis(d["hostapi"])["name"] == "Windows WASAPI" and d["max_input_channels"] > 0
                and (d["name"].startswith(nome) or nome.startswith(d["name"]))):
            return i
    raise RuntimeError(f"o microfone '{nome}' não aparece na API WASAPI")


class Microfone:
    """Captura contínua. Com exclusivo=True (WASAPI), o som vem direto do driver, sem os efeitos de
    voz do Windows (supressão de ruído, cancelamento de eco), que tornam o microfone não linear
    e variante no tempo (ensaio do script 08)."""

    def __init__(self, dispositivo=None, fs: int | None = None, fator: float | None = None,
                 memoria_s: float = 5.0, bloco_s: float = 0.05, exclusivo: bool = False):
        self.dispositivo = dispositivo
        self.exclusivo = exclusivo
        self.fs = fs
        self.fator = fator
        self.nome = "sem placa de som"
        self.memoria_s = memoria_s
        self.bloco_s = bloco_s
        self._fila: queue.Queue = queue.Queue()
        self._stream = None
        if fs is not None:
            self._preparar(fs)

    # ---------------------------------------------------------------- estado
    def _preparar(self, fs: int) -> None:
        self.fs = int(fs)
        self._n = int(self.memoria_s * self.fs)
        self._bruto = np.zeros(self._n, np.float32)  # sinal em unidades do conversor
        self._pa2 = np.zeros(self._n, np.float64)  # sinal ponderado em A, ao quadrado
        self._escritos = 0
        self._sos = filtro_digital(self.fs, "A")
        self._zi = np.zeros((self._sos.shape[0], 2))

    @property
    def calibrado(self) -> bool:
        return self.fator is not None

    @property
    def fator_efetivo(self) -> float:
        return self.fator if self.fator is not None else FATOR_NOMINAL

    # ---------------------------------------------------------------- captura
    def iniciar(self) -> "Microfone":
        import sounddevice as sd

        extra, canais = {}, 1
        if self.exclusivo:
            self.dispositivo = equivalente_wasapi(self.dispositivo)
            info = sd.query_devices(self.dispositivo, "input")
            canais = info["max_input_channels"]  # o modo exclusivo exige o formato nativo do aparelho
            extra = {"extra_settings": sd.WasapiSettings(exclusive=True)}
            fs = int(info["default_samplerate"])
        else:
            info = sd.query_devices(self.dispositivo, "input")
            fs = self.fs or int(info["default_samplerate"])
        self._preparar(fs)
        self._stream = sd.InputStream(device=self.dispositivo, channels=canais, samplerate=fs, dtype="float32",
                                      blocksize=int(self.bloco_s * fs), callback=self._callback, **extra)
        self._stream.start()
        self.nome = info["name"]
        return self

    def _callback(self, indata, frames, tempo, status) -> None:
        self._fila.put(indata[:, 0].copy())

    def parar(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def atualizar(self) -> int:
        """Processa os blocos que chegaram desde a última chamada. Retorna quantas amostras."""
        total = 0
        while True:
            try:
                bloco = self._fila.get_nowait()
            except queue.Empty:
                return total
            self.processar(bloco)
            total += bloco.size

    def processar(self, bloco) -> None:
        """Ponderação A com estado contínuo e escrita nos buffers circulares (testável sem placa de som)."""
        bloco = np.asarray(bloco, dtype=np.float64)
        pa, self._zi = signal.sosfilt(self._sos, bloco, zi=self._zi)
        idx = (self._escritos + np.arange(bloco.size)) % self._n
        self._bruto[idx] = bloco
        self._pa2[idx] = pa**2
        self._escritos += bloco.size

    def _ultimos(self, buffer: np.ndarray, segundos: float) -> np.ndarray:
        n = min(int(segundos * self.fs), self._escritos, self._n)
        if n <= 0:
            return np.zeros(0, buffer.dtype)
        return buffer[(self._escritos - n + np.arange(n)) % self._n]

    # ---------------------------------------------------------------- medidas
    def nivel(self, janela_s: float = 1.0) -> float:
        """LAeq (dB(A)) dos últimos janela_s segundos."""
        pa2 = self._ultimos(self._pa2, janela_s)
        if pa2.size == 0:
            return float("nan")
        return float(potencia_para_db(np.mean(pa2) * self.fator_efetivo**2))

    def trecho(self, segundos: float) -> np.ndarray:
        """Últimos segundos do sinal, em Pa (para o espectrograma)."""
        return self._ultimos(self._bruto, segundos).astype(np.float64) * self.fator_efetivo

    # ---------------------------------------------------------------- calibração
    def calibrar(self, referencia_db: float, duracao_s: float = 5.0, esperar: bool = True) -> float:
        """Ajusta o fator para que o LAeq dos últimos duracao_s seja igual à referência (em dB(A))."""
        if esperar:
            fim = time.perf_counter() + duracao_s
            while time.perf_counter() < fim:
                self.atualizar()
                time.sleep(0.02)
            self.atualizar()
        pa2 = self._ultimos(self._pa2, duracao_s)
        rms = float(np.sqrt(np.mean(pa2))) if pa2.size else 0.0
        if rms <= 0:
            raise RuntimeError("microfone sem sinal: verifique se ele está ligado e liberado no Windows")
        self.fator = P0 * 10 ** (referencia_db / 20) / rms
        return self.fator

    def salvar_calibracao(self, referencia_db: float, caminho: Path = ARQUIVO_CALIBRACAO) -> None:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_text(json.dumps({
            "microfone": self.nome, "modo": "exclusivo" if self.exclusivo else "compartilhado",
            "fs": self.fs, "fator_pa_por_unidade": self.fator,
            "referencia_db_a": referencia_db, "data": datetime.now().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def carregar_calibracao(self, caminho: Path = ARQUIVO_CALIBRACAO) -> bool:
        """Usa a calibração salva se ela for deste mesmo microfone."""
        if not caminho.exists():
            return False
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        if dados.get("microfone") != self.nome:
            return False
        if dados.get("modo", "compartilhado") != ("exclusivo" if self.exclusivo else "compartilhado"):
            return False  # o fator vale só para o mesmo caminho do som (com ou sem os efeitos do Windows)
        self.fator = float(dados["fator_pa_por_unidade"])
        return True
