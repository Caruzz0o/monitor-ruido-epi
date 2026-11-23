"""Leitura e gravação de áudio WAV com fator de calibração.

Um WAV guarda números entre −1 e +1 (fundo de escala), não pascals. O fator de
calibração converte um no outro: p [Pa] = x · fator. Para uma gravação real, ele
vem de um calibrador acústico ou de um decibelímetro (niveis.fator_calibracao).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile


def ler_wav(caminho):
    """Retorna (fs, x) com x em fundo de escala [−1, 1]. Estéreo vira a média dos canais."""
    fs, dados = wavfile.read(str(caminho))
    if dados.dtype == np.int16:
        x = dados / 32768.0
    elif dados.dtype == np.int32:
        x = dados / 2147483648.0
    elif dados.dtype == np.uint8:
        x = (dados.astype(float) - 128.0) / 128.0
    else:
        x = dados.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return int(fs), x


def ler_wav_calibrado(caminho, fator_pa_por_unidade: float):
    """Retorna (fs, p) com p em pascals."""
    fs, x = ler_wav(caminho)
    return fs, x * fator_pa_por_unidade


def salvar_wav_calibrado(caminho, p, fs: int, folga: float = 0.9) -> float:
    """Grava p (Pa) em WAV de 16 bits e devolve o fator de calibração (Pa por unidade)."""
    p = np.asarray(p, dtype=float)
    pico = float(np.max(np.abs(p)))
    escala = pico / folga if pico > 0 else 1.0
    dados = np.clip(np.round(p / escala * 32767), -32768, 32767).astype(np.int16)
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(caminho), int(fs), dados)
    # a leitura divide por 32768: corrige para que ler_wav_calibrado devolva p
    return escala * 32768 / 32767
