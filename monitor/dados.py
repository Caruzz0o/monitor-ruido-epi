"""Acesso aos áudios sintéticos gerados por scripts/01_gerar_sinteticos.py."""

from __future__ import annotations

import json
from pathlib import Path

from .ruido.arquivos import ler_wav_calibrado

RAIZ = Path(__file__).resolve().parents[1]
PASTA_SINTETICOS = RAIZ / "dados" / "sinteticos"


def carregar_gabarito() -> dict:
    caminho = PASTA_SINTETICOS / "gabarito.json"
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe: rode antes  python scripts/01_gerar_sinteticos.py")
    return json.loads(caminho.read_text(encoding="utf-8"))


def carregar_sintetico(nome: str):
    """Retorna (fs, p em Pa, gabarito) do cenário 'S1'…'S4' ou da 'linha_do_tempo'."""
    gab = carregar_gabarito()
    g = gab["linha_do_tempo"] if nome == "linha_do_tempo" else gab["cenarios"][nome]
    fs, p = ler_wav_calibrado(PASTA_SINTETICOS / g["arquivo"], g["fator_pa_por_unidade"])
    return fs, p, g
