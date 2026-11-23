"""Apaga o dataset SH17 e os recortes gerados, para liberar espaço (~14 GB).

Uso:
  python scripts/99_apagar_sh17.py                    mostra o que será apagado e pede confirmação
  python scripts/99_apagar_sh17.py --zip CAMINHO.zip  apaga também o .zip baixado do Kaggle
  python scripts/99_apagar_sh17.py --sim              apaga sem perguntar

Só apaga dados/sh17 e dados/recortes dentro do projeto (e o .zip, se indicado).
Ficam os resultados: figuras, tabelas, o modelo treinado e tabelas/recortes_sh17.csv,
que lista as fotos e marcações usadas para repetir o experimento depois de baixar de novo.
"""

import argparse
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PASTAS = (RAIZ / "dados" / "sh17", RAIZ / "dados" / "recortes")


def tamanho(caminho: Path) -> int:
    if caminho.is_file():
        return caminho.stat().st_size
    return sum(f.stat().st_size for f in caminho.rglob("*") if f.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="arquivo .zip do SH17 baixado do Kaggle")
    ap.add_argument("--sim", action="store_true", help="não pedir confirmação")
    a = ap.parse_args()

    alvos = [p for p in PASTAS if p.exists()]
    if a.zip is not None:
        if a.zip.suffix.lower() != ".zip" or not a.zip.is_file():
            sys.exit(f"{a.zip} não é um arquivo .zip existente")
        alvos.append(a.zip)
    if not alvos:
        print("nada para apagar: dados/sh17 e dados/recortes não existem")
        return

    tamanhos = {p: tamanho(p) for p in alvos}
    for p, t in tamanhos.items():
        print(f"  {p}  ({t / 1e9:.2f} GB)")
    total = sum(tamanhos.values())
    if not a.sim:
        resposta = input(f"Apagar {total / 1e9:.2f} GB? Digite APAGAR para confirmar: ")
        if resposta.strip().lstrip("﻿").upper() != "APAGAR":  # o PowerShell pode mandar um BOM invisível
            print("cancelado: nada foi apagado")
            return
    for p in alvos:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    print(f"apagado: {total / 1e9:.2f} GB liberados")


if __name__ == "__main__":
    main()
