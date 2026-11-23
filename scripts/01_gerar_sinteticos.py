"""Gera os áudios sintéticos calibrados e o gabarito.

Saídas em dados/sinteticos/:
  S1.wav … S4.wav       um minuto de cada cenário (1, 3 e 8 máquinas; 8 máquinas + rebitadeira)
  linha_do_tempo.wav    seis minutos: S1 → S2 → S3 → S2 → S4 → S1, para testar o gatilho
  gabarito.json         o que foi sorteado e o fator de calibração de cada arquivo

Os WAV são de 16 bits, como uma gravação real; o fator de calibração (Pa por
unidade) faz o papel do calibrador acústico.
"""

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from monitor.dados import PASTA_SINTETICOS  # noqa: E402
from monitor.ruido import arquivos, niveis, ponderacao, sintese  # noqa: E402


def main() -> None:
    PASTA_SINTETICOS.mkdir(parents=True, exist_ok=True)
    gabarito = {"cenarios": {}, "linha_do_tempo": None}
    print(f"{'cen.':<5}{'descrição':<38}{'alvo':>6}{'LAeq (WAV)':>12}{'LCpeak':>9}{'f0 operador':>13}")
    for c in sintese.CENARIOS_PADRAO:
        p, gab = sintese.gerar_cenario(c)
        arquivo = PASTA_SINTETICOS / f"{c.nome}.wav"
        fator = arquivos.salvar_wav_calibrado(arquivo, p, gab["fs"])
        fs, lido = arquivos.ler_wav_calibrado(arquivo, fator)
        laeq = niveis.leq(ponderacao.ponderar(lido, fs, "A"))
        lcpeak = niveis.nivel_pico(ponderacao.ponderar(lido, fs, "C"))
        gab.update(arquivo=arquivo.name, fator_pa_por_unidade=fator, laeq_wav=round(laeq, 2),
                   lcpeak_wav=round(lcpeak, 2))
        gabarito["cenarios"][c.nome] = gab
        print(f"{c.nome:<5}{c.descricao:<38}{c.laeq_alvo:>6.1f}{laeq:>12.2f}{lcpeak:>9.1f}"
              f"{gab['maquinas'][0]['f0_hz']:>10.2f} Hz")

    p, gab = sintese.gerar_linha_do_tempo()
    arquivo = PASTA_SINTETICOS / "linha_do_tempo.wav"
    gab.update(arquivo=arquivo.name, fator_pa_por_unidade=arquivos.salvar_wav_calibrado(arquivo, p, gab["fs"]))
    gabarito["linha_do_tempo"] = gab
    print(f"linha do tempo: {' → '.join(gab['sequencia'])} ({len(p) / gab['fs']:.0f} s)")

    (PASTA_SINTETICOS / "gabarito.json").write_text(json.dumps(gabarito, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    print(f"arquivos em {PASTA_SINTETICOS}")


if __name__ == "__main__":
    main()
