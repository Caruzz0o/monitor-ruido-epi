"""Baixa o detector de rostos YuNet (OpenCV Zoo, ~230 KB) para modelos/.

Sem ele, o projeto usa as cascatas de Haar que já vêm com o OpenCV.
"""

import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
       "face_detection_yunet_2023mar.onnx")
DESTINO = RAIZ / "modelos" / "face_detection_yunet_2023mar.onnx"


def main() -> None:
    DESTINO.parent.mkdir(exist_ok=True)
    pedido = urllib.request.Request(URL, headers={"User-Agent": "monitor-ruido-epi"})
    with urllib.request.urlopen(pedido, timeout=60) as resposta:
        dados = resposta.read()
    if dados.startswith(b"version https://git-lfs") or len(dados) < 100_000:
        sys.exit(f"download inesperado ({len(dados)} bytes): baixe manualmente de {URL}")
    DESTINO.write_bytes(dados)
    print(f"modelo salvo em {DESTINO} ({len(dados) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
