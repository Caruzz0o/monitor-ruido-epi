"""Recortes de orelha (sem protetor) e de abafador (com protetor) a partir do dataset SH17.

SH17: 8.099 imagens industriais com 17 classes (Ahmad e Rahimi, 2024; licença
CC BY-NC-SA 4.0), cerca de 14 GB no Kaggle. Pela tabela de classes do artigo, há
7.730 marcações de orelha ("Ear") e só 318 de abafador ("Earmuffs"; fones de concha
também foram marcados assim). Por isso o leitor equilibra as classes: usa todos os
abafadores e sorteia o mesmo número de orelhas (razão ajustável).

Para não abrir 8.099 fotos de alta resolução, ele primeiro lê só os rótulos (texto),
escolhe as caixas e depois abre apenas as imagens necessárias.

As anotações seguem o formato YOLO: um .txt por imagem, cada linha com
    classe  x_centro  y_centro  largura  altura      (valores normalizados em [0, 1]).
Os nomes das classes vêm do .yaml do dataset (ou classes.txt); sem eles, usa a ordem
publicada na página do SH17.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .classificador import COM_PROTETOR, SEM_PROTETOR

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp"}
# Índices usados nos rótulos YOLO do SH17 baixado do Kaggle (o zip não traz o .yaml).
# Conferido comparando labels/ com voc_labels/ do próprio dataset: em 400 fotos os nomes
# concordaram 100 %. A classe 13 não apareceu na amostra; por eliminação, é medical-suit.
# Atenção: a lista de classes da página do Kaggle está em outra ordem e não serve para os índices.
CLASSES_SH17 = ["person", "ear", "ear-mufs", "face", "face-guard", "face-mask-medical", "foot", "tools",
                "glasses", "gloves", "helmet", "hands", "head", "medical-suit", "shoes", "safety-suit",
                "safety-vest"]
LADO_MINIMO_PX = 16  # caixas menores que isso não têm detalhe suficiente


def _normalizar(nome: str) -> str:
    return re.sub(r"[^a-z]", "", nome.lower())


def ler_nomes_classes(raiz) -> list[str]:
    """Lê os nomes das classes de um YAML no estilo YOLO ou de um classes.txt."""
    raiz = Path(raiz)
    for yaml in sorted(raiz.rglob("*.yaml")) + sorted(raiz.rglob("*.yml")):
        texto = yaml.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"^names\s*:\s*\[(.*?)\]", texto, re.M | re.S)
        if m:  # names: ['person', 'ear', ...]
            return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
        m = re.search(r"^names\s*:\s*\n((?:[ \t]+.*\n?)+)", texto, re.M)
        if m:  # bloco "  0: person" ou "  - person"
            nomes = {}
            for i, linha in enumerate(m.group(1).splitlines()):
                item = re.match(r"\s*(?:(\d+)\s*:|-)\s*(.+?)\s*$", linha)
                if item:
                    nomes[int(item.group(1)) if item.group(1) else i] = item.group(2).strip("'\"")
            if nomes:
                return [nomes[k] for k in sorted(nomes)]
    for txt in sorted(raiz.rglob("classes.txt")):
        return [linha.strip() for linha in txt.read_text(encoding="utf-8").splitlines() if linha.strip()]
    print("aviso: nomes das classes não encontrados no dataset; usando a ordem publicada do SH17")
    return list(CLASSES_SH17)


def indices_classes(nomes: list[str]) -> tuple[list[int], list[int]]:
    """Índices das classes de orelha e de abafador (aceita grafias como 'ear-mufs')."""
    orelha = [i for i, n in enumerate(nomes) if _normalizar(n) == "ear"]
    abafador = [i for i, n in enumerate(nomes) if _normalizar(n).startswith("earmuf")]
    return orelha, abafador


def pares_imagem_rotulo(raiz):
    """(imagem, rótulo) para cada imagem que tenha o .txt correspondente em .../labels/."""
    for img in sorted(Path(raiz).rglob("*")):
        if img.suffix.lower() not in EXTENSOES:
            continue
        partes = list(img.parts)
        if "images" not in partes:
            continue
        i = len(partes) - 1 - partes[::-1].index("images")
        rotulo = Path(*partes[:i], "labels", *partes[i + 1:]).with_suffix(".txt")
        if rotulo.exists():
            yield img, rotulo


def listar_caixas(raiz, idx_orelha, idx_abafador) -> dict[int, list[tuple[Path, int, tuple]]]:
    """Lê só os rótulos e devolve, por classe, as caixas (imagem, nº da linha, xc, yc, w, h)."""
    mapa = {**{i: SEM_PROTETOR for i in idx_orelha}, **{i: COM_PROTETOR for i in idx_abafador}}
    caixas = {SEM_PROTETOR: [], COM_PROTETOR: []}
    for img_path, rot_path in pares_imagem_rotulo(raiz):
        for j, linha in enumerate(rot_path.read_text().splitlines()):
            v = linha.split()
            if len(v) >= 5 and int(float(v[0])) in mapa:
                caixas[mapa[int(float(v[0]))]].append((img_path, j, tuple(float(x) for x in v[1:5])))
    return caixas


def extrair_recortes(raiz, margem: float = 0.2, limite_por_classe: int | None = None,
                     razao_orelhas: float | None = 1.0, idx_orelha=None, idx_abafador=None,
                     destino=None, semente: int = 0):
    """Recorta orelhas e abafadores. Retorna (recortes BGR, rótulos, origens "imagem#linha").

    razao_orelhas = nº de orelhas por abafador (1,0 = classes equilibradas; None = todas).
    """
    if idx_orelha is None or idx_abafador is None:
        idx_orelha, idx_abafador = indices_classes(ler_nomes_classes(raiz))
    caixas = listar_caixas(raiz, idx_orelha, idx_abafador)
    rng = np.random.default_rng(semente)
    for classe in caixas:
        rng.shuffle(caixas[classe])
    abafadores = caixas[COM_PROTETOR][:limite_por_classe]
    n_orelhas = len(caixas[SEM_PROTETOR]) if razao_orelhas is None else int(round(razao_orelhas * len(abafadores)))
    if limite_por_classe is not None:
        n_orelhas = min(n_orelhas, limite_por_classe)
    escolhidas = [(c, COM_PROTETOR) for c in abafadores]
    escolhidas += [(c, SEM_PROTETOR) for c in caixas[SEM_PROTETOR][:max(n_orelhas, 0)]]

    por_imagem = defaultdict(list)  # abre cada foto uma vez só
    for (img_path, j, caixa), classe in escolhidas:
        por_imagem[img_path].append((j, caixa, classe))
    recortes, rotulos, origens = [], [], []
    for img_path in sorted(por_imagem):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        altura, largura = img.shape[:2]
        for j, (xc, yc, w, h), classe in sorted(por_imagem[img_path], key=lambda x: x[0]):
            w, h = w * (1 + margem), h * (1 + margem)
            x0, y0 = int(max(0, (xc - w / 2) * largura)), int(max(0, (yc - h / 2) * altura))
            x1, y1 = int(min(largura, (xc + w / 2) * largura)), int(min(altura, (yc + h / 2) * altura))
            if x1 - x0 < LADO_MINIMO_PX or y1 - y0 < LADO_MINIMO_PX:
                continue
            recorte = img[y0:y1, x0:x1].copy()
            recortes.append(recorte)
            rotulos.append(classe)
            origens.append(f"{img_path.name}#{j}")
            if destino is not None:
                pasta = Path(destino) / ("sem_protetor" if classe == SEM_PROTETOR else "com_protetor")
                pasta.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(pasta / f"{img_path.stem}_{j}.png"), recorte)
    return recortes, np.array(rotulos, dtype=np.int32), origens


def _para_pixels(caixa, largura, altura):
    xc, yc, w, h = caixa
    return ((xc - w / 2) * largura, (yc - h / 2) * altura, (xc + w / 2) * largura, (yc + h / 2) * altura)


def _intersecao(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def rotular_roi(roi, abafadores, orelhas, frac_abafador: float = 0.3, frac_orelha: float = 0.5):
    """Rótulo de uma região de orelha da câmera pelas marcações do SH17 (ou None, se ambígua).

    Com protetor: um abafador cobre ao menos frac_abafador da região. Sem protetor: uma
    orelha marcada está ao menos frac_orelha dentro da região. As duas coisas: ambígua.
    """
    tem_abafador = any(_intersecao(roi, b) >= frac_abafador * _area(roi) for b in abafadores)
    tem_orelha = any(_intersecao(roi, b) >= frac_orelha * _area(b) for b in orelhas if _area(b) > 0)
    if tem_abafador and not tem_orelha:
        return COM_PROTETOR
    if tem_orelha and not tem_abafador:
        return SEM_PROTETOR
    return None


def recortes_estilo_camera(raiz, detector=None, largura_deteccao: int = 1280, max_imagens_orelha: int = 800,
                           idx_orelha=None, idx_abafador=None, semente: int = 0, progresso: bool = True):
    """Recortes iguais aos da demo: rosto (detector do OpenCV) → regiões laterais das orelhas.

    Cada região recebe o rótulo pelas marcações do SH17 (rotular_roi). Assim o modelo
    aprende com o mesmo enquadramento que a webcam vai mostrar. Usa todas as imagens com
    abafador e uma amostra das imagens só com orelhas. Retorna (recortes, rótulos, origens).
    """
    from .roi import DetectorRosto, rois_por_lado

    if idx_orelha is None or idx_abafador is None:
        idx_orelha, idx_abafador = indices_classes(ler_nomes_classes(raiz))
    caixas = listar_caixas(raiz, idx_orelha, idx_abafador)
    por_imagem = defaultdict(lambda: {SEM_PROTETOR: [], COM_PROTETOR: []})
    for classe, lista in caixas.items():
        for img_path, _, caixa in lista:
            por_imagem[img_path][classe].append(caixa)
    com_abafador = sorted(p for p, d in por_imagem.items() if d[COM_PROTETOR])
    so_orelha = sorted(p for p, d in por_imagem.items() if d[SEM_PROTETOR] and not d[COM_PROTETOR])
    np.random.default_rng(semente).shuffle(so_orelha)
    imagens = com_abafador + so_orelha[:max_imagens_orelha]

    detector = detector or DetectorRosto(largura_max=largura_deteccao)
    recortes, rotulos, origens = [], [], []
    for n, img_path in enumerate(imagens, 1):
        if progresso and n % 100 == 0:
            print(f"  {n}/{len(imagens)} imagens, {len(recortes)} recortes", flush=True)
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        altura, largura = img.shape[:2]
        abafadores = [_para_pixels(c, largura, altura) for c in por_imagem[img_path][COM_PROTETOR]]
        orelhas = [_para_pixels(c, largura, altura) for c in por_imagem[img_path][SEM_PROTETOR]]
        for k, rosto in enumerate(detector.detectar(img)):
            # mesmas regiões da demo (a orelha escondida pela cabeça virada fica de fora); lado 0 = esquerda da imagem
            for lado, roi in enumerate(rois_por_lado(rosto, largura, altura, so_visiveis=True)):
                if roi is None:
                    continue
                classe = rotular_roi((roi.x, roi.y, roi.x + roi.w, roi.y + roi.h), abafadores, orelhas)
                if classe is None or min(roi.w, roi.h) < LADO_MINIMO_PX:
                    continue
                recortes.append(roi.recortar(img).copy())
                rotulos.append(classe)
                origens.append(f"{img_path.name}#rosto{k}lado{lado}")
    return recortes, np.array(rotulos, dtype=np.int32), origens


def contar_marcacoes(raiz, idx_orelha=None, idx_abafador=None) -> dict:
    """Quantas caixas de orelha e de abafador o dataset tem (só lê os rótulos)."""
    if idx_orelha is None or idx_abafador is None:
        idx_orelha, idx_abafador = indices_classes(ler_nomes_classes(raiz))
    caixas = listar_caixas(raiz, idx_orelha, idx_abafador)
    return {"orelha": len(caixas[SEM_PROTETOR]), "abafador": len(caixas[COM_PROTETOR]),
            "imagens": len({c[0] for lista in caixas.values() for c in lista})}
