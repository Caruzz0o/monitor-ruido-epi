"""Características das regiões das orelhas, calculadas com OpenCV.

pixels     imagem reduzida a 16×16 (linha de base, sem transformada)
fft2d      energia do módulo da Transformada de Fourier 2D em anéis (frequência
           radial) e setores (orientação); o módulo não muda se a imagem desloca
wavelet2d  energia das sub-bandas da wavelet de Haar em 3 níveis, implementada como
           banco de filtros: convolução separável (cv2.sepFilter2D) + subamostragem
hog        histogramas de orientação do gradiente (cv2.HOGDescriptor)
cor        histograma de matiz e saturação (HSV); abafadores costumam ter cores fortes
"""

from __future__ import annotations

import cv2
import numpy as np

TAMANHO = 64
_H0 = np.array([1.0, 1.0], np.float32) / np.sqrt(2.0)  # passa-baixas de Haar
_H1 = np.array([1.0, -1.0], np.float32) / np.sqrt(2.0)  # passa-altas de Haar
_HOG = cv2.HOGDescriptor((TAMANHO, TAMANHO), (16, 16), (8, 8), (8, 8), 9)


def preparar(img_bgr: np.ndarray, tamanho: int = TAMANHO):
    """Recorte → (cinza float32 em [0, 1] equalizado, cor BGR uint8), ambos tamanho × tamanho."""
    cor = cv2.resize(img_bgr, (tamanho, tamanho), interpolation=cv2.INTER_AREA)
    cinza = cv2.equalizeHist(cv2.cvtColor(cor, cv2.COLOR_BGR2GRAY))
    return cinza.astype(np.float32) / 255.0, cor


def carac_pixels(cinza: np.ndarray, lado: int = 16) -> np.ndarray:
    return cv2.resize(cinza, (lado, lado), interpolation=cv2.INTER_AREA).ravel().astype(np.float32)


def carac_fft2d(cinza: np.ndarray, n_aneis: int = 8, n_setores: int = 8, janela: bool = True) -> np.ndarray:
    """log10 da fração de energia espectral em anéis e setores do plano de frequências."""
    img = np.asarray(cinza, np.float32) - float(np.mean(cinza))  # sem o nível DC
    if janela:  # janela de Hann 2D: reduz o vazamento causado pelas bordas
        img = img * cv2.createHanningWindow((img.shape[1], img.shape[0]), cv2.CV_32F)
    espectro = cv2.dft(img, flags=cv2.DFT_COMPLEX_OUTPUT)
    pot = np.fft.fftshift(cv2.magnitude(espectro[..., 0], espectro[..., 1]) ** 2)
    h, w = pot.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dy, dx = yy - h // 2, xx - w // 2
    raio = np.hypot(dy, dx)
    angulo = np.mod(np.arctan2(dy, dx), np.pi)  # o espectro de imagem real é simétrico
    rmax = min(h, w) // 2
    dentro = (raio > 0) & (raio <= rmax)
    total = float(np.sum(pot[dentro])) + 1e-12
    aneis = [np.sum(pot[dentro & (raio > rmax * i / n_aneis) & (raio <= rmax * (i + 1) / n_aneis)]) for i in range(n_aneis)]
    setores = [np.sum(pot[dentro & (angulo >= np.pi * i / n_setores) & (angulo < np.pi * (i + 1) / n_setores)])
               for i in range(n_setores)]
    return np.log10(np.array(aneis + setores) / total + 1e-9).astype(np.float32)


def dwt2_haar(img: np.ndarray):
    """Um nível da wavelet 2D de Haar como banco de filtros.

    Filtra com h0 (passa-baixas) e h1 (passa-altas) nas linhas e nas colunas com
    cv2.sepFilter2D e subamostra por 2. Retorna (cA, (cH, cV, cD)), na mesma
    convenção de pywt.dwt2(img, "haar").
    """
    img = np.asarray(img, np.float32)
    img = img[: img.shape[0] - img.shape[0] % 2, : img.shape[1] - img.shape[1] % 2]

    def banda(kx, ky):
        y = cv2.sepFilter2D(img, cv2.CV_32F, kx, ky, anchor=(0, 0), borderType=cv2.BORDER_REFLECT)
        return y[::2, ::2]

    return banda(_H0, _H0), (banda(_H0, _H1), banda(_H1, _H0), banda(_H1, _H1))


def carac_wavelet2d(cinza: np.ndarray, niveis: int = 3) -> np.ndarray:
    """log10 da energia média de cada sub-banda de detalhe por nível, mais a aproximação final."""
    a = np.asarray(cinza, np.float32)
    energias = []
    for _ in range(niveis):
        a, detalhes = dwt2_haar(a)
        energias += [float(np.mean(d**2)) for d in detalhes]
    energias.append(float(np.mean(a**2)))
    return np.log10(np.array(energias) + 1e-9).astype(np.float32)


def carac_hog(cinza: np.ndarray) -> np.ndarray:
    u8 = np.clip(np.asarray(cinza) * 255.0, 0, 255).astype(np.uint8)
    return _HOG.compute(u8).ravel().astype(np.float32)


def carac_cor(cor_bgr: np.ndarray, bins_matiz: int = 12, bins_saturacao: int = 4) -> np.ndarray:
    hsv = cv2.cvtColor(cor_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins_matiz, bins_saturacao], [0, 180, 0, 256]).ravel()
    return (hist / (hist.sum() + 1e-9)).astype(np.float32)


EXTRATORES = {
    "pixels": carac_pixels,
    "fft2d": carac_fft2d,
    "wavelet2d": carac_wavelet2d,
    "hog": carac_hog,
}
TIPOS = (*EXTRATORES, "cor")


def extrair(img_bgr: np.ndarray, tipos=("wavelet2d",)) -> np.ndarray:
    """Vetor de características de um recorte BGR, concatenando os tipos pedidos."""
    cinza, cor = preparar(img_bgr)
    partes = [carac_cor(cor) if t == "cor" else EXTRATORES[t](cinza) for t in tipos]
    return np.concatenate(partes).astype(np.float32)
