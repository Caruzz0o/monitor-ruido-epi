"""Demonstração do sistema completo: áudio + câmera, com o painel desenhado pelo OpenCV.

O som pode vir do microfone ao vivo (--microfone) ou de um arquivo (por padrão, a
linha do tempo sintética, que tem a resposta certa conhecida). O vídeo vem da webcam,
de um arquivo ou de uma imagem fixa. Quando o nível passa de 85 dB(A), o verificador
procura rostos e orelhas e, se houver modelo treinado (script 06), classifica cada
orelha; "sem protetor" em N de M verificações gera o alerta.

Exemplos:
  python scripts/05_demo_camera.py --microfone                      microfone e webcam ao vivo
  python scripts/05_demo_camera.py --microfone --calibrar 62        calibra nos primeiros 5 s com um decibelímetro marcando 62
  python scripts/05_demo_camera.py --listar-microfones
  python scripts/05_demo_camera.py --inicio 100 --tempo-liga 1      arquivo sintético, para apresentar
  python scripts/05_demo_camera.py --video demo.mp4 --audio-do-video --fator 0.8
  python scripts/05_demo_camera.py --imagem foto.jpg --inicio 150 --duracao 20 --sem-janela --saida saidas/demo.png
Na janela: q ou Esc encerra; c calibra o microfone (digite o valor do decibelímetro no terminal);
s salva a tela atual (com o painel) em saidas/capturas/, pasta que não vai para o git.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from monitor.dados import carregar_sintetico  # noqa: E402
from monitor.ruido import niveis as nv  # noqa: E402
from monitor.ruido.arquivos import ler_wav, ler_wav_calibrado  # noqa: E402
from monitor.ruido.microfone import Microfone, listar_microfones  # noqa: E402
from monitor.ruido.ponderacao import ponderar  # noqa: E402
from monitor.sistema import pipeline as pl  # noqa: E402
from monitor.sistema.gatilho import ConfigGatilho, GatilhoRuido, VotacaoQuadros  # noqa: E402
from monitor.visao.classificador import carregar  # noqa: E402

INTERVALO_DETECCAO_S = 0.15  # verificação de EPI enquanto o gatilho está ligado
INTERVALO_ESPECTRO_S = 0.25  # atualização da faixa de espectrograma
DURACAO_CALIBRACAO_S = 5.0
PASTA_CAPTURAS = RAIZ / "saidas" / "capturas"  # fotos da demo para o artigo; saidas/ não vai para o git
AVISO_CAPTURA_S = 1.0  # tempo do aviso "tela salva" na janela (o aviso não entra na imagem salva)


def salvar_captura(painel: np.ndarray, pasta: Path = PASTA_CAPTURAS) -> Path:
    """Salva a tela atual da demo (câmera + painel) como PNG numerado, sem sobrescrever as anteriores."""
    pasta.mkdir(parents=True, exist_ok=True)
    n = 1 + max((int(p.stem.split("_")[1]) for p in pasta.glob("captura_*.png")
                 if p.stem.split("_")[1].isdigit()), default=0)
    caminho = pasta / f"captura_{n:03d}_{time.strftime('%Y%m%d_%H%M%S')}.png"
    if not cv2.imwrite(str(caminho), painel):
        raise OSError(f"não consegui gravar {caminho}")
    return caminho


def argumentos():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--microfone", nargs="?", const="padrao", metavar="MIC",
                    help="medir ao vivo; sem valor usa o microfone padrão, ou dê o índice/parte do nome")
    ap.add_argument("--listar-microfones", action="store_true", help="mostra os microfones e sai")
    ap.add_argument("--exclusivo", action="store_true",
                    help="microfone em modo exclusivo (WASAPI), sem os efeitos de voz do Windows; é o modo "
                         "em que o ensaio do script 08 mostrou o microfone linear e salvou a calibração")
    ap.add_argument("--calibrar", type=float, metavar="DB",
                    help="valor (dB(A)) de um decibelímetro ao lado do microfone; calibra nos primeiros 5 s")
    ap.add_argument("--video", default="0", help="índice da webcam ou arquivo de vídeo (padrão: 0)")
    ap.add_argument("--imagem", help="usar uma imagem fixa no lugar do vídeo")
    ap.add_argument("--audio", help="WAV do microfone (padrão: linha do tempo sintética)")
    ap.add_argument("--fator", type=float, help="calibração em Pa por unidade do WAV ou do microfone")
    ap.add_argument("--audio-do-video", action="store_true", help="extrair o áudio do próprio vídeo (ffmpeg)")
    ap.add_argument("--inicio", type=float, default=0.0, help="instante inicial no arquivo de áudio (s)")
    ap.add_argument("--duracao", type=float, help="duração da demonstração (s)")
    ap.add_argument("--fps", type=float, default=10.0, help="quadros por segundo no modo --imagem")
    ap.add_argument("--tempo-liga", type=float, default=ConfigGatilho.tempo_liga_s,
                    help=f"segundos acima de 85 dB(A) para ligar o gatilho (padrão {ConfigGatilho.tempo_liga_s:g})")
    ap.add_argument("--tempo-desliga", type=float, default=ConfigGatilho.tempo_desliga_s,
                    help=f"segundos abaixo do limiar para desligar (padrão {ConfigGatilho.tempo_desliga_s:g})")
    ap.add_argument("--modelo", help="nome-base do modelo treinado (sem extensão), ou 'auto' para o mais adequado")
    ap.add_argument("--testar-protetor", action="store_true",
                    help="a câmera verifica o protetor o tempo todo, sem esperar o ruído passar de 85 dB(A)")
    ap.add_argument("--tipo", default="svm", choices=("svm", "rf"))
    ap.add_argument("--carac", default="wavelet2d,cor", help="características usadas no treino")
    ap.add_argument("--saida", help="grava .mp4 (vídeo anotado) ou .png (último quadro)")
    ap.add_argument("--sem-janela", action="store_true", help="não abrir janela (útil para testes)")
    return ap.parse_args()


class FonteArquivo:
    """Áudio de um arquivo: o nível em cada instante t vem do LAeq de 1 s já calculado."""

    ao_vivo = False

    def __init__(self, fs, p, inicio, duracao):
        self.fs, self.p = fs, p
        self._pa = ponderar(p, fs, "A")
        self._t, self._niveis = pl.niveis_causais(p, fs, janela_s=1.0, passo_s=1.0)
        self.inicio = inicio
        self.fim = min(p.size / fs, inicio + duracao) if duracao else p.size / fs

    def atualizar(self):
        pass

    def nivel(self, t):
        j = int(np.searchsorted(self._t, t, side="right")) - 1
        if j >= 0:
            return float(self._niveis[j])
        return nv.leq(self._pa[max(0, int((t - 1) * self.fs)): max(1, int(t * self.fs))])

    def trecho(self, t, segundos):
        return self.p[max(0, int((t - segundos) * self.fs)): max(int(t * self.fs), 1)]

    def observacao(self):
        return "audio: arquivo"


class FonteMicrofone:
    """Áudio do microfone ao vivo: o nível é sempre o LAeq do último segundo."""

    ao_vivo = True
    inicio = 0.0

    def __init__(self, mic: Microfone, duracao):
        self.mic = mic
        self.fs = mic.fs
        self.fim = duracao if duracao else np.inf

    def atualizar(self):
        self.mic.atualizar()

    def nivel(self, t):
        return self.mic.nivel(1.0)

    def trecho(self, t, segundos):
        return self.mic.trecho(segundos)

    def observacao(self):
        return "microfone calibrado" if self.mic.calibrado else "microfone SEM calibracao (aprox.)"


def abrir_fonte_audio(a):
    if a.microfone:
        dispositivo = None if a.microfone == "padrao" else (int(a.microfone) if a.microfone.isdigit() else a.microfone)
        try:
            mic = Microfone(dispositivo, fator=a.fator, exclusivo=a.exclusivo).iniciar()
        except Exception as erro:  # ex.: outro programa usando o microfone
            if not a.exclusivo:
                raise
            print(f"aviso: modo exclusivo indisponível ({erro}); usando o modo normal, com os efeitos do Windows")
            mic = Microfone(dispositivo, fator=a.fator).iniciar()
        if a.fator is None and mic.carregar_calibracao():
            print(f"usando a calibração salva para '{mic.nome}'")
        print(f"microfone: {mic.nome} ({mic.fs} Hz, modo {'exclusivo' if mic.exclusivo else 'normal'})")
        if a.calibrar is not None:
            calibrar(mic, a.calibrar)
        elif not mic.calibrado:
            print("aviso: microfone sem calibração; os dB(A) são uma estimativa. Use --calibrar ou a tecla c.")
        return FonteMicrofone(mic, a.duracao)
    if a.audio_do_video:
        wav = Path(tempfile.gettempdir()) / "monitor_audio_video.wav"
        pl.extrair_audio(a.video, wav)
        a.audio = str(wav)
    if a.audio is None:
        fs, p, _ = carregar_sintetico("linha_do_tempo")
    elif a.fator is None:
        print("aviso: sem --fator de calibração, os níveis são relativos ao fundo de escala, não dB reais")
        fs, p = ler_wav(a.audio)
    else:
        fs, p = ler_wav_calibrado(a.audio, a.fator)
    return FonteArquivo(fs, p, a.inicio, a.duracao)


def calibrar(mic: Microfone, referencia_db: float) -> None:
    print(f"calibrando: mantenha um ruído constante por {DURACAO_CALIBRACAO_S:g} s "
          f"(o decibelímetro deve marcar {referencia_db:g} dB(A))...")
    mic.calibrar(referencia_db, DURACAO_CALIBRACAO_S)
    mic.salvar_calibracao(referencia_db)
    print(f"calibrado: fator {mic.fator:.4g} Pa por unidade, salvo para as próximas vezes")


def escolher_modelo(a) -> None:
    """--modelo auto: usa o modelo treinado no enquadramento da câmera (script 07) ou, sem ele, o do script 06.

    O nome do arquivo diz as características e o classificador: epi_[camera_]<caract>_<svm|rf>.
    """
    if a.modelo != "auto":
        return
    pasta = RAIZ / "modelos"
    candidatos = sorted(pasta.glob("epi_camera_*.yml")) or sorted(pasta.glob("epi_*.yml"))
    if not candidatos:
        print("aviso: nenhum modelo treinado em modelos/; a câmera só vai localizar as orelhas")
        a.modelo = None
        return
    base = candidatos[0].with_suffix("")
    resto = base.name.removeprefix("epi_").removeprefix("camera_")
    conjunto, a.tipo = resto.rsplit("_", 1)
    a.carac = ",".join(conjunto.split("+"))
    a.modelo = str(base)
    print(f"modelo: {base.name} (características {a.carac}, classificador {a.tipo})")


def abrir_video(fonte: str):
    """Retorna (captura, é_webcam). No Windows a webcam abre pelo DirectShow, que costuma ter menos atraso."""
    if not fonte.isdigit():
        return cv2.VideoCapture(fonte), False
    indice = int(fonte)
    captura = cv2.VideoCapture(indice, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(indice)
    if not captura.isOpened():
        captura = cv2.VideoCapture(indice)
    captura.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # entrega o quadro mais recente, não um acumulado
    return captura, True


def main() -> None:
    a = argumentos()
    if a.listar_microfones:
        for m in listar_microfones():
            print(f"{m['indice']:>3}  {m['nome']}  ({m['fs']} Hz, {m['api']})")
        return
    fonte = abrir_fonte_audio(a)
    escolher_modelo(a)

    if a.modelo:
        modelo, pad = carregar(a.modelo, a.tipo)
        verificador = pl.VerificadorClassificador(modelo, pad, tuple(a.carac.split(",")))
    else:
        verificador = pl.VerificadorSemModelo()

    if a.imagem:
        imagem = cv2.imread(a.imagem)
        if imagem is None:
            sys.exit(f"não consegui abrir {a.imagem}")
        captura, webcam, fps = None, False, a.fps
    else:
        captura, webcam = abrir_video(a.video)
        if not captura.isOpened():
            sys.exit(f"não consegui abrir o vídeo/câmera {a.video}")
        fps = captura.get(cv2.CAP_PROP_FPS) or 30.0
    # relógio real com microfone, webcam ou imagem com janela; vídeo gravado e modo sem janela seguem o quadro
    relogio_real = fonte.ao_vivo or webcam or (captura is None and not a.sem_janela)
    print(f"detector de rosto: {verificador.detector.tipo} (largura de detecção {verificador.detector.largura_max} px); "
          f"classificador: {'sim' if a.modelo else 'ainda não'}; relógio: {'real' if relogio_real else 'por quadro'}; "
          f"gatilho: liga em {a.tempo_liga:g} s, desliga em {a.tempo_desliga:g} s")

    gatilho = GatilhoRuido(ConfigGatilho(tempo_liga_s=a.tempo_liga, tempo_desliga_s=a.tempo_desliga))
    votacao = VotacaoQuadros()
    escritor = painel = resultado = faixa = None
    alerta = ativo = False
    aviso_ate, aviso = -np.inf, ""
    nivel = float("nan")
    seg_processado = int(np.floor(fonte.inicio)) - 1
    prox_deteccao = prox_espectro = -np.inf
    inicio_relogio = time.perf_counter()
    i, t = 0, fonte.inicio
    try:
        while True:
            t = fonte.inicio + (time.perf_counter() - inicio_relogio if relogio_real else i / fps)
            if t >= fonte.fim:
                break
            if captura is None:
                quadro = imagem
            else:
                ok, quadro = captura.read()
                if not ok:
                    break
            fonte.atualizar()
            nivel = fonte.nivel(t)

            # o gatilho dá um passo por segundo, com o LAeq de 1 s (mesmo se a tela atrasar)
            while seg_processado < int(np.floor(t)):
                seg_processado += 1
                nivel_seg = fonte.nivel(seg_processado)
                if np.isfinite(nivel_seg):
                    ativo = gatilho.atualizar(nivel_seg, 1.0)
                if a.testar_protetor:
                    ativo = True  # modo teste: a câmera verifica sempre
                if not ativo:
                    votacao.limpar()
                    alerta, resultado = False, None

            # no máximo uma tarefa pesada por quadro, para a imagem não dar trancos
            if ativo and t >= prox_deteccao:
                resultado = verificador.verificar(quadro)
                alerta = votacao.adicionar(resultado.sem_protetor)
                prox_deteccao = t + INTERVALO_DETECCAO_S
            elif t >= prox_espectro:
                trecho = fonte.trecho(t, 3.0)
                if trecho.size > fonte.fs // 10:
                    faixa = pl.faixa_espectrograma(trecho, fonte.fs, quadro.shape[1], 90)
                prox_espectro = t + INTERVALO_ESPECTRO_S
            painel = pl.desenhar_painel(quadro, nivel if np.isfinite(nivel) else 0.0, ativo, alerta, resultado,
                                        faixa, observacao=fonte.observacao(), modo_teste=a.testar_protetor)

            if a.saida and a.saida.endswith(".mp4"):
                if escritor is None:
                    Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
                    escritor = cv2.VideoWriter(a.saida, cv2.VideoWriter_fourcc(*"mp4v"), fps, painel.shape[1::-1])
                escritor.write(painel)
            if not a.sem_janela:
                tela = painel
                if time.perf_counter() < aviso_ate:  # aviso só na janela, não na imagem salva
                    tela = painel.copy()
                    cv2.putText(tela, aviso, (12, tela.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("monitor de ruido e EPI", tela)
                tecla = cv2.waitKey(1 if captura is not None else max(1, int(1000 / fps))) & 0xFF
                if tecla in (27, ord("q")):
                    break
                if tecla == ord("s"):
                    try:
                        caminho = salvar_captura(painel)
                        print(f"tela salva: {caminho}")
                        aviso = f"tela salva: {caminho.name}"
                    except OSError as erro:
                        print(erro)
                        aviso = "nao consegui salvar a tela"
                    aviso_ate = time.perf_counter() + AVISO_CAPTURA_S
                if tecla == ord("c") and fonte.ao_vivo:
                    try:
                        referencia = float(input("valor do decibelímetro agora, em dB(A): ").replace(",", "."))
                        calibrar(fonte.mic, referencia)
                    except ValueError:
                        print("valor inválido; calibração cancelada")
                    except EOFError:  # aberta sem terminal para digitar (ex.: iniciada pelo assistente)
                        print("sem terminal para digitar o valor; use --calibrar DB ao iniciar")
            i += 1
    finally:
        if fonte.ao_vivo:
            fonte.mic.parar()

    decorrido = time.perf_counter() - inicio_relogio
    if captura is not None:
        captura.release()
    if escritor is not None:
        escritor.release()
    if a.saida and a.saida.endswith(".png") and painel is not None:
        Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.saida, painel)
    cv2.destroyAllWindows()
    print(f"fim em t = {t:.1f} s após {decorrido:.1f} s; {i / max(decorrido, 1e-9):.1f} quadros/s na tela; "
          f"último nível {nivel:.1f} dB(A); gatilho {'ligado' if ativo else 'desligado'}; "
          f"alerta {'sim' if alerta else 'não'}")


if __name__ == "__main__":
    main()
