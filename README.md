# Monitor de ruído e protetor auricular

Estudo de caso do **Grupo 3** de Análise de Sistemas Lineares (SLCO4A), UTFPR.

Um microfone mede o ruído de uma linha de costura de bonés. Quando o nível passa do
limite da NR-15 (85 dB(A) para 8 h, medido com ponderação A e resposta SLOW), a câmera
verifica, com OpenCV, se os trabalhadores estão com protetor auricular. Se não estiverem,
o sistema emite um alerta. O áudio é o centro do estudo: ponderação A derivada da função
de transferência em Laplace, FFT/Welch, bandas de 1/3 de oitava, STFT, wavelet, média e
variância deslizantes e dose da NR-15.

## Autores

- Felipe Caruzzo Rosini ([@Caruzz0o](https://github.com/Caruzz0o))
- João Victor Lourenço
- João Vitor Prissão Oliveira ([@JoaoPrissao](https://github.com/JoaoPrissao) · [LinkedIn](https://www.linkedin.com/in/joao-vitor-prissao-oliveira-784622374))
- José Matheus Cristo
- Pedro Cavalcante Antunes

Universidade Tecnológica Federal do Paraná (UTFPR), câmpus Apucarana.

**Como citar:** F. C. Rosini, J. V. Lourenço, J. V. P. Oliveira, J. M. Cristo e P. C. Antunes,
"Análise do ruído de uma confecção de bonés por meio de sinais e sistemas lineares e
verificação automática de protetor auricular: um estudo de caso", estudo de caso da disciplina
Análise de Sistemas Lineares (SLCO4A), UTFPR, câmpus Apucarana, 2026.

© 2026 os autores. Todos os direitos reservados.

## Atalhos (duplo clique na pasta do projeto)

| Arquivo | O que faz |
|---|---|
| `testar_fone.bat` | A câmera verifica o protetor o tempo todo, sem precisar de barulho. Coloque e tire um fone de concha diante da webcam: retângulo verde = com protetor, vermelho = sem |
| `demo_completa.bat` | Microfone + webcam: a câmera só verifica quando o ruído passa de 85 dB(A) |
| `demo_audio_sintetico.bat` | Áudio sintético com resposta conhecida: o ruído passa de 85 dB(A) em cerca de 20 s |
| `ensaio_microfone.bat` | Ensaio do microfone como sistema: linearidade, calibração com app de decibelímetro e resposta em frequência (fig06a, fig06b) |

Na janela, `q` ou `Esc` encerra e `s` salva a tela atual (câmera e painel) em
`saidas/capturas/`, pasta que não vai para o git, para usar as fotos no artigo ou nos slides. Os atalhos usam o modelo treinado no enquadramento da câmera
(script 07) quando ele existe.

Num clone novo, três coisas não vêm junto e são geradas na própria máquina: o detector de
rosto YuNet (script 00), o modelo da câmera (scripts 06 e 07, com o SH17 baixado do Kaggle) e a
calibração do microfone (script 08, que depende do microfone de cada computador). Sem o
modelo, a câmera usa uma regra simples; sem a calibração, o nível em dB(A) é só aproximado.

### Como a câmera decide

1. O YuNet acha o rosto e marca olhos e nariz. As regiões das orelhas ficam nas laterais do rosto.
2. Se o nariz aponta para um lado (cabeça virada), a orelha desse lado está atrás da cabeça e
   a região dela é descartada. Há uma folga (histerese) para a orelha não sumir e voltar a
   cada quadro. Se a pessoa chega à borda e menos de 80% da região da orelha fica dentro da
   imagem, essa orelha também é descartada: o pedaço cortado não se parece com os exemplos do
   treino (nos recortes do SH17, com 70% da região o acerto em "com protetor" cai de 100% para 86%).
3. O classificador dá a chance de "sem protetor" de cada orelha (fração das árvores do Random
   Forest). Essa chance passa por um filtro passa-baixas de 1ª ordem, com τ = 0,5 s, a mesma
   equação da resposta SLOW do áudio, então um quadro errado sozinho não muda a decisão.
4. Cada pessoa é decidida pela média das orelhas visíveis, e o alerta sai quando há "sem
   protetor" em 6 dos últimos 10 quadros verificados.
5. A faixa no topo da janela resume a decisão: verde com "trabalhador com EPI" quando todas as
   pessoas vistas estão com protetor, amarela ("verificando EPI") enquanto ainda não há decisão e
   vermelha no alerta. Com o ruído abaixo do limite, fica verde com "Ruido abaixo do limite".

## Instalação

Python 3.10 ou mais novo.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (no Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

O OpenCV fica fixado na série 4.x porque a 5.0 tirou do pacote principal o
`HOGDescriptor`, as cascatas de Haar e o módulo `cv2.ml`, usados aqui.

## Reproduzir os resultados

Na pasta do projeto, em ordem:

```bash
python scripts/01_gerar_sinteticos.py    # áudios sintéticos calibrados + gabarito
python scripts/02_ponderacao_A.py        # fig02: H(s) da ponderação A e erro da bilinear
python scripts/03_caracterizacao.py      # fig03a–d: tempo, espectro, bandas, STFT × wavelet
python scripts/04_exposicao_nr15.py      # fig04a–b: gatilho × gabarito e dose numa jornada de 8 h
python scripts/10_fluxograma.py          # fig01: diagrama de blocos do sistema
python scripts/11_exemplo_analise.py     # exemplo curto da análise (é o código mostrado no artigo)
python scripts/12_figura_amostragem.py   # fig00: sinal contínuo e amostrado (fundamentação)
python -m pytest                         # testes automatizados
```

Figuras em `figuras/` (PNG, 300 dpi, largura do template IEEE) e tabelas em `tabelas/` (CSV).

### Parte da câmera

```bash
python scripts/00_baixar_yunet.py        # opcional: detector de rosto YuNet (~230 KB); sem ele usa Haar
python scripts/05_demo_camera.py --microfone   # microfone e webcam ao vivo (q ou Esc sai, c calibra)
python scripts/05_demo_camera.py         # webcam + áudio sintético, com resposta conhecida
python scripts/05_demo_camera.py --inicio 100 --tempo-liga 1   # áudio sintético, versão para apresentar
python scripts/06_classificador_sh17.py --sh17 dados/sh17   # treina e compara os classificadores
```

O classificador usa o dataset **SH17**: 8.099 imagens industriais, licença CC BY-NC-SA 4.0,
cerca de 14 GB. Pela tabela de classes do artigo do dataset, ele tem 7.730 marcações de
orelha (`Ear`) e 318 de abafador (`Earmuffs`; fones de concha também foram marcados assim).
O script usa todos os abafadores e sorteia o mesmo número de orelhas, para as classes
ficarem equilibradas. Na validação cruzada, recortes da mesma foto ficam sempre na mesma dobra.

1. Entre no [Kaggle](https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection)
   com uma conta (gratuita), clique em **Download** e extraia o .zip em `dados/sh17/`
   (devem aparecer `dados/sh17/images/` e `dados/sh17/labels/`).
2. Rode `python scripts/06_classificador_sh17.py --sh17 dados/sh17`. Ele grava a figura de
   exemplos dos recortes (`fig05a`), a comparação dos classificadores (`fig05b`), as tabelas
   e o melhor modelo em `modelos/`, e mostra o comando para usar esse modelo na demo.
3. Rode `python scripts/07_modelo_para_camera.py --sh17 dados/sh17`. As marcações do SH17 são
   justas (a orelha em close; o abafador com boa parte da cabeça), mas a webcam recorta as
   laterais do rosto. Este script gera recortes do SH17 do mesmo jeito que a demo (rosto
   detectado → regiões das orelhas), mede quanto o modelo do passo 2 acerta nesse
   enquadramento, treina de novo com esses recortes e salva o melhor como
   `modelos/epi_camera_...` (figuras `fig05c` e `fig05d`).
4. Para liberar o espaço depois: `python scripts/99_apagar_sh17.py` (pede confirmação;
   `--zip caminho.zip` apaga também o arquivo baixado).

O dataset **não vai para o git**: o GitHub recusa arquivos acima de 100 MB, e as fotos são de
terceiros, com pessoas. Vai no lugar dele `tabelas/recortes_sh17.csv`, a lista exata de fotos
e marcações usadas, para qualquer pessoa repetir o experimento depois de baixar o SH17.

### Microfone ao vivo e calibração

Com `--microfone`, o programa escuta o microfone o tempo todo e faz o mesmo caminho do
arquivo: ponderação A, LAeq do último segundo, gatilho e câmera. O microfone do
computador não é um decibelímetro, então sem calibrar o valor é só uma estimativa (o
painel avisa). Para calibrar:

1. Ponha um app de decibelímetro (ou um decibelímetro) ao lado do microfone, em dB(A).
2. Faça um ruído constante (ventilador, aspirador, som de máquina no volume fixo).
3. Rode `python scripts/05_demo_camera.py --microfone --calibrar 62`, trocando 62 pelo
   valor do aparelho, ou aperte `c` com a demo aberta e digite o valor no terminal.

A calibração fica salva em `modelos/calibracao_microfone.json` e vale para o mesmo
microfone nas próximas vezes. Se o Windows tiver "aprimoramentos de áudio" ou ganho
automático ligados para o microfone, desligue-os, porque eles mudam o volume sozinhos.
`--listar-microfones` mostra os microfones disponíveis (`--microfone 2` escolhe um deles).

### Ensaio do microfone (script 08)

O computador toca sinais conhecidos e grava ao mesmo tempo; um app de decibelímetro no
celular, encostado no microfone, dá a referência.

1. **Linearidade e calibração:** ruído rosa em 5 degraus de 6 dB (cada degrau dobra a
   amplitude). Num sistema linear, o nível medido sobe 6 dB por degrau (inclinação 1). Com
   os valores do app, o script calcula o fator de calibração e o grava para a demo.
2. **Resposta em frequência:** varredura senoidal exponencial de 20 Hz a 20 kHz, 3 vezes.
   Pela propriedade da convolução, H(jω) = Y(jω)/X(jω), e h(t) é a transformada inversa.
   As 3 medidas iguais mostram a invariância no tempo. A medida inclui alto-falante, sala e
   microfone; o alto-falante do notebook quase não toca graves, então abaixo de ~200 Hz a
   curva fala mais do alto-falante do que do microfone.

`python scripts/08_ensaio_microfone.py tudo --exclusivo` (ou o `ensaio_microfone.bat`) faz
os dois; `--simular` confere as contas sem placa de som.

**Resultado no notebook do grupo (Realtek, 22/11):** no caminho normal do Windows o microfone
passa por efeitos de voz (supressão de ruído e cancelamento de eco). Com eles, o microfone
**não** é linear (inclinação 0,93 contra o app, desvios de 2,2 dB, níveis abaixo do silêncio
com ruído tocando), **nem** invariante no tempo (até 23 dB de diferença entre varreduras
iguais), e corta tudo acima de ~7 kHz. No modo exclusivo (WASAPI, direto do driver) ele fica
linear (inclinação 1,03, desvio máximo 0,8 dB) e invariante de 500 Hz a 5 kHz (≤ 1,6 dB), e a
calibração foi salva. Por isso os atalhos da demo usam `--exclusivo`.
`python scripts/09_figuras_microfone.py` junta os dois ensaios em fig06a e fig06b.

### Usar uma gravação real

1. Grave com o celular sem processamento de áudio (sem redução de ruído) e, ao lado, anote
   o LAeq de um decibelímetro no mesmo trecho.
2. Calcule o fator de calibração com `monitor.ruido.niveis.fator_calibracao(trecho, nivel_db)`.
3. Leia o arquivo com `monitor.ruido.arquivos.ler_wav_calibrado(caminho, fator)` e use as
   mesmas funções dos scripts.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `monitor/ruido/` | `ponderacao` (A, C, Z: Laplace → bilinear), `niveis` (calibração, SLOW/FAST, Leq, estatísticas), `exposicao` (NR-15, dose), `espectral` (Welch, f0, harmônicas, bandas), `tempo_freq` (STFT, CWT), `sintese` (ruído da fábrica com gabarito), `arquivos` (WAV calibrado) |
| `monitor/visao/` | OpenCV: `roi` (YuNet/Haar e regiões das orelhas), `caracteristicas` (pixels, FFT-2D, wavelet 2D como banco de filtros, HOG, cor HSV), `classificador` (SVM e Random Forest do `cv2.ml`), `sh17` (leitura do dataset) |
| `monitor/sistema/` | `gatilho` (histerese e votação N de M), `pipeline` (verificador de EPI e painel) |
| `scripts/` | 00 a 12 e 99, descritos acima |
| `tests/` | pytest |

## Dados sintéticos

| Cenário | Descrição | LAeq |
|---|---|---|
| S1 | 1 máquina de costura (posição do operador) | 78 dB(A) |
| S2 | 3 máquinas | 83 dB(A) |
| S5 | 5 máquinas, perto do limite | 86 dB(A) |
| S3 | 8 máquinas | 88 dB(A) |
| S4 | 8 máquinas e rebitadeira de ilhós | 93 dB(A) |

Cada máquina é um trem de impulsos (agulhadas em f0 = pontos por minuto ÷ 60) convoluído com a
resposta ao impulso da estrutura (ressonâncias de 2ª ordem), mais as harmônicas do eixo e os
ciclos do pedal. A faixa de 4.000 a 5.500 pontos/min é típica e deve ser conferida no manual
da máquina. Os parâmetros do gatilho foram escolhidos nesses mesmos dados e precisam ser
validados em gravações reais.

## Referências principais

- NR-15, Anexo 1, e NR-6 (Ministério do Trabalho e Emprego).
- IEC 61672-1:2013, Electroacoustics — Sound level meters — Part 1: Specifications.
- H. M. Ahmad e A. Rahimi, SH17: A dataset for human safety and personal protective equipment
  detection in manufacturing industry, *Journal of Safety Science and Resilience*, 2024.
