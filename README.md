# Piloto AVCi · MONAI

Ambiente de teste com interface web para **segmentação de AVC isquêmico (AVCi) em TC de crânio sem contraste**, construído sobre o MONAI. O modelo separa **infarto agudo** (AVC atual) de **infarto antigo** (sequela de AVC anterior).

Cada análise gera um **relatório de processamento e explicabilidade (XAI)**: modelo e pesos usados, cada etapa com parâmetros e tempo, mapa de incerteza e comparação de densidade com o hemisfério oposto.

**Roda localmente, sem GPU e sem custo:** ver [`docs/RODAR_LOCAL.md`](docs/RODAR_LOCAL.md). Análise de um exame em ~4 s na CPU.

> ⚠️ **Ferramenta de pesquisa.** Não é dispositivo médico, não foi validada clinicamente e não deve orientar diagnóstico ou tratamento. Nesta fase: **somente dados públicos ou anonimizados.**

---

## 1. O que há aqui

```
app.py                  Interface web (Gradio): upload, visualizador, volume, downloads
src/avci/
  config.py             Configuração tipada e validada (vai dentro do checkpoint)
  ingest.py             Entrada segura: NIfTI ou zip DICOM, validações, anti-zip-bomb, recusa de DICOM identificável
  transforms.py         Pré-processamento MONAI ÚNICO para treino, avaliação e app
  model.py              Redes (UNet/SegResNet) e checkpoint versionado, com hash e carga segura
  inference.py          Inferência por janela deslizante + reversão para a geometria original
  postprocess.py        Remoção de componentes pequenos, volume (mL), Dice
  data.py               Pareamento imagem/máscara, checagem de geometria, divisão por paciente
  aisd.py               Conversão do AISD (DICOM + máscaras PNG) com verificação de alinhamento
  train.py              Treino reprodutível, com retomada e parada antecipada
  evaluate.py           Avaliação com o MESMO caminho de inferência do app (Dice, IC95%, volume, detecção)
  service.py            Camada de serviço do app + relatório de processamento + auditoria (sem dados pessoais)
  explain.py            Explicabilidade: registro de etapas, incerteza por espelhamento, comparação hemisférica
  report_md.py          Apresentação do relatório na interface
  viz.py                Cortes axiais com janelas de HU e sobreposição
  cli.py                Comando `avci` (prepare, inspect-labels, convert-dicom, train, evaluate, predict, info)
configs/baseline.yaml   Configuração completa (para GPU)
configs/local_cpu.yaml  Variante leve para treinar sem GPU
docs/DECISOES.md        Registro de decisões sobre dados e treino (rastreabilidade)
notebooks/treino_kaggle.ipynb  Treino em GPU gratuita
scripts/                Montagem do Space e publicação do modelo
tests/                  testes automatizados (dados sintéticos)
Dockerfile              Imagem única CPU/GPU para servidor próprio ou OCI
```

## 2. Roteiro do piloto (os passos)

| Fase | Objetivo | Onde roda | Critério para avançar |
|---|---|---|---|
| **0. Código** ✅ | Pipeline e interface testados com dados sintéticos | qualquer máquina | `pytest` verde |
| **1. Dados** | Baixar o AISD, parear imagem/máscara, definir quais valores da máscara são infarto agudo e quais são antigo | local | `avci prepare` sem erros de geometria; `data.classes` validado pela equipe clínica |
| **2. Treino** | Treinar UNet 3D no AISD (`local_cpu.yaml` sem GPU; `baseline.yaml` com GPU) | local ou Kaggle (gratuito) | Dice de validação de cada classe estabilizado |
| **3. Avaliação** | Medir no conjunto de teste com o pipeline do app | Kaggle | relatório `resumo_test.json` revisado pela equipe |
| **4. Uso pela equipe** | App local com o modelo treinado; publicação online só quando houver necessidade | local → HF Spaces ou OCI | app carrega modelo com SHA-256 conferido |
| **5. Validação externa** | Testar em outra base (ISLES'24 NCCT) sem re-treinar | Kaggle | queda de desempenho medida e documentada |

O app já funciona **sem modelo**, como visualizador. Assim a equipe pode testar uploads e formatos enquanto o treino roda.

## 3. Rodar localmente

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.12+
pip install -r requirements-dev.txt && pip install -e . --no-deps
pytest                                                   # todos devem passar
python app.py                                            # http://127.0.0.1:7860
```

Com modelo: `AVCI_MODEL_PATH=runs/exp01/best.pt python app.py`.

Linha de comando (sem interface):

```bash
avci predict --checkpoint runs/exp01/best.pt --input exame.nii.gz --output resultado/
avci info --checkpoint runs/exp01/best.pt
```

## 4. Treinar

**Sem GPU (local):** `avci train --config configs/local_cpu.yaml ...` (detalhes em `docs/RODAR_LOCAL.md`).

**Com GPU gratuita (Kaggle):** abra `notebooks/treino_kaggle.ipynb`, ative GPU e Internet, e siga as células. Resumo:

```bash
avci convert-aisd --aisd-root data/aisd --output data/aisd_nifti      # DICOM + máscaras PNG -> NIfTI
avci prepare --images-dir data/aisd_nifti/images --labels-dir data/aisd_nifti/masks --dataset-name AISD --out data/datalist.json
avci inspect-labels --datalist data/datalist.json          # quais valores são agudo / antigo?
avci train --config configs/kaggle.yaml --datalist data/datalist.json --output runs/exp01
avci evaluate --checkpoint runs/exp01/best.pt --datalist data/datalist.json --output runs/exp01/avaliacao
```

- Se a sessão cair: `avci train ... --resume runs/exp01/last.pt`.
- O AISD distribui as imagens em PNG (janela de −10 a 90 HU, sem HU nem tamanho de voxel) e a TC original em DICOM. `avci convert-aisd` usa o DICOM e confere, corte a corte, o alinhamento das máscaras com os PNGs, recusando casos que não batem.
- A espessura de corte varia entre os casos (o README do AISD fala em 5 mm, mas há casos com 9 mm); o espaçamento alvo é `[1, 1, 5]` mm.

## 5. Publicar online (opcional, quando precisar)

**Opção A — Hugging Face Spaces (mais simples)**

```bash
python scripts/publicar_modelo.py --checkpoint runs/exp01/best.pt --repo SEU-USUARIO/avci-modelo   # privado
python scripts/montar_space.py --saida dist/space --zerogpu       # sem --zerogpu para hardware dedicado
hf upload SEU-USUARIO/avci-piloto dist/space . --repo-type space
```

No Space, em *Settings → Variables and secrets*: `AVCI_MODEL_REPO`, `AVCI_MODEL_SHA256` e o segredo `HF_TOKEN` (se o modelo for privado). Deixe o **Space privado** e convide a equipe.

- **ZeroGPU**: GPU alocada só durante a análise. Para *hospedar* um Space ZeroGPU é preciso conta PRO (US$ 9/mês).
- **GPU dedicada**: T4 small a US$ 0,40/h, cobrado enquanto o Space está ligado. Configure o *sleep time* para desligar quando ocioso.

**Opção B — OCI (infraestrutura que vocês controlam)**

```bash
docker build -t avci-pilot .
docker run --gpus all -p 7860:7860 -v $PWD/models:/app/models:ro avci-pilot
```

Use uma VM GPU (ex.: shape A10). O programa *Oracle for Research* oferece um *Research Cloud Starter Award* de US$ 1.000 em créditos. Coloque o app atrás de um proxy com HTTPS e autenticação; não exponha a porta 7860 diretamente.

> Ao passar para **exames reais**, prefira infraestrutura institucional ou uma região/contrato aprovado, com parecer do CEP e avaliação LGPD. Isso não deve ser feito num Space público.

## 6. Boas práticas adotadas (e por quê)

- **Um único pré-processamento** (`transforms.py`) para treino, avaliação e app. Divergência aqui faz o modelo errar sem dar sinal.
- **Configuração gravada dentro do checkpoint.** O app reproduz exatamente o pré-processamento do treino.
- **Checkpoint carregado com `weights_only=True`** e conferência opcional de **SHA-256**. Um `.pt` arbitrário pode executar código.
- **Reversão geométrica testada.** A máscara volta à grade exata do exame, inclusive em orientações incomuns, e o volume em mL usa o espaçamento original.
- **Divisão por paciente com semente fixa** e checagem automática de vazamento entre treino, validação e teste.
- **Checagem de geometria imagem × máscara** antes do treino (erro comum e silencioso em bases públicas).
- **Entrada defensiva:** proteção contra zip-slip e zip-bomb, links simbólicos, modalidade diferente de TC, DICOM com identificadores, volumes inválidos e intensidades fora de HU. Metadados DICOM são descartados.
- **Auditoria** (`logs/auditoria.jsonl`): hash do exame, hash do modelo, volume, tempo e status. Nenhum dado pessoal.
- **Avaliação = app:** `avci evaluate` chama o mesmo `Predictor` usado pela interface.
- **Alerta visível** quando o checkpoint não tem métricas de validação (modelo não treinado).
- **Classes declaradas na configuração**, com checagem de valores duplicados; métricas, volumes e cores separados por classe; matriz de confusão agudo × antigo na avaliação.
- **Explicabilidade rastreável:** cada análise gera `relatorio_processamento.json` com entrada (hash), modelo (hash dos pesos, procedência do treino), etapas, parâmetros, tempos, resultado, incerteza e comparação hemisférica.
- **Teste de sanidade de aprendizado:** em dados sintéticos, o pipeline atingiu Dice de validação > 0,99 nas duas classes, sem confundir agudo com antigo. Isso valida o código, não o desempenho em TC real.
- **Versões fixadas** (`requirements.txt`). MONAI 1.6 não funciona com PyTorch ≥ 2.16; isso foi detectado ao montar este ambiente.

## 7. Limitações conhecidas desta versão

- Sem *skull-stripping*: o modelo pode marcar regiões fora do parênquima. A equipe vencedora do ISLES'24 destacou o pré-processamento (incluindo remoção do crânio) como fator decisivo.
- Visualização só axial.
- A incerteza por espelhamento mede estabilidade, não probabilidade de acerto; a comparação hemisférica depende de uma linha média estimada e é sensível à rotação da cabeça.
- Um modelo, sem *ensemble* nem calibração de limiar.
- A fase subaguda tem aspecto intermediário e deve concentrar os erros de classe (agudo x antigo); a avaliação reporta essa confusão voxel a voxel.
- Os valores de máscara de cada classe em `data.classes` são provisórios até a conferência no AISD.
- Sem autenticação própria: o controle de acesso vem do Space privado ou do proxy.

## 8. Próximas versões (sugestão)

- **v0.2:** separação entre infarto agudo e antigo; execução local sem GPU (`local_cpu.yaml`).
- **v0.3 (esta versão):** relatório de processamento e explicabilidade (XAI): etapas com tempos, procedência do modelo, mapa de probabilidade, incerteza por espelhamento, comparação hemisférica.
- **v0.4:** máscara cerebral (*skull-strip*) no pré e no pós-processamento; visualização da probabilidade; vistas coronal e sagital.
- **v0.5:** mapas de saliência (Grad-CAM / oclusão) com teste de sanidade, quando houver modelo treinado em TC real; validação externa no ISLES'24 (NCCT); calibração do limiar; *ensemble* de 5 *folds*.
- **v0.6:** visualizador 3D no navegador (NiiVue); relatório PDF por exame; integração MONAI Label para correção de máscaras pelos especialistas.
