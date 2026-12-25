# Rodar localmente, sem custo

Tudo neste projeto roda num computador comum, **sem GPU e sem serviço pago**. A GPU só acelera.

## Quanto custa em tempo (medido)

Medições feitas numa máquina de **apenas 2 núcleos de CPU, sem GPU** (computadores de mesa e notebooks atuais costumam ter de 4 a 16 núcleos e serão mais rápidos):

| Tarefa | Configuração | Tempo | Memória |
|---|---|---|---|
| Analisar 1 exame (512×512, 32 cortes de 5 mm) | baseline | **~4 s** | pico de ~1,6 GB |
| Treinar 1 época no AISD (~280 casos de treino) | `configs/local_cpu.yaml` | ~2 min* | ~3–4 GB com cache (estimado) |
| Treino completo (até 120 épocas, com parada antecipada) | `configs/local_cpu.yaml` | **~3 h de computação + validação*** | |
| Treino completo (até 300 épocas) | `configs/baseline.yaml` | ~1,8 dia* | |

\* Estimativas extrapoladas do tempo medido de um passo de treino; carregamento de dados e validação acrescentam tempo.

**Conclusão:** analisar exames localmente é rápido. Treinar localmente é viável com `local_cpu.yaml` (deixe rodando à noite). O baseline completo é para quando houver GPU (Kaggle gratuito ou máquina do laboratório).

## Requisitos

- Python **3.12** ou 3.13 (python.org)
- 8 GB de RAM (16 GB recomendados para treinar)
- ~3 GB livres em disco + espaço para o AISD

## Instalação

### Windows (PowerShell)

```powershell
cd avci-monai-pilot
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu   # versão só-CPU, bem menor
pip install -r requirements-dev.txt
pip install -e . --no-deps
pytest                                   # deve terminar com "passed" e nenhum "failed"
```

### Linux / macOS

```bash
cd avci-monai-pilot
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu   # no macOS use só: pip install torch==2.8.0
pip install -r requirements-dev.txt
pip install -e . --no-deps
pytest
```

## Abrir o app

```bash
python app.py
```

Abra **http://127.0.0.1:7860** no navegador. Sem modelo, o app funciona como visualizador de TC.
O endereço `127.0.0.1` só é acessível no próprio computador; nenhum exame sai da máquina.

Com um modelo treinado:

```bash
# Windows:  $env:AVCI_MODEL_PATH="runs\exp01\best.pt"; python app.py
AVCI_MODEL_PATH=runs/exp01/best.pt python app.py
```

## Treinar localmente

```bash
# 1. Dados: baixe do github.com/GriffinLiang/AISD os arquivos image.zip, mask.zip e
#    dicom-0/1/2/3.tar.gz. Descompacte em data/aisd/ para ficar assim:
#      data/aisd/image/<id>/000.png ...   data/aisd/mask/<id>/000.png ...   data/aisd/dicom/<id>/CT/*.dcm
# 2. Converter para NIfTI (HU e geometria do DICOM; máscaras PNG conferidas corte a corte)
avci convert-aisd --aisd-root data/aisd --output data/aisd_nifti
#    Leia o resumo: casos convertidos, recusados (com motivo) e quantos casos têm cada valor de máscara.
# 3. Parear e dividir por paciente
avci prepare --images-dir data/aisd_nifti/images --labels-dir data/aisd_nifti/masks \
             --dataset-name AISD --out data/datalist.json
avci inspect-labels --datalist data/datalist.json
# 4. Treinar (pode interromper; para continuar, acrescente --resume runs/local01/last.pt)
avci train --config configs/local_cpu.yaml --datalist data/datalist.json --output runs/local01
# 5. Avaliar no conjunto de teste
avci evaluate --checkpoint runs/local01/best.pt --datalist data/datalist.json --output runs/local01/avaliacao
```

Dicas:
- Deixe o computador ligado na tomada e desative a suspensão durante o treino.
- Se faltar memória, reduza `train.cache_rate` (ex.: `0.3`) em `configs/local_cpu.yaml`.
- No Windows, se o treino travar ao iniciar, use `num_workers: 0`.
- Acompanhe `runs/local01/metricas.csv`: as colunas `dice_agudo` e `dice_antigo` devem subir ao longo das épocas.

## Volumetria intervalar (experimental)

Mede se o volume de referência cai dentro do intervalo de volume previsto pelo modelo. Roda na
divisão de **validação** (o teste fica reservado para a avaliação final):

```bash
avci evaluate-intervals --checkpoint runs/aisd02/best.pt --datalist data/datalist.json \
  --output runs/aisd02/intervalos --device mps
```

- `--hu-delta 5`: deslocamento de HU das perturbações (padrão 5). Repita com 3 e 10 para ver a sensibilidade.
- `--spacing-tol 0.02`: tolerância de ±2% no tamanho do voxel (padrão 0).
- Custo: 6 inferências por exame, cerca de 6 vezes o tempo do `avci evaluate`.

Saídas em `--output`: `intervalos_validation.csv` (um caso por linha) e `resumo_intervalos_validation.json`
(cobertura, largura, Spearman largura × erro, por classe e por espessura de corte). Método e limites em
`docs/DECISOES.md`, D-008.
