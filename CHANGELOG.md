# Histórico de versões

Formato baseado em [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/). Versões seguem [SemVer](https://semver.org/lang/pt-BR/).

## [Não lançado]
### Adicionado
- Volumetria intervalar (`avci.intervals`, experimental): volume de cada classe como intervalo [mínimo, máximo] sob perturbações de aquisição (espelhamento e ±δ HU), com aritmética intervalar no volume do voxel (docs/DECISOES.md, D-008).
- `avci evaluate-intervals`: mede a cobertura (volume de referência dentro do intervalo), a largura, a correlação largura × erro e os resultados por espessura de corte; padrão na divisão de validação.

## [0.3.0] - 2026-12-21
### Adicionado
- `data.ignore_label_values`: valores de máscara ignorados no treino (gradiente zero) e nas métricas, com perda `MaskedDiceCELoss` (idêntica ao DiceCELoss do MONAI quando nada é ignorado). Configurações do AISD ignoram o valor 5.
- `docs/DECISOES.md`: registro das decisões sobre dados e treino.
- `avci convert-aisd`: converte o AISD em NIfTI usando a TC em DICOM (HU e geometria reais) e as máscaras PNG, conferindo o alinhamento corte a corte com os PNGs de imagem (janela medida: −10 a 90 HU); casos que não batem são recusados com motivo em `relatorio_conversao.csv`.
- Relatório de processamento e explicabilidade (XAI) em cada análise, exibido abaixo do visualizador e salvo em `relatorio_processamento.json`:
  - registro de cada etapa (leitura, pré-processamento, inferência, TTA, reversão geométrica, pós-processamento, gravação, comparação hemisférica) com descrição, parâmetros e tempo;
  - descrição do modelo: arquitetura, parâmetros treináveis, hash SHA-256 dos pesos, procedência do treino e métricas de validação;
  - incerteza por espelhamento esquerda-direita (TTA), com mapa e resumo por classe;
  - comparação da densidade (HU) de cada região com a região espelhada no hemisfério oposto.
- Sobreposições no visualizador: segmentação, probabilidade de infarto e incerteza, com legenda de escala.
- Novos downloads: `probabilidade_infarto.nii.gz`, `incerteza.nii.gz` e `relatorio_processamento.json`.
- `inference.flip_tta` na configuração (ativado em `baseline.yaml` e `local_cpu.yaml`).
- Procedência do treino gravada no checkpoint; `avci prepare --dataset-name`.

### Corrigido
- Seleção do melhor modelo e parada antecipada passam a usar o Dice só nos casos em que a classe existe (`train.selection_metric: dice_presente`). O critério anterior premiava um modelo que nunca marcava a classe menos frequente (infarto antigo) e encerrou o treino `aisd01` precocemente (docs/DECISOES.md, D-007).
- Valores de máscara das classes alinhados à legenda oficial do AISD: agudo = {2, 3} (nítido, borrado), antigo = {1} (remoto). Os valores provisórios da v0.2.0 (agudo = 1, antigo = 2) invertiam o infarto antigo; nenhum modelo havia sido treinado com eles.

### Alterado
- Validação passa a registrar também o Dice só nos casos em que a classe existe (`dice_<classe>_presente`, comparável à literatura), no log, em `metricas.csv`, no checkpoint e no relatório do app. A seleção do melhor modelo não mudou.
- `avci train` recusa uma pasta de saída que já contém treino, a menos que se use `--resume` (continuar) ou `--overwrite` (recomeçar); evita sobrescrever um treino longo por engano.
- Espessura máxima de corte aceita passa de 10 para 12 mm (`input_limits.max_spacing_mm`): 32 casos do AISD têm cortes de 10-11 mm, comuns em protocolos clínicos.
- DICOM com `InstitutionName` preenchido passa a gerar aviso em vez de recusa (configurável por `input_limits.reject_institution_name`); identificadores de pessoas continuam recusados.
- Com `flip_tta` ativado, o resultado final é a média da predição normal com a espelhada; o tempo de inferência dobra.

## [0.2.0] - 2026-12-20
### Adicionado
- Distinção entre infarto agudo e infarto antigo (`data.classes`), com métricas, volumes e cores por classe e matriz de confusão na avaliação.
- `configs/local_cpu.yaml` e `docs/RODAR_LOCAL.md`: execução local sem GPU, com tempos medidos.

## [0.1.0] - 2026-12-20
### Adicionado
- Piloto inicial: entrada segura de TC (NIfTI/DICOM), pipeline MONAI de treino e avaliação, app web com visualizador e volume, auditoria, Docker e notebook de treino no Kaggle.
