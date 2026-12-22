### Passo a passo

1. **Envie um exame de TC de crânio sem contraste**, em um destes formatos:
   - `.nii` ou `.nii.gz` (NIfTI) com intensidades em Unidades Hounsfield;
   - `.zip` contendo **uma** série DICOM de TC (pode ter subpastas).
2. Clique em **Analisar**. O exame é validado, reamostrado como no treino e segmentado.
3. O modelo separa duas classes de infarto cerebral:
   - 🟥 **Infarto agudo**: lesão do AVC atual (hipodensidade sutil);
   - 🟦 **Infarto antigo**: sequela de AVC anterior (densidade próxima à do líquor, com perda de volume).
4. Navegue pelos cortes com o controle deslizante ou use os botões **Ir para maior área** de cada classe.
5. Em **Mostrar**, ligue ou desligue cada classe. Troque a **janela**: a *AVC estreito (L32/W8)* realça hipodensidades sutis.
6. Baixe os resultados (mesma geometria do exame; abrem sobrepostos no 3D Slicer ou ITK-SNAP):
   - `mascara_classes.nii.gz`: 0 = fundo, 1 = agudo, 2 = antigo;
   - `probabilidade_infarto.nii.gz`, `probabilidade_agudo.nii.gz` e `probabilidade_antigo.nii.gz`: probabilidade de 0 a 1 por voxel;
   - `incerteza.nii.gz`: discordância entre a análise normal e a espelhada;
   - `relatorio_processamento.json`: relatório completo do processamento.

### Relatório do processamento e explicabilidade (XAI)

Abaixo do visualizador, a caixa **Relatório do processamento e explicabilidade** tem quatro abas:

- **Explicação do resultado**
  - *Estabilidade da predição*: o exame é analisado normal e espelhado; onde as duas respostas discordam, o modelo está instável. Veja onde isso acontece com a sobreposição **Incerteza (TTA)**.
  - *Comparação com o hemisfério oposto*: densidade média (HU) de cada região comparada com a região espelhada no outro hemisfério, o mesmo raciocínio visual usado na leitura da TC.
- **Processamento**: cada etapa executada, com o que foi feito, os parâmetros usados e o tempo gasto.
- **Modelo**: arquitetura, número de parâmetros, hash dos pesos, dados e algoritmo de treino, métricas de validação.
- **Relatório completo (JSON)**: tudo acima em formato estruturado. O arquivo `relatorio_processamento.json` também fica nos downloads, para anexar a trabalhos acadêmicos.

Sobreposições do visualizador:
- **Segmentação**: classes em cores (vermelho = agudo, azul = antigo);
- **Probabilidade de infarto**: mapa de calor de 0 a 1;
- **Incerteza (TTA)**: mapa de calor da discordância entre a análise normal e a espelhada.

A incerteza indica *estabilidade*, não a chance de o resultado estar certo: um modelo pode errar de forma estável.

### O que o app recusa (de propósito)

- Arquivos que não sejam NIfTI ou zip de DICOM.
- Séries DICOM de outra modalidade (RM, RX…).
- DICOM com identificadores aparentes de pessoas (nome do paciente, data de nascimento, endereço, telefone, médico solicitante). **Anonimize antes.**
  O nome da instituição de origem gera apenas um aviso, porque não identifica o paciente e nenhum metadado DICOM é armazenado; a configuração `input_limits.reject_institution_name: true` passa a recusá-lo.
- Volumes com poucos cortes, espaçamento absurdo ou tamanho excessivo.
- Zips com caminhos perigosos ou taxa de compressão anômala.

### Como interpretar

- O voxel é marcado como infarto quando a probabilidade de "não ser fundo" passa do limiar. A classe (agudo ou antigo) é a de maior probabilidade.
- O volume em mL de cada classe é calculado no espaçamento original do exame.
- A fase **subaguda** (dias a semanas) tem aspecto intermediário e é onde o modelo mais deve errar a classe.
- Cada processamento recebe um **ID** e é registrado na trilha de auditoria (sem dados pessoais).
- O resultado depende do modelo carregado, treinado em dados públicos. **Não o utilize para decisão clínica.**
