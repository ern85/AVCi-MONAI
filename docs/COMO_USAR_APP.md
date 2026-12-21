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
   - `probabilidade_agudo.nii.gz` e `probabilidade_antigo.nii.gz`: probabilidade de 0 a 1 por voxel.

### O que o app recusa (de propósito)

- Arquivos que não sejam NIfTI ou zip de DICOM.
- Séries DICOM de outra modalidade (RM, RX…).
- DICOM com identificadores aparentes (nome de paciente, data de nascimento, instituição…). **Anonimize antes.**
- Volumes com poucos cortes, espaçamento absurdo ou tamanho excessivo.
- Zips com caminhos perigosos ou taxa de compressão anômala.

### Como interpretar

- O voxel é marcado como infarto quando a probabilidade de "não ser fundo" passa do limiar. A classe (agudo ou antigo) é a de maior probabilidade.
- O volume em mL de cada classe é calculado no espaçamento original do exame.
- A fase **subaguda** (dias a semanas) tem aspecto intermediário e é onde o modelo mais deve errar a classe.
- Cada processamento recebe um **ID** e é registrado na trilha de auditoria (sem dados pessoais).
- O resultado depende do modelo carregado, treinado em dados públicos. **Não o utilize para decisão clínica.**
