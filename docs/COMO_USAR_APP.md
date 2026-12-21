### Passo a passo

1. **Envie um exame de TC de crânio sem contraste**, em um destes formatos:
   - `.nii` ou `.nii.gz` (NIfTI) com intensidades em Unidades Hounsfield;
   - `.zip` contendo **uma** série DICOM de TC (pode ter subpastas).
2. Clique em **Analisar**. O exame é validado, reamostrado como no treino e segmentado.
3. Navegue pelos cortes com o controle deslizante. Use **Ir para maior área de lesão** para pular direto ao corte com mais lesão.
4. Troque a **janela** para enxergar melhor: a janela *AVC estreito (L32/W8)* realça hipodensidades sutis.
5. Baixe a **máscara** (`mascara_lesao.nii.gz`) e o **mapa de probabilidade** (`probabilidade.nii.gz`). Os dois têm a mesma geometria do exame enviado e abrem sobrepostos no 3D Slicer, ITK-SNAP ou similar.

### O que o app recusa (de propósito)

- Arquivos que não sejam NIfTI ou zip de DICOM.
- Séries DICOM de outra modalidade (RM, RX…).
- DICOM com identificadores aparentes (nome de paciente, data de nascimento, instituição…). **Anonimize antes.**
- Volumes com poucos cortes, espaçamento absurdo ou tamanho excessivo.
- Zips com caminhos perigosos ou taxa de compressão anômala.

### Como interpretar

- O volume em mL é a soma dos voxels acima do limiar de probabilidade, no espaçamento original do exame.
- Cada processamento recebe um **ID** e é registrado na trilha de auditoria (sem dados pessoais): hash do arquivo, hash do modelo, volume e tempo.
- O resultado depende do modelo carregado, treinado em dados públicos. **Não o utilize para decisão clínica.**
