# Registro de decisões do projeto

Decisões que afetam dados, treino ou resultados. Cada uma tem identificador, data, situação e
justificativa, para rastreabilidade e para a seção de métodos de publicações.

Situações: **vigente**, **provisória** (aguarda revisão), **substituída**.

---

## D-001 · Valor 5 do AISD ("infarto", sem fase definida) é ignorado no treino e nas métricas
- **Data:** 2026-12-21 · **Situação:** provisória, aguarda revisão da equipe clínica
- **Contexto:** o valor 5 aparece em 138 dos 365 casos convertidos (809 mil voxels). Os autores do AISD o contam como lesão, mas não indicam a fase.
- **Alternativas:** (a) agrupar com agudo; (b) agrupar com antigo; (c) tratar como fundo; (d) ignorar.
- **Decisão:** (d), via `data.ignore_label_values: [5]`. As regiões não entram na perda (gradiente zero) nem em Dice, volumes de referência ou matriz de confusão.
- **Justificativa:** (c) ensinaria o modelo a tratar infarto real como tecido normal; (a) e (b) atribuiriam uma fase sem base clínica. (d) não introduz informação falsa.
- **Consequência:** o modelo pode marcar essas regiões como agudo, antigo ou fundo sem penalidade; o desempenho nelas não é medido.

## D-002 · Valor 4 do AISD ("agudo invisível") é tratado como fundo
- **Data:** 2026-12-21 · **Situação:** provisória, aguarda revisão da equipe clínica
- **Contexto:** 105 casos (1,36 milhão de voxels). Infarto agudo não visível na TC, delineado com base na ressonância.
- **Decisão:** fundo, como recomendam os autores do AISD (lesão = valores 1, 2, 3 e 5).
- **Justificativa:** sem sinal na imagem, o modelo não tem como aprender a região; exigir isso induziria predições sem base visual.
- **Alternativa a considerar:** ignorar (como D-001), caso a equipe prefira não penalizar o modelo nessas regiões.

## D-003 · Classes: agudo = valores 2 e 3; antigo = valor 1
- **Data:** 2026-12-21 · **Situação:** vigente
- **Base:** legenda oficial do AISD — 1 remoto, 2 agudo nítido, 3 agudo borrado, 4 agudo invisível, 5 infarto.
- **Histórico:** os valores provisórios da v0.2.0 (agudo = 1, antigo = 2) estavam invertidos; foram corrigidos antes de qualquer treino.

## D-004 · Imagens do AISD vêm do DICOM, não dos PNGs
- **Data:** 2026-12-21 · **Situação:** vigente
- **Justificativa:** os PNGs são uma janela de −10 a 90 HU em 8 bits, sem HU nem tamanho de voxel. O DICOM fornece HU e geometria reais, iguais aos exames enviados ao app. Os PNGs são usados só para verificar o alinhamento das máscaras (correlação mínima observada: 0,9979 nos 365 casos).

## D-005 · Espessura máxima de corte aceita: 12 mm
- **Data:** 2026-12-21 · **Situação:** vigente
- **Contexto:** 32 casos do AISD têm cortes de 10 a 11 mm, espessura comum em protocolos clínicos. O limite anterior (10 mm) os excluía.

## D-006 · Nome da instituição no DICOM gera aviso, não recusa
- **Data:** 2026-12-21 · **Situação:** vigente
- **Justificativa:** o campo não identifica o paciente (não consta entre os identificadores da HIPAA Safe Harbor), no AISD contém um código anonimizado, e o app não armazena metadados DICOM. Identificadores de pessoas continuam recusados. Reversível por `input_limits.reject_institution_name: true`.

## D-007 · Melhor modelo escolhido pelo Dice só nos casos em que a classe existe
- **Data:** 2026-12-22 · **Situação:** vigente
- **Contexto:** no treino `aisd01` (split `c9e2d49caeea6d7b`), a seleção usava o Dice médio sobre todos os casos de validação, contando 1,0 quando a classe não existia e nada era marcado. O infarto antigo falta em ~metade dos casos. Na época 15, o Dice do antigo foi exatamente 0,5000: o modelo não marcava antigo em nenhum caso e foi eleito o melhor. Quando passou a aprender o antigo (e a cometer falsos positivos), a métrica caiu para 0,03–0,13 e a parada antecipada encerrou o treino na época 55, com a perda ainda caindo (0,97 → 0,89) e o Dice do agudo subindo (0,19 → 0,22).
- **Decisão:** `train.selection_metric: dice_presente` — média entre as classes do Dice calculado só nos casos em que a classe existe (comparável à literatura). O Dice sobre todos os casos continua registrado como indicador de falsos positivos.
- **Consequência:** o checkpoint `aisd01/best.pt` não deve ser usado como modelo de referência; o treino será refeito (`aisd02`).

## D-008 · Volume do infarto também como intervalo [mínimo, máximo]
- **Data:** 2026-12-25 · **Situação:** experimental (linha de pesquisa em Aritmética Intervalar)
- **Método:** a mesma rede e a mesma regra de decisão do app são aplicadas sob 6 perturbações (original e espelhada, cada uma com 0 e ±δ HU; padrão δ = 5 HU). Por classe, o mínimo conta os voxels marcados em todas as perturbações e o máximo, os marcados em pelo menos uma. A aritmética intervalar multiplica esse intervalo de contagem pelo intervalo do volume do voxel (tolerância opcional no espaçamento).
- **Garantia e limite:** todo volume obtido por uma perturbação do conjunto está dentro do intervalo, e a estimativa pontual do app também. Isso NÃO garante conter o volume verdadeiro; a cobertura é medida empiricamente por `avci evaluate-intervals`.
- **Escolha de δ:** 5 HU é uma suposição inicial para variação de calibração entre tomógrafos, a ser justificada pela literatura de controle de qualidade de TC ou calibrada na validação.
- **Hipóteses a testar:** cobertura alta com largura pequena; largura correlacionada com o erro (Spearman > 0); intervalos mais largos em cortes acima de 5 mm.
- **Não muda o MONAI:** é uma camada sobre o `Predictor`, sem alterar o framework nem o modelo treinado.

## Limitação registrada · AISD não contém exames sem lesão
- Todos os 365 casos convertidos têm alguma região rotulada. O modelo não verá cérebros normais no treino e a especificidade por caso não pode ser medida nesta base. Mitigação futura: incluir exames normais de outra base (ex.: CQ500 sem achados).
