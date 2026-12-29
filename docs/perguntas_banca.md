# Perguntas prováveis da banca e respostas

Respostas curtas, com os números do projeto (execução oficial na Databricks, salvo quando indicado como local).
Detalhes no [model card](model_card.md), no [plano de monitoramento](monitoring_plan.md) e na
[arquitetura](architecture.md).

**1. Por que usar Machine Learning se o modelo escolhido usa só o INDE?**
Testamos modelos com 19 features (logística, random forest com busca de 96 combinações, gradient boosting).
O melhor deles não superou a logística com o INDE no teste: diferença de PR-AUC de −0,055, IC 95% [−0,124;
+0,003]. O gate, definido antes do treino, promoveu o mais simples. O aprendizado de máquina entrou em
três pontos: escolha do corte por dados (INDE < 6,92, não o 6,0 oficial), probabilidade calibrada e um
processo que troca o modelo por um melhor sem mudar nada no consumo, assim que um aparecer.

**2. Qual o ganho em relação a uma regra determinística?**
Comparamos com regras fixas (model card, "Comparação com regras fixas"). "Quem já está em Quartzo" (INDE < 6)
não antecipa nenhuma das 63 quedas. O corte aprendido antecipa 39 das 63, com precisão de 0,41. Uma regra "INDE < 7" dá resultado parecido: o ganho está na escolha do corte com uma regra de
custo definida antes (recall ≥ 0,70 na CV do treino), não em uma fórmula complexa. Além disso, o pipeline
tem validação de entrada, versionamento, gate, deploy com rollback e monitoramento, que uma regra numa
planilha não tem.

**3. Por que o modelo que antecipa mais quedas não foi promovido?**
O candidato com tendência pega 49 das 63 quedas (contra 39) e 13 das 20 quedas vindas da Ametista (contra 0),
mas sinaliza 254 estudantes (contra 158), com precisão 0,299, abaixo do mínimo de 0,30, e PR-AUC menor. Os
critérios foram fixados antes do treino; mudá-los depois de ver o teste seria ajustar o modelo ao teste. A
limitação (ponto cego nas quedas da Ametista) está documentada como próximo passo, para validar em um novo ciclo.

**4. Como evitaram vazamento entre anos do mesmo estudante?**
(a) Divisão temporal: treino com origens 2022–2023, teste com origem 2024; nenhum par do teste está no
treino. (b) Na validação cruzada do treino, `StratifiedGroupKFold` agrupado por estudante: o mesmo
estudante nunca fica em treino e validação ao mesmo tempo. (c) Features só do ano *t*; o rótulo vem de *t+1*.
A pedra do ano *t* fica fora das features.

**5. Como garantem que o teste não influenciou a seleção final?**
Modelo candidato, hiperparâmetros, limiar e calibração foram escolhidos só na CV do treino. O teste foi
usado uma vez, no gate. Com transparência: a regra de promoção v2 (promover o modelo simples se o candidato
falhar) foi criada depois de uma execução local em que o gate reprovou o candidato. Ela foi fixada antes da
execução oficial e não altera critérios nem candidato. Como teste de robustez, aplicamos o gate às métricas
da CV: nada seria promovido (precisão abaixo de 0,30 nos dois), porque a prevalência no treino é menor
(10,4% contra 13,3%). Isso está documentado como dependência da decisão em relação ao ano de teste.

**6. Uma probabilidade de 80% corresponde a 80% de casos reais?**
Antes da versão 5, não: a média prevista era 0,31 contra 13,3% de casos reais (efeito do `class_weight`).
Aplicamos calibração de Platt ajustada só na CV do treino (versão 5; Brier 0,123 → 0,089). A curva de calibração no teste (execução oficial, v5)
ficou próxima da diagonal nas faixas baixas e ainda **subestima** o risco mais alto: entre os 15 estudantes com
probabilidade ≥ 0,5, 87% chegaram a Quartzo; na faixa "alta" (≥ 0,30, 43 estudantes), 65% observados contra
48% previstos. Ou seja, um "80%" hoje é, se algo, conservador. A amostra nessas faixas é pequena (dezenas de
estudantes), então a conferência é refeita a cada novo ano com rótulo, e a diferença é sinal para recalibrar.

**7. Como o monitoramento detecta deterioração se o rótulo é anual?**
Em duas escalas. Mensal (Job agendado): sinais sem rótulo, como % de entradas rejeitadas, % de sinalizados
contra a referência e PSI das features no log de 30 dias. Anual: quando a nova base PEDE chega, o ano mais
recente ganha rótulo e o notebook 04 mede o desempenho real por trajetória (recall da permanência e da
queda). Os limites (PR-AUC ≥ 0,45, recall ≥ 0,60, recall da queda ≥ 0,50) vêm dos ICs do teste. Limitação
honesta: na Free Edition o endpoint não suporta tabela de inferência, então as chamadas externas não chegam
ao log. O código para ler essa tabela está pronto e testado; aqui as verificações do log ficam como
"amostra insuficiente".

**8. O que acontece se uma versão é aprovada e o deploy falha?**
A versão aprovada vai primeiro para o endpoint e passa por um smoke test: versão servida, contrato de
saída, entrada válida pontuada e entrada inválida rejeitada. O `@champion` só muda se o teste passar, e o
antigo vira `@anterior`. Se falhar, o endpoint volta automaticamente para o champion, a versão recebe as tags
`deploy_status=rollback` e `rollback_motivo`, e o Job falha e notifica. O parâmetro `simular_falha=sim`
demonstra esse caminho. Há também o rollback manual, pelo notebook 05.

**9. Onde está a integração contínua?**
`.github/workflows/tests.yml`: a cada push e pull request na `main`, o GitHub Actions instala as versões
fixadas de `requirements.txt`, compila o código e roda os testes (dados, validação de entrada, trajetórias,
calibração, deploy seguro e rollback, monitoramento e Jobs). O deploy contínuo acontece no Job de treino,
condicionado ao gate e ao smoke test.

**10. Qual o impacto dos 92 falsos positivos na capacidade de atendimento?**
Dos 679 estudantes do ano de teste, 158 são sinalizados (23%): 66 casos reais e 92 alarmes falsos, ou seja,
42 de cada 100 sinalizados chegam de fato a Quartzo. A escolha foi intencional: perder um estudante que
precisava de apoio custa mais que uma conversa a mais. Se a equipe não comportar 158 conversas, há duas
alavancas sem retreinar:
(a) atender primeiro a faixa "alta" (43 estudantes, 65% chegam a Quartzo; execução local);
(b) um corte mais rígido, como INDE < 6,5, que sinaliza 75 estudantes com 56% de precisão, mas antecipa só
15 das 63 quedas.

Essa troca é uma decisão da Passos Mágicos, não do modelo. Os 92 também não são um erro sem valor: são
estudantes com INDE perto do limite e que, no mínimo, merecem atenção.
