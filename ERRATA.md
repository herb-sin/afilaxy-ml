# Errata

**Artigo:** Sin, H. J. e Silva, M. D. (2026). *Predicting Asthma Exacerbations in Digital Health Ecosystems Using Machine Learning Frameworks*. Anais do Encontro Nacional de Inteligência Artificial e Computacional (ENIAC 2026). SBC.

**Data desta errata:** 5 de novembro de 2026 (atualizada em 1º, 13 e 14 de dezembro de 2026)

**DOI da versão publicada:** [10.5753/eniac.2026.30598](https://doi.org/10.5753/eniac.2026.30598)

**Versão final corrigida:** [`ENIAC2026_artigo_corrigido.pdf`](ENIAC2026_artigo_corrigido.pdf), de 13 de dezembro de 2026, preparada para substituir o artigo na SBC OpenLib (SOL). Esta errata descreve essa versão.

**Versão corrigida anterior:** [PDF de 1º de dezembro de 2026](https://github.com/herb-sin/afilaxy-ml/blob/dec7825/ENIAC2026_artigo_corrigido.pdf), no histórico deste repositório. As diferenças entre as duas estão na [revisão final](#revisão-final-13-de-dezembro-de-2026).

---

## Adendo (novembro de 2026): estudo de ablação

Um estudo de ablação posterior à publicação reproduziu exatamente os resultados da Tabela 3 (XGBoost: AUC 0,913; recall 0,892 no limiar 0,466). No entanto, ao remover as três variáveis sintéticas derivadas do rótulo (`riskScore` e `hadCrisisToday`, calculadas a partir do `symptom_score`, que também define `high_risk`; e `emergencyCount`, sorteada com probabilidade que depende diretamente de `high_risk`), a AUC de todos os modelos cai para cerca de 0,50, equivalente ao acaso.

| Cenário | AUC do XGBoost (teste) | AUC média (30 dobras) |
|---|---|---|
| Original (15 variáveis) | 0,913 | 0,925 |
| Sem `emergencyCount` | 0,896 | 0,914 |
| Sem as 3 variáveis derivadas do rótulo | 0,434 | 0,479 |
| Apenas as colunas originais da base | 0,431 | 0,493 |

Assim, o desempenho reportado decorre de vazamento de dados por construção, e não de capacidade preditiva. Os resultados devem ser interpretados como uma **demonstração do pipeline metodológico**, e não como evidência de que o modelo prevê o risco de exacerbação. A Seção 4.3 do artigo publicado mencionava apenas que o `riskScore` introduzia uma sobreposição indireta que contribuía "parcialmente" para a AUC. O artigo descrevia as quatro variáveis como sintéticas, mas não informava que `hadCrisisToday` e `emergencyCount` também derivavam do rótulo, nem que `emergencyCount` dependia diretamente de `high_risk`. A ablação mostrou que essas três variáveis explicam a totalidade do desempenho.

O `riskScore` não depende só dos sintomas: combina a soma de sintomas (peso de 35%) com poluição (30%), déficit de FEV₁ (20%) e pólen (15%), mais um ruído aleatório. Por isso, poluição, FEV₁ e pólen também aparecem entre os cinco atributos mais importantes da Figura 3: eles permitem ao modelo descontar essa parte do escore e recuperar a soma de sintomas. A AUC média do XGBoost nas mesmas 30 dobras mostra isso ([`ablacao_decomposicao.csv`](ablacao_decomposicao.csv)):

| Variáveis usadas | AUC média (30 dobras) |
|---|---|
| Só poluição, FEV₁ e pólen | 0,496 |
| Só `riskScore` | 0,765 |
| `riskScore`, poluição, FEV₁ e pólen | 0,919 |
| Todas as 15 | 0,925 |

Os testes estatísticos (Wilcoxon pareado, 30 dobras de validação cruzada 10-fold repetida 3 vezes) indicam ainda que, no cenário original, a Regressão Logística teve AUC maior que o XGBoost (diferença média de 0,015; p ≈ 1,9 × 10⁻⁹). Esse valor de p deve ser lido como indicativo: as dobras de validação cruzada repetida não são independentes, o que torna o teste otimista, e 1,9 × 10⁻⁹ é o menor valor possível no teste exato com 30 pares (significa apenas que as 30 diferenças tiveram o mesmo sinal).

### Limiar de decisão escolhido no conjunto de teste

O artigo publicado informa que o limiar de 0,466 foi "calibrado para maximizar o F1-Score", mas não diz em qual conjunto. No código ([`eniac_experiment.py`](eniac_experiment.py), seção 7), o limiar foi escolhido varrendo valores sobre o **próprio conjunto de teste**, que o artigo descreve como "independente". Por isso, o Recall de 89,2% no limiar otimizado é uma estimativa otimista, mesmo sem considerar o vazamento. Com o limiar calibrado apenas no treino (predições fora da dobra), o XGBoost obtém Recall de 0,899 e especificidade de 0,751 no cenário original. Sem as variáveis derivadas do rótulo, todos os modelos passam a classificar praticamente todos os casos como alto risco (Recall 1,000, especificidade 0,000). Os valores de todos os modelos e cenários com o limiar calibrado no treino estão em [`ablacao_limiar_treino.csv`](ablacao_limiar_treino.csv).

### Correções de interpretação na versão corrigida (dezembro de 2026)

A versão corrigida publicada em 5 de novembro ajustava apenas as referências. Ela ainda afirmava capacidade preditiva e, em dois pontos, ficou menos transparente que a versão publicada. A versão de 1º de dezembro corrigiu isso. Os itens abaixo descrevem aquela versão; os que voltaram a mudar estão na [revisão final](#revisão-final-13-de-dezembro-de-2026).

| Onde | Texto anterior | Correção |
|---|---|---|
| Primeira página | Sem aviso | Nota de correção com o resultado da ablação, a escolha do limiar no teste e o link para esta errata. |
| Resumo e *Abstract* | "base de dados de perfis asmáticos"; "forte capacidade de classificação" | A base é descrita como sintética, enriquecida com quatro variáveis simuladas; o texto informa o resultado da ablação e que os resultados demonstram o pipeline, não capacidade preditiva. |
| Seção 1 | "No Brasil, figura entre as principais causas de internação no SUS [...]" (Carvalho-Pinto et al., 2021) | A diretriz citada não traz essa afirmação. Passa a dizer o que ela sustenta: a asma grave impõe custos elevados às famílias e ao SUS. |
| Seção 3 | O XGBoost calibrado "para blindar o paciente contra falsos negativos, validando a viabilidade de conversão [...] para inferência leve na borda" | A conversão para inferência na borda passa a ser descrita como objetivo futuro, não implementado nem testado. |
| Seção 4.2 | Etapas 1 e 2 descritas como parte do experimento (imputação por mediana móvel, janelas de 7 e 14 dias, dados climáticos) | Esclarece que essas etapas descrevem o pipeline proposto para o aplicativo. A base *proxy* não tem valores ausentes nem dados temporais ou climáticos; o experimento usou 11 das 29 colunas da base, com normalização Min-Max, e as 4 variáveis sintéticas. |
| Seções 4.2.4 e 5.1 | "preservando a distribuição epidemiológica real"; "refletindo a realidade epidemiológica" | Retirado: a base é sintética. |
| Seção 4.1 | "descartando viés no desenho do rótulo" | Esclarece que a verificação trata só do balanceamento das classes, não da validade do rótulo. |
| Seção 4.3 | Sobreposição "indireta" e "parcial" apenas do `riskScore` | Descreve as três variáveis derivadas do rótulo e o resultado da ablação. |
| Seção 5 | "4 variáveis mapeadas ao Afilaxy" (a versão publicada dizia "sintéticas"; a versão de novembro havia retirado a palavra) | "4 variáveis sintéticas que emulam dados do Afilaxy, três delas geradas a partir do rótulo". |
| Seção 5.1 | "Na ausência de testes estatísticos [...]" | Acrescenta o resultado do Wilcoxon da ablação, com a ressalva acima. |
| Seção 5.1 | "O XGBoost é adotado como modelo de referência para implantação (*deployment*)" | Passa a ser apenas o modelo de referência das análises seguintes: sem capacidade preditiva demonstrada, não há base para implantá-lo. |
| Seção 5.2 | "alta capacidade de detecção"; "avanço na triagem automatizada" | Retirado. |
| Seção 5.3 | Limiar "calibrado para maximizar o F1-Score" | Acrescenta que o limiar foi escolhido no conjunto de teste. |
| Seção 5.4 | `emergencyCount` como "contagem de acionamentos do botão de emergência no app"; `riskScore` como "saída do motor heurístico do Afilaxy"; importâncias "compatíveis com o conhecimento clínico" | As duas são descritas como variáveis sintéticas derivadas do rótulo; o predomínio delas é apontado como assinatura do vazamento. |
| Figura 3 | Eixo rotulado "Ganho Relativo (F-Score Weight)" | A legenda informa que os valores são de ganho relativo e que o rótulo "F-Score Weight" está incorreto. |
| Seção 5.5 | "Superação do Motor Heurístico" | Nenhuma comparação com o escore heurístico foi feita; o item passa a dizer isso. |
| Conclusão | "elevada capacidade discriminativa [...] superando abordagens puramente heurísticas" (frase acrescentada na versão de novembro; não constava da versão publicada) | Substituída pelo resultado da ablação. |

### Revisão final (13 de dezembro de 2026)

Uma nova conferência do artigo contra os dados, o código e os textos das referências encontrou outros erros. **A conclusão e os resultados dos modelos não mudam.** Em relação à versão de 1º de dezembro:

| Onde | Texto de 1º de dezembro | Correção |
|---|---|---|
| Primeira página | Caixa com a nota de correção | Passa a ser uma linha no rodapé, que informa que a versão substitui a publicada originalmente e traz o link para esta errata. O resultado da ablação e a escolha do limiar no teste continuam no Resumo, no *Abstract* e no corpo do artigo. |
| Resumo, *Abstract* e Seções 1, 4.1, 4.2.4, 4.3 e 5.1 | Rótulo definido com base nos critérios ou nas diretrizes da GINA | O rótulo é **inspirado** nos critérios da GINA, mas não os reproduz: conta cinco sintomas da base, e não os quatro itens avaliados nas últimas quatro semanas. |
| Seção 1 | "mais de 260 milhões de pessoas" e "450 mil mortes anuais evitáveis" (GINA, 2024) | O relatório citado informa cerca de 300 milhões de pessoas e em torno de mil mortes por dia, a maioria evitável. |
| Seção 1 | Escores heurísticos "falham em mapear correlações não lineares" | Passa a ser uma hipótese: eles "podem não capturar relações não lineares". |
| Seção 2.1 | Telemetria climática atribuída a Demiris et al. (2019) | A citação passa a sustentar apenas os dados criados ou registrados pelo paciente. |
| Seção 2.2 | A arquitetura do XGBoost "otimiza a execução local" no aplicativo | A execução local é descrita como hipótese não testada. |
| Seção 3 | Afirmações sobre Bousquet et al., Merchant et al. e Tsang et al. | Ajustadas ao que os resumos desses trabalhos dizem. Ver as seções [1](#1-referências-inexistentes) e [2](#2-referências-descritas-de-forma-errada). |
| Seção 4 | Base de dados sem referência | Inclui El Kharoua (2024) e a licença CC BY 4.0. |
| Seção 4 | O desenho experimental "garante" o controle de sobreajuste | Os cuidados reduzem o risco de sobreajuste, mas não impediram o vazamento de rótulo. |
| Seção 4.1 | *Diagnosis* descartado "para mitigar *data leakage*" | Foi descartado porque indica se a pessoa tem asma, e não o risco de exacerbação. |
| Seção 4.2 | Sem explicação sobre a escolha das 11 colunas | Informa que foram escolhidas sem critério formal de seleção. |
| Seção 4.2.2 | Guarnieri e Balmes (2014) sobre "hiperresponsividade brônquica" | Passa a tratar do papel da poluição nas exacerbações de asma. |
| Seção 4.2.3 | Hiperparâmetros selecionados "em cada partição" | Foi escolhida a combinação com a maior AUC média nas cinco partições. |
| Seção 4.2.4 | Teste "independente" que garantiria "a generalização do modelo para novos indivíduos" | Teste separado. Como a base é sintética e transversal, não permite afirmar que o modelo generaliza para pacientes reais. |
| Seção 4.2.4 | VPP e VPN entre as métricas | A lista passa a trazer as métricas que o artigo apresenta: Recall, Especificidade, Precisão, F1-Score e AUC. |
| Seção 4.3 e Conclusão | Sem informação sobre o diagnóstico de asma na base | Apenas 124 dos 2.392 registros (5,2%) têm diagnóstico de asma: o rótulo não mede risco de exacerbação em pessoas com a doença. |
| Seção 4.3 | Sem menção a `ExerciseInduced` | Informa que esse sexto sintoma permaneceu entre as variáveis do modelo. Sua retirada não altera a AUC média do XGBoost (0,925). |
| Seção 5 | Idade de 5 a 80 anos; FEV₁ ≈ 2,54 L/s; FVC ≈ 3,00 L/s; "atividade física" entre as variáveis | Idade de 5 a 79 anos; médias de 2,55 L (FEV₁) e 3,74 L (FVC); a variável é `ExerciseInduced`, sintomas induzidos por exercício. |
| Seção 5.1 | XGBoost como referência por sua regularização e compatibilidade com inferência em borda | Mantido por continuidade com a versão publicada, e não por ter desempenho superior. A taxa de aprendizado e a profundidade escolhidas ficaram no limite da grade de busca. |
| Tabela 3 | Sem Precisão nem Especificidade | As duas métricas foram incluídas. Os demais valores não mudam. |
| Seção 5.3 | Limiar alinhado à "precaução clínica", que prioriza a captura de exacerbações | O critério usado, o F1-Score, não prioriza a Sensibilidade. O ajuste identificou 7 casos de alto risco a mais, com 2 falsos positivos adicionais. |
| Seção 5.4 | Vazamento apontado nas variáveis derivadas do rótulo | Os cinco atributos mais importantes refletem o vazamento, como mostra a decomposição acima. |
| Figuras 1, 2 e 3 | Títulos e textos encobertos; eixo da Figura 3 rotulado "F-Score Weight" | Figura 1 reorganizada; Figuras 2 e 3 refeitas com os mesmos dados. O eixo da Figura 3 passa a ser "Ganho relativo". |
| Fontes das Tabelas 2 e 3 e das Figuras 2 e 3 | 2025 | 2026, ano em que a tabela foi elaborada e os experimentos foram feitos. |
| Conclusão | "7 variáveis adicionais" a integrar no aplicativo | O número foi retirado. |
| Referências | Altman e Bland (1994), *Diagnostic tests 2: Predictive values* | O artigo que trata de sensibilidade é *Diagnostic tests 1: Sensitivity and specificity*. |

Script e resultados da ablação: [`ablacao.py`](ablacao.py), [`ablacao_resultados.csv`](ablacao_resultados.csv), [`ablacao_decomposicao.csv`](ablacao_decomposicao.csv) e [`ablacao_limiar_treino.csv`](ablacao_limiar_treino.csv). Para reproduzir: `python ablacao.py asthma_disease_data.csv ablacao_resultados.csv`, com as versões de [`requirements.txt`](requirements.txt).

Em 14 de dezembro de 2026, `ablacao_resultados.csv` foi gerado de novo com essas versões. Só mudaram valores do Gradient Boosting: até 0,005 na AUC e, sem as variáveis derivadas do rótulo, o Recall (de 0,888 para 0,809) e o F1-Score (de 0,694 para 0,670) no limiar de 0,5. Nenhum número citado nesta errata ou no artigo foi afetado.

---

## Resumo

Depois da publicação, conferimos as 13 referências do artigo nos sites das editoras e em doi.org. Encontramos três tipos de problema:

1. **Duas referências não existem:** Alotaibi et al. (2020) e Patel et al. (2021). Não há publicação com esses títulos, autores e dados. As afirmações que se apoiavam nelas ficaram sem fonte.
2. **Duas referências estavam descritas de forma errada:** Merchant et al. (2016) e Bousquet et al. (2017) foram citadas com afirmações que não correspondem ao conteúdo desses trabalhos.
3. **Seis referências tinham dados bibliográficos errados**, como ano, revista, volume ou páginas.

**As correções de referências não alteram os dados, o código, os experimentos nem os números publicados.** Os valores publicados na Tabela 3 e nas Figuras 2 e 3 e todas as métricas (AUC de 91,3%, Sensibilidade de 89,2% no limiar de 0,466 e os demais valores) se reproduzem como publicados. Elas afetam a fundamentação teórica (Seções 1, 2 e 3), trechos da Seção 4, a Tabela 2 e a lista de referências. A interpretação desses números, porém, foi revista no [adendo acima](#adendo-novembro-de-2026-estudo-de-ablação).

Pedimos à SBC a substituição do artigo publicado nos anais. Até que ela ocorra, esta errata corrige os trechos indicados abaixo. A responsabilidade pelos erros é dos autores, e pedimos desculpas a quem leu ou citou o trabalho.

---

## 1. Referências inexistentes

### Alotaibi et al. (2020)

> Alotaibi, S. et al. (2020). Machine learning applications in asthma monitoring and management: A systematic review. *IEEE Access*, 8:109508–109521.

O IEEE Xplore não tem nenhum artigo com esse título. A referência foi **removida**.

| Onde aparecia | Afirmação | Correção |
|---|---|---|
| Seção 3, 2º parágrafo | Uma revisão sistemática "evidenciou que modelos baseados em comitês de árvores, como Random Forest e Gradient Boosting, superam abordagens lineares tradicionais" | Afirmação **retirada**. Em seu lugar, cita-se a revisão de Tsang et al. (2022), que aponta o predomínio de técnicas tradicionais de ML em estudos de mHealth para asma e alerta que a maioria dos algoritmos foi desenvolvida em bases pequenas e sem validação externa. |
| Tabela 2 | Linha "Alotaibi (2020)" | Substituída por "Tsang (2022)". |

Observação: a afirmação retirada também não era sustentada pelos nossos próprios resultados. Na Tabela 3, a Regressão Logística teve a maior AUC no conjunto de teste (0,933).

### Patel et al. (2021)

> Patel, S. et al. (2021). Bridging the gap: patient-generated health data and digital health ecosystems. *npj Digital Medicine*, 4(1):112.

Nenhum dos artigos com autor Patel publicados na *npj Digital Medicine* em 2021 trata desse tema. A referência foi **removida**.

| Onde aparecia | Afirmação | Correção |
|---|---|---|
| Seção 1 (Introdução) | O "vazio assistencial" entre consultas | Citação retirada. O trecho passa a ser argumento dos próprios autores. |
| Seção 2.1 | PGHD capta o cotidiano do paciente de forma longitudinal | Citação retirada. O trecho permanece apoiado apenas em Demiris et al. (2019). |
| Seção 3, 2º parágrafo | A maior barreira para a IA em saúde móvel é a necessidade de alta sensibilidade com baixa complexidade estrutural, viabilizando execução local | A afirmação deixa de ser atribuída a terceiros e passa a ser **posição dos autores**. Para o tema de integração de PGHD, cita-se Genes et al. (2018), relato de caso sobre a integração de dados de um aplicativo de asma ao prontuário eletrônico. |
| Seção 4.2.1 | Base teórica da coleta de PGHD ("Patel et al. (2021) e Demiris et al. (2019)") | Passa a citar apenas Demiris et al. (2019). |
| Tabela 2 | Linha "Patel (2021)" | Substituída por "Genes (2018)". |

---

## 2. Referências descritas de forma errada

### Merchant et al. (2016)

O trabalho correto é um ensaio clínico randomizado com a plataforma Propeller Health, publicado no *Journal of Allergy and Clinical Immunology: In Practice*. Ele não trata de índice de qualidade do ar (AQI).

**Seção 3, texto publicado:**
> […] integraram sensores acoplados a inaladores de resgate para capturar passivamente o uso da medicação junto a dados de geolocalização, correlacionando com sucesso as flutuações do índice de qualidade do ar (AQI) como preditores eficientes de exacerbações urbanas.

**Texto corrigido:**
> […] acoplaram sensores a inaladores de resgate para monitorar em tempo real o uso de medicação de alívio (SABA), em um ensaio clínico randomizado no qual esse uso caiu mais entre os pacientes que recebiam retorno do sistema do que no grupo de controle.

**Seção 2.1:** a frase "Essa fusão de dados provê o arcabouço informacional necessário para treinar algoritmos preditivos supervisionados" citava Merchant et al. (2016). Passa a citar Tsang et al. (2022).

**Tabela 2:** "Correlação Espacial / Sensores + IoT / Resgate e AQI / Mapeamento de gatilhos" passa a ser "Ensaio Clínico Randomizado / Sensores em Inaladores / Uso de SABA / Monitoramento de medicação".

O papel do AQI e da poluição como gatilhos da asma continua sustentado por Guarnieri e Balmes (2014).

### Bousquet et al. (2017)

O trabalho correto é o estudo piloto MASK-rhinitis, publicado na *Allergy*, e não "MASK-asthma" no *Journal of Allergy and Clinical Immunology*.

**Seção 3, texto publicado:**
> Bousquet et al. 2017 estruturou a iniciativa europeia MASK-asthma, demonstrando que o uso de aplicativos móveis para o autorrelato diário de sintomas eleva a adesão do paciente e fornece um panorama longitudinal confiável da doença […]

**Texto corrigido:**
> Em uma condição associada à asma, a rinite alérgica, Bousquet et al. (2017) mostraram, no estudo piloto MASK-rhinitis, que um questionário simples respondido em aplicativo móvel permite distinguir grupos de usuários conforme os sintomas relatados.

**Tabela 2:** o foco principal "Adesão ao tratamento" passa a ser "Perfis por sintomas autorrelatados". A técnica passa a ser "Estudo piloto", e as variáveis, "Sintomas de rinite".

---

## 3. Dados bibliográficos corrigidos

| Referência | Como foi publicado | Correto |
|---|---|---|
| Altman e Bland | 2000, *BMJ* 321(7258):430 | **1994**, *BMJ* **308(6943):1552**, *Diagnostic tests 1: Sensitivity and specificity*. O artigo publicado citava *Diagnostic tests 2: Predictive values*, da mesma série, que não trata de sensibilidade. A citação no texto (Seções 2.3 e 4.2.4) também muda de 2000 para 1994. |
| Bousquet et al. | 2017, *J Allergy Clin Immunol* 140(5):1245–1249, "MASK-asthma" | 2017, ***Allergy* 72(6):857–865**, estudo MASK-rhinitis |
| Carvalho-Pinto et al. | **R. P.** Carvalho-Pinto, **2022**, *J Bras Pneumol* **48(1)**:e20210273 | **R. M.** Carvalho-Pinto, **2021**, *J Bras Pneumol* **47(6)**:e20210273 |
| Demiris et al. | 2019, *Methods Inf Med* 58(S 01):e1–e2 | 2019, ***Nursing Outlook* 67(4):311–330** |
| Guarnieri e Balmes | 2014, *The Lancet* 383(**9918**):**724–734** | 2014, *The Lancet* 383(**9928**):**1581–1592** |
| Merchant et al. | 2016, *JMIR mHealth uHealth* 4(2):e40 | 2016, ***J Allergy Clin Immunol Pract* 4(3):455–463** |

---

## 4. Referências novas

Três referências foram incluídas e conferidas pelo DOI:

- **Tsang et al. (2022)**: revisão clínica sobre ML aplicado a dados de mHealth no manejo da asma. Substitui Alotaibi et al. (2020) na Seção 3 e Merchant et al. (2016) na Seção 2.1.
- **Genes et al. (2018)**: relato de caso sobre a integração de PGHD de um aplicativo de asma ao prontuário eletrônico. Substitui Patel et al. (2021) na Seção 3.
- **El Kharoua (2024)**: base de dados usada no experimento (*Asthma Disease Dataset*), que o artigo publicado mencionava sem referenciar.

Demiris et al. (2019) já estava no artigo e passa a ser a única fonte para PGHD nas Seções 2.1 e 4.2.1.

---

## 5. Lista de referências corrigida

Afilaxy (2025). Afilaxy: A rede social de quem tem asma. https://afilaxy.com/. Acesso em: 23 ago. 2026.

Altman, D. G. and Bland, J. M. (1994). Diagnostic tests 1: Sensitivity and specificity. *BMJ*, 308(6943):1552. doi:10.1136/bmj.308.6943.1552

Bousquet, J. et al. (2017). Pilot study of mobile phone technology in allergic rhinitis in European countries: the MASK-rhinitis study. *Allergy*, 72(6):857–865. doi:10.1111/all.13125

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1):5–32. doi:10.1023/A:1010933404324

Carvalho-Pinto, R. M. et al. (2021). Recomendações para o manejo da asma grave da Sociedade Brasileira de Pneumologia e Tisiologia – 2021. *Jornal Brasileiro de Pneumologia*, 47(6):e20210273. doi:10.36416/1806-3756/e20210273

Demiris, G., Iribarren, S. J., Sward, K., Lee, S., and Yang, R. (2019). Patient generated health data use in clinical practice: A systematic review. *Nursing Outlook*, 67(4):311–330. doi:10.1016/j.outlook.2019.04.005

El Kharoua, R. (2024). Asthma Disease Dataset. Kaggle. doi:10.34740/KAGGLE/DSV/8669080. Acesso em: 13 dez. 2026.

Genes, N., Violante, S., Cetrangol, C., Rogers, L., Schadt, E. E., and Chan, Y.-F. Y. (2018). From smartphone to EHR: a case report on integrating patient-generated health data. *npj Digital Medicine*, 1:23. doi:10.1038/s41746-018-0030-8

Global Initiative for Asthma (2024). *Global Strategy for Asthma Management and Prevention*. GINA. Disponível em: https://www.ginasthma.org. Acesso em: 17 jun. 2026.

Guarnieri, M. and Balmes, J. R. (2014). Outdoor air pollution and asthma. *The Lancet*, 383(9928):1581–1592. doi:10.1016/S0140-6736(14)60617-6

Hastie, T., Tibshirani, R., and Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. Springer, New York, 2nd edition.

James, G., Witten, D., Hastie, T., and Tibshirani, R. (2021). *An Introduction to Statistical Learning: with Applications in R*. Springer, New York, 2nd edition.

Merchant, R. K., Inamdar, R., and Quade, R. C. (2016). Effectiveness of population health management using the Propeller Health asthma platform: a randomized clinical trial. *The Journal of Allergy and Clinical Immunology: In Practice*, 4(3):455–463. doi:10.1016/j.jaip.2015.11.022

Tsang, K. C. H., Pinnock, H., Wilson, A. M., and Shah, S. A. (2022). Application of machine learning algorithms for asthma management with mHealth: A clinical review. *Journal of Asthma and Allergy*, 15:855–873. doi:10.2147/JAA.S285742
