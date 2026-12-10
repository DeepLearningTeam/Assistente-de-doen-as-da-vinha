# Protocolo experimental: P2 · Tema F — Assistente da Vinha

**Aprendizagem Profunda Aplicada · TP2 · Grupo 2**

## 1. Problema e objetivo

Identificar hipóteses numa folha de videira e responder a perguntas de viticultura. A avaliação mede a qualidade da classificação, o suporte documental das afirmações e a capacidade de recusar pedidos sem evidência.

## 2. Hipóteses

- **H1** · O RAG aumenta a percentagem de afirmações suportadas face ao LLM sem RAG, com IC da diferença emparelhada por pergunta (bootstrap) a excluir 0.
- **H2** · Com a política de recusa, ≥ 80% das perguntas sem resposta nos documentos indexados são recusadas e ≤ 10% das perguntas com resposta são recusadas indevidamente.
- **H3** · O VLM zero-shot obtém um Macro-F1 inferior ao da CNN afinada.
- **H4** · A consistência entre repetições é maior com RAG do que sem RAG (hipótese exploratória).

## 3. Unidade de agrupamento e divisão

- **Imagens.** FieldVitis v2, CC BY 4.0, com 158 saudáveis, 200 esca, 158 mancha-das-folhas e 39 podridão-negra, acrescido de 160 imagens `Outro`, com fontes em `estudo/dados/originais/cnn/outro_fontes.csv`. A seed 1 tem 454 imagens de treino, 98 de validação, 99 de teste e 64 de holdout, com seed de reserva 2026. As 555 imagens originais mantêm as suas divisões: 352/76/77 e 50 reservadas. O manifesto ativo `estudo/dados/splits.json` adapta as divisões recebidas sem novo sorteio; o ficheiro original das seeds 0/1/2 é `data/originais/cnn/splits.json`. A unidade disponível é a imagem. A preparação verifica duplicados exatos e sobreposições; estas verificações não demonstram separação por videira/local nem ausência de quase duplicados. [FieldVitis v2](https://doi.org/10.5281/zenodo.17307846)
- **Documentos.** `data/corpus.csv` conserva o título, a entidade, a data, o URL, a licença e o SHA-256. Indexam-se os 14 documentos marcados com `sim`. D07 fica excluído da indexação. D10–D12 e D14 ficam reservados para avaliar a recusa. D14 fornece as referências das seis perguntas de recusa de sintomas e tratamento.
- **Perguntas.** 20 de validação e 20 de teste, com 15 respondíveis e cinco de recusa em cada conjunto. As referências, páginas e ações esperadas exigem revisão humana, incluindo a confirmação de que não existe evidência equivalente no índice para as perguntas de recusa. Em 23/11/2026, antes de qualquer execução no teste, Q032, Q033, Q034, Q037, Q038 e Q040 foram substituídas por três perguntas de sintomas e três de tratamento ou controlo, com referências em D14, mantendo IDs, splits e ações esperadas. As perguntas substituídas eram de regulamentação, e nove das dez recusas desse tipo eram decididas pela regra estática de atos ausentes, entretanto retirada.

## 4. Métricas e anotação

Na avaliação textual, a métrica principal é a fidelidade. Na classificação de imagens, é o Macro-F1, que dá o mesmo peso às quatro classes de folhas.

| Medida | Cálculo |
|---|---|
| Fidelidade | Afirmações com suporte integral a dividir por todas as afirmações anotadas (`S`, `N`, `parcial`). A cobertura inclui todas as afirmações a rever, contando as divisões manuais e excluindo a nota visual automática. |
| Visão | Principal (H3): Macro-F1 e recall por classe nas quatro classes de folhas. Complementares: acurácia, cobertura, precisão e F1 por classe, matriz de confusão e ECE com dez intervalos entre previsões aceites de folhas que têm confiança. Numa folha, `incerta`, `rejeitada` e `erro_formato` contam como falha para a classe real. A precisão de uma classe nunca prevista fica indefinida. Na CNN, log loss e ROC AUC um-contra-o-resto (média macro) sobre as cinco saídas softmax e todas as imagens; não se aplicam ao VLM, que não produz probabilidades por classe. |
| Rejeição de imagens | Proporção de imagens `Outro` com estado `rejeitada` e, em separado, de folhas rejeitadas (falsa rejeição). `incerta` não conta como rejeição. |
| Correção da resposta | Proporção de respostas anotadas marcadas como corretas e completas face à referência. A cobertura inclui todas as respostas geradas, uma vez por resposta. Recusas e erros são contabilizados em separado. |
| Recall de página@5 | Presença do documento e da página física de referência entre as cinco passagens antes do limiar. Inclui pesquisas com resultado registado, mesmo vazio ou seguido de erro de formato. A cobertura refere-se a todas as tentativas RAG com resposta esperada. |
| Recall de passagem-fonte@5 | Presença de uma passagem com evidência validada por humanos entre as cinco recuperadas antes do limiar, admitindo alternativas equivalentes validadas. Exige pesquisa registada e referência validada. A cobertura refere-se a todas as tentativas RAG com resposta esperada. |
| Recusa | Taxa nas perguntas sem suporte e, em separado, nas respondíveis. |
| Consistência | Compara pares de repetições da mesma pergunta, modo e temperatura, excluindo `erro_formato`. A ação compara os estados. A classe compara a identificação anotada no texto em ambas (`classe_resposta`, excluindo `sem_classe` e `indeterminada`). As fontes comparam os conjuntos de documento e página apenas quando ambas as respostas RAG têm fontes. A cobertura de anotação de classe inclui todas as respostas geradas, mesmo quando uma pergunta continua inteiramente por anotar. Publica-se também a proporção de pares RAG elegíveis para a comparação de fontes. |
| Doença na resposta | Nos pedidos de identificação por fotografia, compara a classe anotada no texto gerado com a classe verdadeira, uma vez por resposta, nas quatro classes de folhas. A marcação do pedido é comum a todos os modos para o mesmo par fotografia/pergunta. Recusas, rejeições e ausência explícita de identificação contam como erros. Anotações pendentes e imagens sem referência ficam fora do denominador. Resume-se por modo e split, com cobertura. |
| Latência | Tempo de processamento por item. Em `imagem`, inclui a abertura da fotografia. Em `respostas-imagem`, a fotografia é aberta uma vez antes da medição por modo. Quando a CNN aceita uma imagem, o tempo por item inclui o Grad-CAM e a codificação JPEG do mapa. A latência de classificação da CNN vai da entrada em `prever` até à decisão, antes do mapa. Inclui carregamento ou reutilização do modelo, pré-processamento e inferência. Publicam-se as duas médias quando disponíveis. |

Dois anotadores fazem a revisão independente de cada resposta, um por folha, e resolvem as divergências numa folha de consenso. Quem escreveu uma pergunta fica fora da sua verificação de fidelidade. Calcula-se o kappa de Cohen nas afirmações avaliadas por ambos os anotadores, em respostas de texto e com fotografia.

## 5. Arquitetura e condições

```mermaid
flowchart TD
    A["Pergunta e fotografia opcional"] --> B{"Modo selecionado"}
    B --> C["Qwen3 e CNN quando aplicável"]
    B --> D["Qwen2.5-VL"]
    C --> E{"RAG ativo"}
    D --> E
    E -->|Sim| F["BGE-M3 + BM25 + Qdrant + reranker"]
    E -->|Não| G["Geração direta"]
    F --> H["Geração com evidência"]
    G --> I["Conversa"]
    H --> I
```

| Condição | Gerador | Análise da fotografia | Recuperação |
|---|---|---|---|
| `llm_cnn` | Qwen3 | CNN | Não |
| `llm_rag_sem_limiar` | Qwen3 | CNN | RAG sem corte do reranker |
| `llm_cnn_rag` | Qwen3 | CNN | RAG com corte do reranker |
| `vlm` | Qwen2.5-VL | VLM | Não |
| `vlm_rag` | Qwen2.5-VL | VLM | RAG com corte do reranker |

As cinco condições aceitam perguntas textuais e fotografias. A análise visual é aplicada a cada fotografia enviada ou reutilizada. Sem fotografia, um turno dentro de um caso visual reutiliza a hipótese do último turno desse caso no mesmo modo; uma nova fotografia inicia outro caso. A hipótese automática é apresentada em separado. A condição `llm_rag_sem_limiar` é experimental e não aparece na interface. Pode recusar quando não recupera passagens ou a geração falha.

A comparação textual principal utiliza as três condições LLM com as mesmas perguntas, sem fotografia e com histórico vazio por item. Os dois modos VLM também podem ser avaliados nas mesmas perguntas. `avaliar imagem` compara classificação CNN/VLM no mesmo split. `avaliar respostas-imagem` compara, por predefinição, as respostas dos quatro modos à mesma pergunta e fotografia, com o mesmo hash e sem histórico; `--condicoes` permite selecionar um subconjunto.

Todos os modos partilham um único prompt de sistema em português de Portugal, e o esquema e limite de resposta da secção 7. O sistema permite conhecimento próprio quando não existem passagens e exige evidência documental quando são fornecidas.

Com fotografia, o LLM recebe a mesma hipótese e probabilidades da CNN com e sem RAG, sem fotografia nem sinais observados, pelo que apresenta eventuais sintomas como sinais gerais a confirmar. Cada modo VLM analisa a mesma fotografia numa chamada própria com o mesmo procedimento. A aplicação e o avaliador codificam os novos anexos para o VLM a partir da fotografia original. A geração final recebe a fotografia e a hipótese, o estado e a descrição resultantes dessa chamada. As diferenças de configuração dentro de cada par ficam na recuperação, citações e recusa.

A reparação da resposta preserva o sistema comum, com instruções adicionais numa mensagem de contexto. A observação visual do VLM mantém parâmetros próprios. A comparação CNN/LLM com VLM envolve modelos e representações visuais diferentes.

### Perguntas e recusa

O modelo recebe o enunciado. A referência, a página e a ação esperada nunca são usadas para formular o prompt nem para escolher a consulta. A aplicação mantém o histórico ao mudar de modo; para ensaios manuais é obrigatório começar uma conversa nova por condição e voltar a selecionar o modo (Nova conversa repõe LLM + CNN + RAG). Uma resposta com RAG no histórico pode informar uma condição sem RAG. As referências ficam apenas no registo da avaliação.

A consulta RAG é a pergunta escrita, sem reescrita pelo modelo. Com fotografia no turno, acrescenta-se o nome da hipótese. Nas conversas, uma etapa de âmbito com o Qwen3, em todos os modos, devolve campos fechados (tipo de mensagem, continuação da anterior, referência à fotografia, vários pedidos, correção da hipótese). O âmbito nunca decide a recusa. Só atua com histórico: junta à consulta a hipótese do caso ou a pergunta anterior, por concatenação feita pelo código, e decide se o histórico, até seis turnos e só com as perguntas anteriores, segue para a geração. Sem histórico, como nas perguntas de avaliação, só é chamado depois de uma recusa, para escolher o texto que a acompanha. Se o âmbito falhar, a mensagem segue como pergunta autónoma. Uma correção da hipótese só é aceite num caso visual e se o nome indicado constar da mensagem; não é pesquisada e passa a ser a identificação do caso. O RAG recupera até 10 candidatos por BGE-M3 normalizado e BM25 em português, funde por RRF no Qdrant e reordena por cross-encoder BGE-reranker-v2-m3 (máximo de 512 tokens por par). Conserva cinco passagens para o Recall@5. Na condição reforçada, o corte decide se se responde: recusa quando nenhuma das cinco atinge 0,80 no reranker; caso contrário, a geração recebe as mesmas cinco passagens que a condição sem corte. As duas condições diferem só na política de recusa. O corte é aplicado uma vez. A coluna `indexar` do corpus define os documentos elegíveis para a indexação e a pesquisa. A avaliação inspeciona a coleção e recusa payloads inválidos e documentos fora dessa seleção. A geração sintetiza os factos pertinentes ao pedido. Se a evidência não chegar, a resposta é uma recusa. Para cada afirmação documental, o programa valida os identificadores e apresenta as citações com documento, página física do PDF e data. Cada passagem citada tem o seu cartão, mesmo quando várias passagens pertencem à mesma página. A fidelidade é avaliada por pessoas; não há verificação automática das afirmações.

A recusa reforçada é apenas o corte do reranker. Há também recusa quando a geração devolve uma lista vazia ou falha o formato depois de uma reparação. As taxas de recusa são discriminadas pelo motivo e pelo tipo de pergunta, mantendo o denominador de todas as perguntas relevantes. A auditoria estática (`estudo.avaliar dados`) encontra menções a atos ausentes em quatro perguntas de recusa; o sistema não usa essa informação, e estas perguntas dependem do corte como as restantes. Novas perguntas de recusa exigem validação humana antes de integrar a avaliação.

## 6. Repetições e seeds

Texto com três repetições a temperatura 0 e três a 0,7 por condição e por pergunta. Seeds de geração 42, 43 e 44. A observação visual corre a temperatura 0. Visão usa apenas a divisão correspondente ao treino da CNN seed 1. A seed de geração VLM é 42, distinta da seed de treino e da seed de amostragem do holdout (2026).

## 7. Configuração e seleção de modelo

Ajustar prompts, tamanho dos chunks, número de passagens, limiares e outras escolhas apenas na validação.

| Parâmetro | Condição efetiva |
|---|---|
| LLM / VLM | `qwen3:1.7b-q4_K_M` / `qwen2.5vl:3b-q4_K_M`, Ollama local, LangChain |
| Embeddings | `BAAI/bge-m3`, SentenceTransformers, normalizados, 1024 dimensões |
| Pesquisa | Qdrant, `vetor_denso` Cosine + `bm25` com IDF, BM25 português, RRF, 10 candidatos |
| Reordenação | `BAAI/bge-reranker-v2-m3`, pares até 512 tokens, cinco resultados |
| Corte reforçado | Recusa se nenhuma passagem tiver score do reranker >= 0,80; com resposta, a geração recebe as cinco passagens; sem corte na ablação |
| Ingestão | Markdown por página, cabeçalhos, chunks 1200, sobreposição 200, mínimo 50 carateres; OCR registado |
| Contexto de geração | 8192 tokens; até seis turnos na aplicação, zero nos ensaios |
| Limite de geração | 1500 tokens por tentativa em todos os modos, com ou sem fotografia, incluindo a reparação da resposta |
| Formato de geração | JSON com até oito afirmações em `resposta`, cada uma com `texto` de até 360 carateres e `passagens` com até dez números. O prompt pede um facto curto por item. Em RAG, `passagens` contém os números das passagens citadas. Sem RAG, usa-se `[0]`. Uma lista vazia em `resposta` indica recusa. A resposta final reúne afirmações de texto idêntico e conserva as citações de todas as ocorrências. |
| Etapas auxiliares | Análise visual do VLM, 360 tokens a temperatura 0. |

Os YAML são a referência dos parâmetros. A CNN é ResNet50, seed 1, entrada NHWC float32 `(1,224,224,3)`, EXIF/RGB/redimensionamento bilinear com padding preto e `preprocess_input` ResNet50 (BGR e médias ImageNet, sem dividir por 255). A saída já é softmax; Black_rot, Esca, Healthy, Leaf_blight, Outro são mapeados para black_rot, esca, saudavel, leaf_blight, outro, nesta ordem. Leaf_blight mantém o nome mancha-das-folhas, sem o equiparar a míldio. A regra fornecida rejeita `Outro` ou confiança máxima inferior a 0,58, antes da recuperação e geração da resposta. Quando aceita, a hipótese e as cinco probabilidades chegam ao LLM; `ok` não confirma um diagnóstico. Com uma hipótese aceite pela CNN ou pelo VLM, a consulta RAG é o pedido seguido do nome da hipótese. Cada classe tem um nome em português com contexto, presente no corpus: Esca (doença do lenho da videira), Mancha-das-folhas (leaf blight) e Podridão-negra (black rot). A descrição do VLM segue para a geração e não entra na consulta.

### Decisões tomadas na validação e no piloto

Registadas antes da execução do teste, a partir de ensaios com uma repetição a temperatura 0 e sem anotação humana.

- **Pesquisa com a pergunta escrita.** Retirou-se a reescrita da pergunta pela etapa de âmbito e os pedidos de fotografia antes da pesquisa. Nas execuções de comparação, a versão anterior pediu fotografia a perguntas só de texto (1 a 3 das 20 de validação) e tornava a consulta dependente de uma geração.
- **Sem verificação automática das afirmações.** O verificador com o próprio modelo aceitou as 45 respostas que avaliou nas execuções de comparação. A recusa reforçada passa a ser só o corte do reranker.
- **Sem regra para atos numerados.** A regra recusava sem pesquisar quando o edital, despacho ou circular pedido não constava dos títulos indexados. Nas execuções de comparação, produziu as duas únicas recusas corretas, sem medir o mecanismo geral.
- **Corte do reranker em 0,80.** Com a consulta igual à pergunta, a melhor pontuação foi de 0,147 a 0,812 nas cinco perguntas de recusa da validação e de 0,656 a 0,998 nas 15 respondíveis. O corte de 0,607 recusava 1/5. Com o corte de 0,80, a execução de validação em `llm_cnn_rag` teve 4/5 recusas corretas e 2/15 recusas indevidas: a Q007 pelo corte (0,656) e a Q005 por geração vazia, apesar de uma passagem com 0,954. A Q032 (0,812) passou o corte. Não se ajustou o corte para a Q005, porque a recusa não resulta da pesquisa. Preferiu-se um valor redondo ao intervalo ótimo nestas 20 perguntas (0,813 a 0,817).
- **O corte decide a recusa; a geração recebe as cinco passagens.** Quando a geração recebia só as passagens acima do corte, as gerações vazias em perguntas respondíveis surgiram só com uma passagem (8 de 49 itens; 0 de 86 com duas ou mais), em três perguntas (Q005, Q008, Q003). Com a geração a receber as cinco passagens, na validação com 3 repetições a temperatura 0 e 0,7, as recusas corretas mantiveram-se (4/5 por repetição) e as recusas indevidas desceram para a Q007, pelo corte, e a Q005, por geração vazia em 2 de 6 corridas. A condição sem corte também recusou a Q005 em 2 de 6 corridas, pelo que essa falha é do modelo e não da quantidade de passagens.
- **Âmbito reduzido e fora da decisão de recusa.** O âmbito passou a campos fechados, sem texto livre nem exemplos retirados das perguntas do estudo, e só muda o texto da recusa, as junções da consulta nas conversas e a entrada do histórico na geração. Sem histórico, só é chamado depois de uma recusa: chamado antes da geração, alterou a saída seguinte do mesmo modelo no Ollama em 35 de 60 itens da validação, com prompts de geração idênticos. Com a chamada depois da recusa, 59 das 60 saídas coincidiram com as da versão sem âmbito e as recusas foram as mesmas (4/5 corretas, 2/15 indevidas em `llm_cnn_rag`). Usa o Qwen3 em todos os modos, para que a diferença entre CNN e VLM fique na parte visual.
- **Histórico só com as perguntas anteriores.** Com as respostas anteriores na geração, o modelo copiou factos de um turno sobre o míldio para uma resposta sobre a esca, citando uma fonte que não os contém (3 de 3 repetições). Só com as perguntas, e só num seguimento, não houve cópia (0 de 3).
- **Nome da classe esca na consulta visual.** Decidido no piloto de conversas. A pontuação depende só da pergunta e da hipótese, não da fotografia. Era a única classe sem contexto: «leaf blight» não ocorre no corpus, que usa «mancha-das-folhas», e o rótulo de black rot já incluía «podridão-negra». Nas quatro perguntas do piloto, o nome «Esca» isolado obteve 0,23 a 0,29. Acrescentar «na videira» a todas as hipóteses deu 0,53 a 0,96, com a primeira pergunta abaixo do corte e no documento da mancha-das-folhas (D15). O rótulo «Esca (doença do lenho da videira)», sem sufixo, deu 0,86 a 0,98, sempre com D02 no topo. Sem sufixo, black rot ficou entre 0,96 e 0,98 e mancha-das-folhas entre 0,85 e 0,94, todos acima do corte. A medição usou as mesmas perguntas que motivaram a escolha; por isso é otimista.
- **Correções de registo antes do teste.** O `splits.json` registava como hash do checkpoint o hash de uma imagem (`Outro/flor_00991.jpg`), por reutilização de uma variável em `preparar_cnn`. Foi regenerado com o hash da CNN v2, sem alterar imagens nem partições. Um stream vazio do Ollama passa a ser registado como `erro_formato` em vez de interromper a execução.
- **VLM sem penalização de repetição.** Na validação, 38 de 98 imagens (esca e saudáveis) deram `erro_formato`: o modelo entra num ciclo a repetir um token e o Ollama aborta. Não se alterou a descodificação. Estas imagens contam como falha.

## 8. Análises previstas

O bootstrap usa 1 000 amostras com IC de 95%, por pergunta ou imagem, mantendo juntas as repetições da mesma unidade. Na classificação, a reamostragem é estratificada pela classe verdadeira, preservando a contagem de cada classe. Quando os IDs coincidem, a CNN e o VLM usam os mesmos sorteios de imagens.

O ensaio complementar de conversas compara LLM + CNN + RAG e VLM + RAG nos mesmos pares de perguntas por fotografia. Cada repetição começa sem histórico e usa a primeira resposta no seguimento. O resumo estima a acurácia da doença no primeiro turno, a correção no segundo e a estabilidade entre repetições. A diferença entre modos usa bootstrap emparelhado por fotografia. O piloto serve de ensaio funcional e a comparação final usa casos reservados definidos antes da execução. No piloto, P01 e P03 são fotografias da validação; P02, P04 e P05 pertencem ao treino da CNN (seed 1), pelo que a identificação da CNN nesses casos não é interpretável.

As métricas só abrangem os itens executados ou anotados indicados nas tabelas. O catálogo de alucinações regista afirmação, fonte real, tipo de erro, correção e efeito observado.

## 9. Conjunto de teste e registo

Antes de executar o teste, fechar e versionar este protocolo e as configurações. Executar o teste uma vez por condição com os parâmetros fixados e preservar os JSON.

`estudo.preparar_cnn` adapta as partições originais e `estudo.avaliar imagem` verifica a sua correspondência e o hash do checkpoint. A avaliação de imagens inclui `Outro`: `--split teste` seleciona 99 imagens (77 folhas e 22 `Outro`) e `--split holdout` 64 (50 e 14). As métricas principais usam só as folhas; `Outro` entra apenas na rejeição. `--limite` é exclusivo da validação.

O teste interno já foi observado durante o desenvolvimento da CNN. Contém seis casos de black rot; o holdout contém quatro. O holdout mantém-se separado da afinação, sem novas divisões para alterar esta composição.

Cada item guarda estado, parâmetros, latência e, quando aplicável, passagens recuperadas antes do corte, prompts e resposta. O manifesto inclui nome/contagem/documentos/hash dos payloads da coleção, incluindo documentos em falta. O hash dos payloads não certifica os vetores nem impede alterações concorrentes; a coleção deve ser congelada durante os ensaios. As revisões de pesos do Hugging Face da coleção original precisam de confirmação nos registos de construção; conservam-se os identificadores da implementação original. O manifesto regista versões dos dados e pesos por hash e o commit se o projeto estiver em Git. Uma falha de formato é registada separadamente.

### Limitações conhecidas

- **Falhas do VLM dependentes da ordem.** A mesma imagem pode falhar dentro de uma sequência e não isoladamente, porque o Ollama reaproveita a cache do prompt anterior; com temperatura 0, isso decide se o modelo entra no ciclo. O número de `erro_formato` no holdout pode variar se a execução for repetida.
- **Sensibilidade do VLM ao prompt.** Em ensaios com 18 imagens de validação, mudar a ordem das classes ou usar nomes em português mudou a classe escolhida por omissão (esca, saudável ou mancha-das-folhas), com 3 a 8 acertos em 18. O prompt não foi alterado.
- **Qwen3 1.7B em conversa.** Em seguimentos, o modelo pode devolver uma lista vazia apesar de haver evidência recuperada, e o âmbito pode classificar mal a mensagem. Um modelo maior (qwen3:4b) reduziu as gerações vazias, mas manteve-se o 1.7B.

## 10. Critério de sucesso

Responder a H1 e H2 com intervalos de confiança. Se não se observar um aumento de fidelidade com RAG, interpretar o resultado com a análise da recuperação e o catálogo de alucinações.

## 11. Misc

Os comandos e destinos estão no [README do estudo](estudo/README.md). Os registos históricos das integrações estão em [INTEGRACAO_RAG.md](estudo/integracoes/INTEGRACAO_RAG.md) e [INTEGRACAO_CNN.md](estudo/integracoes/INTEGRACAO_CNN.md).
