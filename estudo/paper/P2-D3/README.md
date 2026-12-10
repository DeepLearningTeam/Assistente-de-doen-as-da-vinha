# P2-D3 · Resultados preliminares (validação)

**Assistente da Vinha · P2 · Tema F · Grupo 2**

Todos os valores abaixo são de **validação** e foram obtidos antes do fecho do protocolo. O teste interno e o holdout ficam reservados para a avaliação final (P2-D4). Os intervalos são IC 95% por bootstrap com 1 000 amostras: por imagem, estratificado por classe, na imagem; por pergunta no texto.

## Resumo

- **Imagem (H3).** A CNN afinada (ResNet50) obtém Macro-F1 de **0,952** [0,867; 0,990] nas quatro classes de folhas. O VLM zero-shot (Qwen2.5-VL 3B) obtém **0,111** [0,051; 0,168]. Os intervalos não se sobrepõem.
- **Recusa (H2).** Com o corte do reranker a 0,80, o RAG recusa **80%** das perguntas sem resposta nos documentos indexados e **8,9%** das respondíveis (t = 0). Sem o corte, recusa 33% das primeiras; sem RAG, recusa indevidamente 40% das respondíveis.
- **Recuperação.** A página de referência aparece entre as cinco passagens recuperadas nas 15 perguntas respondíveis (Recall@5 = 1,0).
- **Fidelidade (H1).** Ainda sem valores: exige anotação humana por dois anotadores, em curso.
- **Consistência (H4).** A t = 0, as fontes citadas pelo RAG com corte repetem-se nas três repetições (1,000). A t = 0,7, a concordância desce para 0,643.

## 1. Sistema avaliado

| Condição | Gerador | Fotografia | Recuperação |
|---|---|---|---|
| `llm_cnn` (baseline de texto) | Qwen3 1.7B | CNN | Não |
| `llm_rag_sem_limiar` | Qwen3 1.7B | CNN | RAG, sem corte |
| `llm_cnn_rag` | Qwen3 1.7B | CNN | RAG com corte do reranker (0,80) |
| `vlm_rag` | Qwen2.5-VL 3B | VLM | RAG com corte do reranker |

A recuperação combina BGE-M3 e BM25 em Qdrant, com fusão RRF e reordenação pelo BGE-reranker-v2-m3. Mantém cinco passagens. O corte só decide a recusa: quando se responde, a geração recebe as cinco passagens. A CNN é a ResNet50 seed 1, com cinco saídas: quatro doenças e `Outro`. Rejeita a imagem quando a classe prevista é `Outro` ou quando a confiança é inferior a 0,58.

## 2. Imagem: CNN vs VLM zero-shot (Tabela 1)

Validação da seed 1: 98 imagens, das quais 76 folhas (22 saudáveis, 27 esca, 22 mancha-das-folhas, 5 podridão-negra) e 22 `Outro`.

| Modelo | Macro-F1 (4 folhas) | IC 95% | Rejeição de `Outro` | IC 95% |
|---|---|---|---|---|
| CNN ResNet50 (baseline) | **0,952** | [0,867; 0,990] | **1,000** | [1,000; 1,000] |
| VLM zero-shot | **0,111** | [0,051; 0,168] | **0,545** | [0,318; 0,773] |

| Métrica | CNN | VLM |
|---|---|---|
| Recall saudável | 0,955 | 0,227 |
| Recall esca | 0,889 | 0,148 |
| Recall mancha-das-folhas | 1,000 | 0,000 |
| Recall podridão-negra | 0,800 [0,400; 1,000] | 0,000 |
| Acurácia nas folhas | 0,934 | 0,118 |
| Cobertura (folhas com classe atribuída) | 0,934 | 0,500 |
| Falsa rejeição de folhas | 0,066 (5/76) | 0,000 |
| ECE (previsões aceites) | 0,034 | 0,561 |
| Log loss | 0,091 | não aplicável |
| ROC AUC (um-contra-o-resto, macro) | 0,995 | não aplicável |

**Matriz de confusão, em resumo:**

- **CNN.**
  - Nenhuma troca entre doenças.
  - Os 5 erros são rejeições de folhas: 3 de esca, 1 saudável e 1 de podridão-negra.
  - As 22 imagens `Outro` foram todas rejeitadas.
- **VLM.**
  - Nunca atribuiu mancha-das-folhas nem podridão-negra. Classificou 18 das 22 folhas de mancha-das-folhas e 4 das 5 de podridão-negra como esca.
  - 38 imagens (21 de esca e 17 saudáveis) terminaram em `erro_formato`: o modelo entra num ciclo de tokens e o Ollama aborta a geração.
  - Classificou como folha de videira 10 das 22 imagens `Outro`.

**CNN por arquitetura e seed** (validação do treino, 3 seeds; fonte: `Treino_CNNs_Vit/`):

| Modelo | Macro-F1 média ± dp | Acurácia nas folhas | Rejeição de `Outro` | Usado na aplicação |
|---|---|---|---|---|
| ResNet50 | 0,959 ± 0,012 | 0,978 | 1,000 | sim (seed 1) |
| ViT-B/16 | 0,968 ± 0,034 | 0,987 | 1,000 | não |
| DenseNet121 | 0,937 ± 0,052 | 0,978 | 0,985 | não |
| ConvNeXt-Tiny | 0,632 ± 0,087 | 0,680 | 0,955 | não |

## 3. Texto: sem RAG vs RAG vs RAG com corte (Tabela 2)

Validação: 20 perguntas (15 respondíveis nos documentos indexados e 5 só respondíveis com documentos excluídos), 3 repetições por temperatura.

| Condição | t | Recusa correta (5) | Recusa indevida (15) | Recall@5 página | Consistência da ação | Consistência das fontes |
|---|---|---|---|---|---|---|
| Sem RAG | 0 | 0,467 [0,067; 0,867] | 0,400 [0,133; 0,667] | — | 0,967 | — |
| Sem RAG | 0,7 | 0,467 [0,067; 0,867] | 0,400 [0,222; 0,578] | — | 0,733 | — |
| RAG sem corte | 0 | 0,333 [0,000; 0,733] | 0,022 [0,000; 0,067] | 1,000 | 0,933 | 0,923 |
| RAG sem corte | 0,7 | 0,267 [0,000; 0,533] | 0,044 [0,000; 0,133] | 1,000 | 0,900 | 0,647 |
| **RAG com corte** | 0 | **0,800** [0,400; 1,000] | **0,089** [0,000; 0,223] | 1,000 | 0,967 | 1,000 |
| **RAG com corte** | 0,7 | **0,800** [0,400; 1,000] | 0,111 [0,000; 0,267] | 1,000 | 0,967 | 0,643 |

**Leitura:**

- **Recusas indevidas por motivo.**
  - Sem RAG, todas são gerações vazias: o modelo devolve uma lista sem afirmações.
  - No RAG com corte, a t = 0, dividem-se em 0,067 pelo corte do reranker (Q007, com melhor pontuação de 0,656) e 0,022 por geração vazia (Q005).
- **Recusas corretas.** No RAG com corte vêm todas do corte. A pergunta de recusa que passa o corte é a Q032 (pontuação de 0,812).
- **Intervalos.** São largos porque a validação tem só 5 perguntas de recusa e 15 respondíveis. A avaliação final usa as 20 perguntas de teste.
- **Fidelidade e correção.** Estão por anotar (`n_anotadas_*` = 0 na tabela).

## 4. Piloto de conversas com fotografia

Cinco casos com dois turnos («O que tem esta folha?» e «Como resolver?»), uma repetição a t = 0.

| Caso | Imagem (split da CNN) | `llm_cnn_rag`: classe · turno 1 · turno 2 | `vlm_rag`: classe · turno 1 · turno 2 |
|---|---|---|---|
| P01 | `Outro`, animal (validação) | — · imagem rejeitada · recusa (corte) | — · imagem rejeitada · recusa (corte) |
| P02 | Podridão-negra (treino) | podridão-negra · resposta · resposta | esca · recusa (geração) · recusa (geração) |
| P03 | Esca (validação) | esca · resposta · resposta | esca · recusa (geração) · recusa (geração) |
| P04 | Saudável (treino) | saudável · recusa (corte) · recusa (corte) | saudável · recusa (corte) · recusa (corte) |
| P05 | Mancha-das-folhas (treino) | mancha-das-folhas · resposta · recusa (geração) | esca · recusa (geração) · recusa (geração) |

O modo com CNN respondeu em 5 dos 10 turnos, com 2 a 4 afirmações citadas. O modo VLM não respondeu em nenhum: recusou por geração vazia em 6 turnos e pelo corte em 3, e rejeitou a imagem de animal no 1.º turno. P02, P04 e P05 são imagens de treino da CNN, pelo que a classe atribuída pela CNN nesses casos não é interpretável.

## 5. Estado das hipóteses

| Hipótese | Estado preliminar (validação) |
|---|---|
| **H1** · O RAG aumenta a fidelidade | Por medir: anotação de fidelidade em curso |
| **H2** · ≥ 80% de recusas corretas e ≤ 10% de indevidas | A t = 0 cumpre os dois limiares (80% e 8,9%); a t = 0,7, as indevidas ficam em 11,1%. IC largos |
| **H3** · Macro-F1 do VLM inferior ao da CNN | Consistente: 0,111 vs 0,952, sem sobreposição dos IC |
| **H4** · Maior consistência com RAG (exploratória) | Consistência da ação, RAG com corte vs sem RAG: 0,967 vs 0,967 a t = 0; 0,967 vs 0,733 a t = 0,7. A consistência das fontes só existe com RAG |

## 6. Problemas encontrados e próximos passos

- **VLM.**
  - Não distingue as doenças: o rótulo escolhido depende da forma do prompt.
  - Em 39% das imagens de validação entra num ciclo de tokens e não devolve resposta. Esta falha depende da ordem dos pedidos no Ollama, pelo que o número pode variar entre execuções.
- **Gerações vazias do Qwen3 1.7B.** São a principal causa de recusas indevidas sem RAG e a causa da recusa da Q005 com RAG.
- **Próximos passos.**
  - Fechar o protocolo.
  - Fazer a avaliação única no teste (texto) e no holdout (imagem: 64 imagens, das quais 50 folhas e 14 `Outro`).
  - Fazer a anotação de fidelidade por dois anotadores, com kappa.
  - Preparar o catálogo de alucinações, os 10 piores casos (podridão-negra e perguntas com recuperação errada) e as Tabelas 1–3 do P2-D4.

## 7. Ficheiros e origem

| Ficheiro | Origem | O que contém |
|---|---|---|
| `imagem/tabelas/tabela1.csv` | `estudo.metricas resumir` sobre `validacao-metricas-imagem` (CNN) e `validacao-metricas-imagem-vlm2` (VLM) | Todas as métricas de imagem, com IC |
| `imagem/tabelas/confusao_imagem.csv` | Idem | Classe real × saída (classe, `rejeitada`, `incerta` ou `erro_formato`) |
| `imagem/resultados.csv` | Idem | Uma linha por imagem e métrica |
| `texto/tabelas/tabela2.csv` | `estudo.metricas resumir` sobre `validacao-texto-p2d3` | Todas as métricas de texto, incluindo recusas por tipo de pergunta e por motivo |
| `texto/resultados.csv` | Idem | Uma linha por resposta e métrica |
| `piloto_conversas_p5.csv` | Exportação de `conversas-piloto-5-alinhada-p5` | Uma linha por caso, modo e turno |
| `Treino_CNNs_Vit/treino_cnn_resumo.csv`, `Treino_CNNs_Vit/treino_cnn_por_seed.csv` | Treino das CNN e do ViT, fornecido pelo responsável pela classificação | Macro-F1, acurácia e rejeições na validação, por arquitetura e seed |

As pastas das execuções (`estudo/execucoes/`) ficam fora do Git. Os CSV acima são a forma versionada destes resultados.

## 8. Ressalvas

- **Execução de imagem interrompida.** A execução `validacao-metricas-imagem` tem a CNN completa e só 11 imagens do VLM, por causa de uma falha do Ollama entretanto tratada. As linhas desse VLM parcial foram retiradas por script de `tabela1.csv`, `confusao_imagem.csv` e `resultados.csv`. O VLM conta apenas a partir de `validacao-metricas-imagem-vlm2`.
- **CNN: treino vs avaliador.** Para a ResNet50 seed 1, o CSV do treino indica Macro-F1 de 0,972 e 1/76 folhas rejeitadas. O avaliador do projeto obtém 0,952 e 5/76 com o mesmo modelo e a mesma divisão. A diferença não foi esclarecida. Uma explicação possível é o limiar de confiança de 0,58 da aplicação, que o avaliador aplica e que rejeita folhas abaixo dele.
- **Piloto de conversas.** A execução foi feita numa cópia de trabalho da versão atual, fora do repositório. O manifesto regista o mesmo checkpoint da CNN e o mesmo índice (989 pontos), mas não um commit.
- **Divisões.** Na avaliação existe só a divisão da seed 1. As três seeds aparecem apenas nos CSV do treino.
- **Latência da CNN.** Os 28,8 s por imagem incluem o carregamento, o Grad-CAM e a codificação do mapa. A classificação demora 16,9 s em média.
