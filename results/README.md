# Catálogo de resultados

## Qual conjunto usar

| Diretório | Escopo | Principais arquivos |
|---|---|---|
| [combined](combined) | Oito bases, memória online, parâmetros escolhidos na validação | [Ganhos](combined/gains.csv) · [Controles e ganhos](combined/paired_tests.csv) · [Por base](combined/by_dataset.csv) |
| [expanded](expanded) | 1.971 participantes em quatro bases fisiológicas | [Coortes](expanded/cohorts) · [Testes](expanded/paired_tests.csv) · [Variabilidade](expanded/variability/README.md) |
| [long-series](long-series) | 8.192 séries de teste em quatro bases diárias | [Coortes](long-series/cohorts.csv) · [Testes](long-series/paired_tests.csv) · [Top-K](long-series/top-k/summary.csv) |
| [statistical-tests](statistical-tests) | Primeiras amostras, experimentos sintéticos e controles históricos | [Testes originais](statistical-tests/all_tests.csv) |

As pastas anteriores à ampliação continuam disponíveis para auditoria. A amostra original de 85 participantes já faz parte dos 1.971. Em `expanded`, use `test_cohort=expanded` para a coorte completa. `new_only` contém apenas os participantes adicionados.

## Dicionário dos CSVs conjuntos

| Campo | Significado |
|---|---|
| `study` | `architecture-ablation` usa fidelidade ideal. `ibm-noise` usa Pauli Z com ruído e amostragem. |
| `scope`, `units` | Base individual ou `real` para as oito bases. Número de participantes ou séries. |
| `method`, `reference` | Representação avaliada e comparador. `none` é o previsor sem correção. `gru_rbf` e `window_rbf` recuperam resíduos por RBF sobre o estado da GRU e a janela observada. |
| `mean_reference`, `mean_method` | NRMSE médio do comparador e da correção. Menor é melhor. |
| `effect`, `ci95_lower`, `ci95_upper` | Diferença absoluta de NRMSE, referência menos método, e IC de 95%. |
| `gain_pct`, `gain_pct_ci95_*` | Redução percentual do NRMSE médio e limites do intervalo percentual. |
| `macro_pct`, `macro_pct_ci95_*` | Média das reduções percentuais de cada base e respectivos limites. |
| `p_raw`, `p_holm` | Teste bilateral por unidade antes e depois do ajuste de Holm. |
| `dataset_effect_p_holm`, `dataset_gain_pct_p_holm` | Testes exatos com oito unidades, usando diferenças absolutas ou percentuais por base. |
| `datasets_improved` | Quantidade de bases com redução estritamente positiva. |

Os limites percentuais e os testes por base como unidade aparecem nos CSVs conjuntos. Em [unit_scores.csv.gz](combined/unit_scores.csv.gz), cada linha contém as médias das nove combinações de seed e horizonte de um modelo para um participante ou série. A chave é `dataset, subject, model`. `subject` é um índice local da base. As colunas `none`, `architecture-ablation`, `ibm-noise`, `gru_rbf` e `window_rbf` guardam NRMSE.

## Selecionar um experimento

Dentro de `expanded/` ou `long-series/`, cada estudo tem subpastas por dataset. `summary.csv` contém as métricas agregadas, `selected.csv` registra a seleção em validação e `run.json` documenta o protocolo. A varredura de K reúne as médias em `top-k/summary.csv`.

- **architecture-ablation** compara codificação, dinâmica e controles clássicos.
- **similarity-ablation** compara fidelidade, valores esperados e estados ocultos clássicos.
- **qrc-coherence** separa memória, entrada e coerência.
- **deepseek-indexer** avalia um indexador treinável para a busca.
- **ibm-noise** separa ruído e número de medições. Para isolar o ruído em Pauli Z, filtre `family=device_noise`, `settings=matched`, `method=ibm_shots`, `reference=ideal_shots` e `metric=nrmse` nos testes de cada grupo de quatro bases.
- **top-k** varia K em 8, 16, 32, 64 e 128.
- **hardware-pilot** mede no IBM Kingston as chaves Pauli Z de quatro séries diárias com 512 shots.
- **hardware-128** repete a comparação no Kingston com 128 shots em uma série de cada uma das oito bases.

Os sinais originais e os arquivos extensos por seed, horizonte e vizinho das coortes ampliadas são gerados localmente. O [guia de reprodução](../docs/reproduction.md) explica quais análises podem ser executadas a partir deste repositório.
