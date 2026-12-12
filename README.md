# QResCP · Correção de previsões por recuperação de resíduos

[Resultados](results/combined/gains.csv) · [Gráficos e tabelas](figures/README.md) · [Reprodução](docs/reproduction.md) · [Método e dados](docs/method.md) · [Como colaborar](CONTRIBUTING.md)

Quando o modelo encontra uma situação parecida com outra do passado, os erros anteriores ajudam a corrigir a previsão atual? Este repositório reúne o código e os resultados do estudo em **QRC, QLSTM e QuLTSF**, com oito bases reais, 1.971 participantes e 8.192 séries diárias.

O método consulta os K vizinhos mais semelhantes na memória, calcula uma média ponderada dos resíduos já conhecidos e soma essa correção à previsão. A validação define a intensidade da correção. O [guia do método](docs/method.md) descreve como evitamos usar erros futuros.

## Por onde começar

| Quero… | Abrir |
|---|---|
| Revisar os resultados do artigo | [6 comparações principais](results/combined/gains.csv) · [48 resultados por base](figures/by_dataset.csv) |
| Conferir a estatística ou os controles clássicos | [Testes pareados](results/combined/paired_tests.csv) · [Dicionário das colunas](results/README.md) |
| Refazer uma figura | [Gráficos editáveis, tabelas e comandos](figures/README.md) |
| Entender treino, validação e teste | [Divisões e horizontes por base](docs/method.md) |
| Reproduzir a análise sem treinar modelos | [Guia de reprodução](docs/reproduction.md) · [Métricas pareadas compactadas](results/combined/unit_scores.csv.gz) |
| Alterar o código | [Mapa dos módulos](src/README.md) · [Testes](tests) · [Guia de contribuição](CONTRIBUTING.md) |

## Resultados dos oito datasets

![Redução do NRMSE médio com IC de 95% para as três arquiteturas](figures/nrmse.png)

| Modelo | Redução ideal | Redução com ruído IBM | Bases com ganho ideal | Bases com ganho sob ruído |
|---|---:|---:|---:|---:|
| QRC | 36,67% | 30,76% | 8/8 | 8/8 |
| QLSTM | 1,99% | 1,06% | 7/8 | 7/8 |
| QuLTSF | 29,43% | 20,22% | 7/8 | 5/8 |

A referência é o mesmo previsor sem correção. Primeiro calculamos a média do NRMSE dando o mesmo peso a cada base. Depois calculamos a redução percentual. A coluna `macro_pct` nos CSVs apresenta outra medida, a média das oito reduções percentuais.

**Interpretação.** QRC e QuLTSF melhoraram no teste pareado por participante ou série após correção de Holm. A QLSTM teve resultado inconclusivo. Ao considerar cada base como uma observação, apenas o QRC manteve significância a 5%. A busca com GRU + RBF superou a fidelidade no QRC e no QuLTSF no teste por participante ou série. Esses resultados sustentam o benefício da correção e deixam em aberto a vantagem de usar uma representação quântica.

A simulação ideal usa fidelidade. A simulação de ruído usa valores esperados de Pauli Z no FakeSherbrooke, com 1.024 medições por observável. A mudança entre colunas combina representação e ruído. Para estudar somente o ruído, consulte os [contrastes com a mesma representação](results/README.md).

## Verificação rápida

Com Python 3.12, o comando abaixo confere os totais, os ganhos e as médias por K sem instalar bibliotecas ou baixar bases externas.

```bash
git clone https://github.com/Sfgiovanni/Qrcep.git
cd Qrcep
python scripts/verify.py
```

## Histórico

Os [protocolos detalhados em inglês](docs/protocols.md) incluem os experimentos anteriores, as ablações e as instruções de treinamento. O [notebook original](notebooks/QResCP.ipynb) documenta os experimentos com intervalos conformais. As tabelas atuais do artigo sobre previsão pontual estão em [results/combined](results/combined).
