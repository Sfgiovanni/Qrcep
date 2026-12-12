# Figuras e dados do artigo

## Redução do NRMSE médio

![Redução em relação ao mesmo previsor sem correção](nrmse.png)

[PDF](nrmse.pdf) · [SVG editável](nrmse.svg) · [PNG](nrmse.png) · [Médias e intervalos](../results/combined/gains.csv) · [Valores por dataset](by_dataset.csv)

O eixo horizontal usa `gain_pct`. As barras mostram os percentis 2,5 e 97,5 do bootstrap pareado da redução percentual, em `gain_pct_ci95_lower` e `gain_pct_ci95_upper`. As linhas têm a mesma escala. Valores acima de zero favorecem a correção. Consulte os [testes com Holm](../results/combined/paired_tests.csv) para avaliar significância.

## Sensibilidade ao número de vizinhos

![NRMSE por K, modelo e representação](top_k.png)

[PDF](top_k.pdf) · [SVG editável](top_k.svg) · [PNG](top_k.png) · [Médias das oito bases](top_k_all_eight.csv)

Cada painel tem sua própria escala vertical. O menor NRMSE indica a melhor previsão. A intensidade da correção e a temperatura foram mantidas fixas ao variar K. A escolha de K para a análise principal vem da validação. Usar o mínimo desta figura para selecionar K introduziria informação do teste.

Para separar por dataset, use os CSVs das [bases fisiológicas](../results/expanded/top-k/summary.csv) e das [séries diárias](../results/long-series/top-k/summary.csv). Filtre `dataset`, escolha `similarity` entre `fidelity`, `rbf` e `cosine`, e use `neighbors` no eixo X, `nrmse` no eixo Y e `model` para as curvas. Exclua `all_four` ao reunir as oito bases.

## Gerar novamente

Na raiz do repositório, com as [dependências de análise](../docs/reproduction.md) instaladas, execute o comando abaixo.

```bash
python scripts/figures.py
```

O [script](../scripts/figures.py) grava PNG, PDF, SVG e CSV em `build/figures/`. Para atualizar os arquivos versionados após revisão, use `--output figures`.
