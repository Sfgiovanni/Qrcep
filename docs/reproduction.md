# Reprodução dos resultados

Os comandos usam a raiz do repositório. A versão testada foi Python 3.12 em Linux. Escolha a etapa correspondente ao seu objetivo.

## 1. Conferir os números do artigo

```bash
python scripts/verify.py
```

A verificação usa apenas a biblioteca padrão. Ela confere as médias e os ganhos contra os dados pareados, a cobertura das 10.163 unidades e os 45 valores agregados de K. A etapa 3 recalcula a inferência.

## 2. Gerar gráficos e tabelas

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/figures.py
```

Abra `build/figures/` para conferir os arquivos gerados. A [galeria](../figures/README.md) mostra a versão de referência.

## 3. Repetir os testes estatísticos do artigo

Use o ambiente da etapa 2. O [arquivo compacto](../results/combined/unit_scores.csv.gz) contém médias por modelo e unidade, suficientes para refazer os testes conjuntos sem os registros originais. Reserve alguns minutos para as reamostragens.

```bash
python src/combined_analysis.py --scores results/combined/unit_scores.csv.gz --output build/replay
```

Compare `build/replay/` com [results/combined](../results/combined). Para comparar numericamente os CSVs, tolerando diferenças de arredondamento, execute o comando abaixo.

```bash
python scripts/compare.py build/replay
```

## 4. Desenvolver ou treinar novamente

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Para os estudos com ruído e a execução completa das séries diárias, instale também `python -m pip install -r requirements-ibm.txt`. A simulação usa o provedor local FakeSherbrooke. Não é necessária uma conta IBM.

Faça os experimentos completos em uma cópia separada. Os comandos de treinamento podem escrever nas pastas de referência e gerar vários GB de arquivos. A execução em paralelo usa Linux e a preparação das séries diárias chama `curl`.

1. **Fisiologia.** Consulte as fontes [Glucose](protocols.md#continuous-glucose-forecasting), [PTB-XL](protocols.md#ratl-style-correction-on-ptb-xl), [BIDMC](protocols.md#ratl-style-correction-on-bidmc-respiratory-rate) e [CHB-MIT](protocols.md#ratl-style-correction-on-chb-mit-eeg). Prepare os [arquivos iniciais](protocols.md#qlstm-with-residual-retrieval-on-four-physiological-datasets) em `/tmp/qrescp-qlstm` e siga o [protocolo ampliado](protocols.md#expanded-held-out-physiological-cohorts). PTB-XL requer os registros da fonte. CHB-MIT requer os segmentos originais e o leitor EDF externo do projeto QRC-EEG. Esses insumos não acompanham o repositório.
2. **Séries diárias.** Siga o [protocolo das quatro bases](protocols.md#larger-daily-time-series-benchmarks). A preparação baixa as fontes identificadas em [long_series_data.py](../src/long_series_data.py). Use os mesmos parâmetros e uma pasta de trabalho limpa para evitar reutilizar checkpoints de outra configuração.
3. **Top-K.** Após as avaliações fisiológicas, siga a [varredura de K](protocols.md#held-out-sensitivity-to-the-number-of-neighbors). O fluxo diário já inclui esta etapa.
4. **Análise conjunta.** Após gerar os arquivos completos `metrics.csv` de arquitetura e ruído para as oito bases, rode os comandos abaixo. A primeira linha gera novas médias pareadas e a segunda executa a análise diretamente dos registros por seed e horizonte.

```bash
python src/paired_scores.py --output build/unit_scores.csv.gz
python src/combined_analysis.py --output build/from_full_runs
```

Consulte o [mapa do código](../src/README.md) para encontrar os demais experimentos.
