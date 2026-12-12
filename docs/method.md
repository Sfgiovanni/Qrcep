# Método e dados

## Da previsão à correção

1. Para o horizonte h, o previsor produz uma estimativa a partir da informação disponível no instante t.
2. Ao observar o valor real, guardamos o resíduo (observado menos previsto) associado à representação que gerou a previsão. Uma previsão a 7 dias só fornece um resíduo 7 dias depois.
3. A busca compara a representação atual com as representações anteriores cujos erros já estão disponíveis. Entre os K vizinhos mais semelhantes, o softmax transforma as similaridades em pesos que somam um.
4. Somamos à previsão a média ponderada dos resíduos, multiplicada pelo ganho escolhido na validação. Ganho zero preserva a previsão original.

A versão principal atualiza a memória ao longo do teste. O controle de memória fixa limita o arquivo à primeira metade da série. O [código de busca](../src/similarity_experiments.py) implementa as regras temporais e os pesos.

## Amostras efetivamente usadas

| Base | Desenvolvimento | Teste | Horizontes |
|---|---:|---:|---|
| Glucose | 3 | 13 | 5, 30 e 60 min |
| PTB-XL | 64 | 1.904 | 10, 50 e 100 ms |
| BIDMC | 8 | 42 | 1, 10 e 30 s |
| CHB-MIT | 9 | 12 | 1, 8 e 32 amostras a 256 Hz |
| M4 Daily | 48 | 2.048 | 1, 7 e 14 dias |
| M5 Daily | 48 | 2.048 | 1, 7 e 14 dias |
| Wikipedia | 48 | 2.048 | 1, 7 e 14 dias |
| Australian Weather | 48 | 2.048 | 1, 7 e 14 dias |

Treino dos modelos compartilhados e validação usam períodos distintos das mesmas séries de desenvolvimento. O teste usa participantes ou séries separados. No PTB-XL, o desenvolvimento usa 64 pessoas do fold 9 e o teste usa um ECG por paciente do fold 10. Nas bases diárias usamos os últimos 768 dias de cada série e 154 datas de teste. Consulte os [manifestos fisiológicos](../results/expanded/cohorts) e a [seleção diária](../results/long-series/cohorts.csv).

- **0% a 40%** — normalização local, treinamento compartilhado nas séries de desenvolvimento e ajuste do readout do QRC em cada série, inclusive nas de teste.
- **40% a 65%** — formação do histórico de erros. O indexador treinável usa alvos de 50% a 65% nas séries de desenvolvimento.
- **65% a 80%** — seleção dos parâmetros nas séries de desenvolvimento.
- **80% a 100%** — avaliação final nas séries de teste.

## Comparações

A análise ideal usa a fidelidade do estado. No QuLTSF, a operação unitária comum preserva a fidelidade entre estados codificados. Por isso a coluna `method` registra `encoded`. A variante com ruído utiliza a leitura Pauli Z e RBF do [simulador FakeSherbrooke](../src/ibm_noise_experiments.py). As previsões de referência permanecem congeladas.

Calculamos o NRMSE dividindo o RMSE pelo desvio padrão populacional dos valores observados no trecho de teste de cada série. As comparações usam médias por unidade sobre três horizontes e as seeds 11, 22 e 33. As bases têm o mesmo peso, independentemente do tamanho.

O teste bilateral inverte sinais de diferenças pareadas. Usamos 49.999 sorteios ou enumeração exata para até 16 unidades. Os intervalos de 95% usam 10.000 reamostragens pareadas dentro de cada base. Aplicamos Holm às seis comparações com o previsor sem correção e, separadamente, às seis com controles clássicos. Séries relacionadas podem compartilhar variações. Por isso repetimos a análise usando as oito bases como unidades e as 256 combinações de sinais. Os [parâmetros de inferência](../results/combined/inference.json) registram as escolhas.

[Protocolos e fontes](protocols.md) · [Dicionário de resultados](../results/README.md) · [Página inicial](../README.md)
