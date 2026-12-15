# Piloto de recuperação de resíduos em oito séries com 128 shots

O piloto compara o mesmo QRC sem correção e com correção por busca online de resíduos. Usamos as seeds 11, 22 e 33 e os três horizontes de cada base. A primeira série na lista de teste de cada base foi fixada antes de medir o circuito. O estudo inclui quatro participantes e quatro séries diárias. As 72 combinações de série, seed e horizonte compartilham dados.

## Dados e circuitos

| Base | Horizontes | Memória máxima | Origens medidas |
|---|---|---:|---:|
| Glucose | 5, 30 e 60 min | 576 | 1.106 na configuração de 4 qubits e 1.102 na de 3 |
| PTB-XL | 10, 50 e 100 ms | 200 | 418 |
| BIDMC | 1, 10 e 30 s | 200 | 289 |
| CHB-MIT | 1, 8 e 32 amostras a 256 Hz | 512 | 1.189 |
| M4 Daily, M5 Daily, Wikipedia e Australian Weather | 1, 7 e 14 dias | 200 | 380 em cada série |

O QRC fornece as previsões de referência congeladas. A simulação calcula o histórico até a origem anterior. No IBM Kingston, o circuito prepara a memória purificada e o valor atual, aplica U ou U² e mede Z em cada qubit do reservatório. Cada chave contém as leituras dos dois nós virtuais. A distância entre chaves determina a similaridade RBF. K, temperatura e intensidade da correção vêm da validação com Pauli Z ideal, sem ajustes sobre estes resultados.

- **Bases fisiológicas.** Um job por seed, com 1.189 linhas de parâmetros e 128 shots por linha. Cada execução reúne dois nós de cinco configurações em dez grupos separados de qubits. O dispositivo usa simultaneamente 54 qubits físicos, incluindo auxiliares, e retorna 32 bits. A última linha das configurações mais curtas foi repetida para preencher o circuito paralelo. O programa exclui essas repetições da análise.
- **Bases diárias.** Reaproveitamos a coleta anterior no mesmo Kingston. Sorteamos 128 shots sem reposição entre os 512 de cada circuito com o gerador NumPy inicializado por [20261215, seed, 128]. Os mesmos índices foram aplicados aos quatro registros simultâneos. Os nós foram medidos em circuitos separados no primeiro piloto. O protocolo de 128 shots mantém o mesmo número de medições, mas os dois grupos de bases usam disposições físicas diferentes.

## Condições e interpretação

O NRMSE é o RMSE dividido pelo desvio padrão populacional das observações válidas de teste. A redução do NRMSE médio (`gain_pct` em [pooled.csv](pooled.csv)) é 100 × (1 − média corrigida / média de referência). A coluna `macro_pct` apresenta a média das reduções percentuais individuais por série. Valores positivos indicam melhora. A comparação com o simulador ideal de 128 shots é a mais próxima do hardware quanto à amostragem.

- `ideal_z` usa valores esperados exatos.
- `ideal_128` usa a distribuição conjunta ideal das medidas Z em cada nó e 128 shots.
- `fake_sherbrooke_128` aplica a simulação FakeSherbrooke do trabalho com 128 shots por observável. Esse controle acumula ruído ao longo da trajetória, usa outra calibração e amostra os observáveis separadamente.
- `kingston_128` usa os bits reais do Kingston na preparação e leitura finais. O efeito do ruído acumulado durante uma recorrência inteira em hardware permanece em aberto.

O recorte é descritivo. Uma série por base não permite estabelecer significância para a população nem demonstrar vantagem quântica. A comparação entre as duas coletas também incorpora diferenças de topologia, de calendário e de profundidade de circuito.

## Reprodução offline

Na pasta deste relatório, com Python e NumPy, execute `python replay.py`. O programa recalcula as 288 linhas de NRMSE a partir das medições, dos controles e dos erros congelados. Para gerar os gráficos, instale também pandas e matplotlib e execute `python figure.py`.

- [comparison.csv](comparison.csv) apresenta os ganhos por série. [summary.csv](summary.csv) inclui também o erro absoluto médio dos valores de Z e a fração comum entre os 32 primeiros vizinhos e os da representação ideal.
- [metrics.csv](metrics.csv) detalha os hiperparâmetros e resultados por seed e horizonte. [by_horizon.csv](by_horizon.csv) agrega as seeds. [pooled.csv](pooled.csv) reúne os dois grupos e a amostra completa.
- Os arquivos `output-*.npz` contêm os bits fisiológicos, compactados no último eixo em ordem little-endian. Em `daily-*.npz` ficam os 128 shots diários sorteados e os índices originais. As simulações estão em `controls-*.npz`. O arquivo `replay_inputs.npz` guarda erros normalizados e índices de consulta.
- Os manifestos locais `job-*.json` registram o uso da QPU e o mapeamento. As bases originais, os parâmetros de preparação e as credenciais não são necessários para a reprodução offline.
