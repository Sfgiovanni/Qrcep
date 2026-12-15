# Piloto do QRC no IBM Kingston

Este piloto de 15/12/2026 mede o efeito de usar uma QPU para construir as chaves Pauli Z de uma busca de resíduos. Usamos a primeira série na ordem original de teste de cada base diária, definida antes da coleta. As séries são D3172 (M4 Daily), FOODS_3_811 (M5 Daily), T62313 (Wikipedia) e T862 (Australian Weather).

## Protocolo

- Três seeds do reservatório (11, 22 e 33), horizontes de 1, 7 e 14 dias, 154 alvos de teste por série e horizonte. Cada série tem 768 observações. O readout ridge do QRC usa os primeiros 307 pontos.
- Mantivemos as previsões de referência congeladas. A correção usa memória online de até 200 resíduos já observados, similaridade RBF e pesos de softmax. K, temperatura e intensidade da correção foram escolhidos em validação no estudo Pauli Z ideal e ficaram iguais para todas as condições.
- A simulação clássica calcula o estado do reservatório até a origem anterior. Para cada origem, preparamos uma purificação da memória de dois qubits com dois auxiliares e injetamos o valor atual em um quinto qubit. A QPU executa a preparação, a evolução final e a leitura. Os dois nós virtuais usam circuitos distintos para U e U². Medimos Z nos três qubits do reservatório em conjunto. Isso produz seis números por chave. O histórico completo não evoluiu fisicamente na QPU.
- Cada job usou 20 qubits em quatro grupos fixos e separados de cinco. O grupo de cada série permaneceu o mesmo nas três seeds. As 380 origens necessárias (índices 387 a 766) foram reaproveitadas entre horizontes. Foram 760 circuitos parametrizados após expansão por seed e 512 shots por circuito, totalizando 1.167.360 shots físicos nos três jobs. Os grupos simultâneos compartilham os shots.
- O NRMSE divide o RMSE pelo desvio padrão populacional do teste. A redução de NRMSE é 100 × (1 − média corrigida / média de referência). A média das reduções individuais das séries é uma estatística diferente. Um valor positivo indica ganho.

## Arquivos e reprodução sem acesso à IBM

A partir desta pasta, use Python com NumPy para conferir os 144 resultados (36 em hardware e 108 de controle). O segundo comando também requer pandas e matplotlib.

```bash
python replay.py
python report.py
```

- [comparison.csv](comparison.csv) compara as médias por série. [by_horizon.csv](by_horizon.csv) separa os horizontes. [metrics.csv](metrics.csv) detalha as seeds e os hiperparâmetros. [pooled.csv](pooled.csv) reúne as quatro condições.
- [pilot.pdf](pilot.pdf) mostra a comparação com o mesmo QRC sem correção. O gráfico também está disponível em PNG e SVG.
- Cada arquivo `job-*.json` registra o identificador do job, os qubits, a calibração consultada antes do envio e o consumo reportado. Os arquivos `block-*.qpy` contêm os dois circuitos de cinco qubits usados em cada grupo. Os arquivos `input-*.npz` incluem os parâmetros, as expectativas exatas e as probabilidades ideais de cada nó.
- Em `output-*.npz`, a chave `packed` guarda os bits brutos. Use `np.unpackbits(packed, axis=1, count=380)` para obter os eixos nó, origem, shot, série e observável. A chave `keys` guarda os seis valores esperados estimados. A ordem das séries coincide com a ordem indicada acima.
- Os arquivos `controls-*.npz` contêm as outras três representações. O arquivo `residuals.npz` contém erros do previsor e escalas para refazer a avaliação offline. O script `prepare_replay.py` só é necessário para reconstituir esse arquivo no projeto original.
- O código principal está em `hardware_pilot.py` e `hardware_analysis.py` na raiz do projeto. A execução original usou Qiskit 2.6.3 e qiskit-ibm-runtime 0.52.1.

## Interpretação

A referência mais próxima para avaliar o efeito do hardware é a simulação ideal com 512 shots e medição conjunta. O controle FakeSherbrooke segue o protocolo simulado do estudo anterior, recalculado com 512 shots. Ele usa outro dispositivo, acumula ruído ao longo da trajetória e amostra os observáveis separadamente. A diferença entre ele e o Kingston combina essas mudanças.

Somente quatro séries foram avaliadas. Seeds e horizontes repetem observações das mesmas séries. Os resultados são descritivos e não demonstram vantagem quântica, generalização para as bases completas ou robustez da recorrência inteira em hardware.

## Resultado e consumo

Os três jobs foram concluídos no IBM Kingston. O painel registrou 321 s usados e 279 s disponíveis na consulta final. O piloto reduziu o NRMSE médio de 6,1110 para 2,3123 (62,16%). A média das quatro reduções percentuais foi 40,59%. A série da Wikipedia tem NRMSE de referência particularmente alto e influencia fortemente o primeiro percentual. A simulação ideal com o mesmo orçamento de 512 shots apresentou redução de 62,70%. Houve melhoria em 32 de 36 combinações de série, seed e horizonte. Os 144 valores de NRMSE foram verificados pela reprodução offline.
