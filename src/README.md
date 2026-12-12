# Mapa do código

Execute os comandos a partir da raiz do repositório, por exemplo `python src/combined_analysis.py --help`.

| Etapa | Arquivos |
|---|---|
| Preparação dos dados | [Coortes originais](qlstm_experiments.py) · [Ampliação fisiológica](expand_cohorts.py) · [Séries diárias](long_series_data.py) |
| Modelos | [Previsão e readout](forecasting.py) · [QRC](quantum_reservoir.py) · [QLSTM](qlstm.py) · [QuLTSF](qultsf.py) |
| Recuperação e controles | [Similaridades](similarity_experiments.py) · [Arquiteturas](architecture_experiments.py) · [Coerência](qrc_coherence_experiments.py) · [Indexador](indexer_experiments.py) |
| Condições experimentais | [Ruído IBM](ibm_noise_experiments.py) · [Variação de K](top_k_experiments.py) · [Controle sintético](delayed_cue_experiments.py) |
| Execução completa | [Fisiologia](expanded_benchmarks.py) · [Séries diárias](long_series_experiments.py) |
| Estatística | [Testes pareados](statistical_tests.py) · [Fisiologia](expanded_analysis.py) · [Séries diárias](long_series_analysis.py) · [Entradas compactas](paired_scores.py) · [Oito bases](combined_analysis.py) |
| Figuras e conferência | [Figuras](../scripts/figures.py) · [Verificação rápida](../scripts/verify.py) |
| Estudos históricos | [Intervalos conformais](conformal_prediction.py) · [Experimentos originais](experiments.py) · [Notebook](../notebooks/QResCP.ipynb) |

[Reprodução](../docs/reproduction.md) · [Voltar ao projeto](../README.md)
