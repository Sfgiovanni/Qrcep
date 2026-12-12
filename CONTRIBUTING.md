# Como colaborar

Para revisar o artigo, comece pelas [tabelas](results/README.md) ou pelas [figuras](figures/README.md). Para alterar código ou resultados, abra uma branch na sua cópia e envie um pull request para `main`. Quem tem acesso de leitura pode contribuir por um fork.

```bash
git switch -c analise/minha-alteracao
python scripts/verify.py
python -m pytest -q
```

Veja o [guia de instalação](docs/reproduction.md) antes dos testes. No pull request, informe a pergunta, o protocolo, as bases afetadas, o comando de reprodução e o efeito observado em relação à referência. Indique mudanças nas seeds, na seleção de hiperparâmetros ou na divisão dos dados.

- Gere gráficos e análises em `build/` até a revisão. Atualize as figuras com o script correspondente.
- Mantenha bases brutas, sinais individuais, credenciais e pesos treinados fora do Git.
- Para novos experimentos, registre as configurações e preserve a separação entre validação e teste.
- Ao relatar um problema, inclua o comando, a versão do Python, a mensagem de erro e um exemplo sem dados pessoais.

[Mapa do código](src/README.md) · [Método](docs/method.md) · [Página inicial](README.md)
