# Changelog

## 0.7.0 — 2026-12-08

### Vazamento de dados (auditoria do Min-Max Scaler)

- **Novo `build_model(scale=True)`** (`rf_oba_stars.model`): devolve um
  `sklearn.pipeline.Pipeline` `MinMaxScaler → RandomForestClassifier`. O
  escalonador é ajustado só nas linhas de treino de cada `fit`, inclusive em
  cada dobra da validação cruzada.
- **`run_pipeline(scale=True)`** passa a usar esse Pipeline por padrão
  (`--no-scale` na linha de comando desliga).
- **`run_experiments`, `run_hyperparameter_sweep`, `learning_curve_data` e
  `evaluate_configuration`** ganharam o parâmetro `scale`.
- **`DataSplits.X_dev` / `y_dev`**: conjunto de desenvolvimento (treino +
  validação). O notebook agora roda experimentos, varredura e curva de
  aprendizado só nele — antes rodavam sobre as 8 686 estrelas, teste incluído.
- **`run_feature_pipeline(scale=True)`** agora emite `UserWarning`: ele ajusta
  o escalonador na tabela inteira, antes da divisão.
- `feature_importances` e o novo `final_estimator` funcionam com Pipeline.
- Removida a definição duplicada de `SKLEARN_FEATURE_THRESHOLD`.
- Aviso na documentação: `remove_outliers(by_class=True)` usa a classe e só
  pode ser aplicado ao treino.
- Novos testes em `tests/test_scaling_leakage.py`.

**Efeito medido** (`resultados/oba_stars_features.csv`, conjunto principal):
as predições no teste com e sem Min-Max são idênticas (o Random Forest é
invariante a transformações monotônicas). Validação cruzada sobre a tabela
inteira deu F1 macro 0,7652; só sobre o desenvolvimento, 0,7597.

### Documentação

- Projeto Sphinx em `docs/` (tema Furo, paleta do projeto, modos claro e
  escuro), com guia de instalação, uso, metodologia e referência da API.
  Gerar com `sphinx-build -b html docs docs/_build/html`.
