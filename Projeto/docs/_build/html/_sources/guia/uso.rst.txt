Uso rápido
==========

O fluxo tem duas etapas: dos espectros XP à tabela de atributos, e da
tabela ao modelo avaliado.

1. Extração dos atributos
-------------------------

.. code-block:: python

   import rf_oba_stars as rf

   saida = rf.run_feature_pipeline(
       "oba_stars.fits",
       correction_package_dir="./GaiaXPcorrection-main",
       correction_cache="cache/correcao_oba.npz",
       feature_mode="all",
       output_csv="resultados/oba_stars_features.csv",
   )
   features = saida["features"]

.. note::
   A correção sistemática leva vários minutos. O arquivo indicado em
   ``correction_cache`` guarda o resultado e é reaproveitado nas
   execuções seguintes.

2. Classificação
----------------

.. code-block:: python

   X = features[list(rf.config.FEATURES_PRINCIPAL)]
   y = features[rf.config.TARGET_COLUMN]
   splits = rf.train_val_test_split(X, y)

   modelo = rf.build_model(scale=True)          # MinMaxScaler + Random Forest
   scores = rf.cross_validate_model(modelo, splits.X_train, splits.y_train,
                                    cv=rf.build_cv())
   modelo = rf.fit_model(modelo, splits.X_train, splits.y_train)

   resultado = rf.evaluate_model(modelo, splits.X_test, splits.y_test,
                                 set_name="Teste")

3. Experimentos
---------------

Toda decisão de modelagem é tomada **só** no conjunto de desenvolvimento
(treino + validação):

.. code-block:: python

   dev = features.loc[splits.X_dev.index]
   comparacao = rf.run_experiments(
       dev,
       {"principal": list(rf.config.FEATURES_PRINCIPAL),
        "estendido": list(rf.config.FEATURES_ESTENDIDO)},
       scale=True,
   )

Linha de comando
----------------

.. code-block:: bash

   oba-features --spectra oba_stars.fits --correction-dir GaiaXPcorrection-main \
                --mode ew --output features.csv
   oba-train --csv features.csv --figures-dir figuras --save-model modelo.joblib
