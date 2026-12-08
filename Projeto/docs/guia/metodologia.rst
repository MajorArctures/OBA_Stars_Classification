Metodologia
===========

Etapas do pipeline
------------------

.. list-table::
   :header-rows: 1
   :widths: 6 30 64

   * - #
     - Etapa
     - O que acontece
   * - 1
     - Leitura
     - Espectros XP amostrados (343 pontos, 336–1020 nm, passo de 2 nm).
   * - 2
     - Correção sistemática
     - Pacote de Huang et al. (2024); gera C2, C3 e o vetor ``caution``.
   * - 3
     - Corte de qualidade
     - Remove estrelas com SNR médio abaixo do limiar e correções não
       confiáveis.
   * - 4
     - Atributos
     - Pseudo-larguras equivalentes de três bandas (Lick/IDS), cor e
       inclinação adimensionais, C2 e C3.
   * - 5
     - Divisão
     - 70 % treino, 15 % validação, 15 % teste, estratificada pela classe.
   * - 6
     - Escalonamento
     - ``MinMaxScaler`` dentro de um ``Pipeline``, ajustado só no treino.
   * - 7
     - Modelo
     - Random Forest, ``class_weight='balanced'``, 7 dobras estratificadas.

O passo de 2 nm é o formato de publicação dos espectros, não a resolução:
o poder resolvente dos espectros XP é :math:`R \sim 20`–:math:`70`.

.. _vazamento:

Vazamento de dados
------------------

Há vazamento de dados quando uma informação das estrelas de teste
influencia o treino ou a escolha do modelo. O pacote evita duas formas:

**No escalonamento.** Se o ``MinMaxScaler`` for ajustado na tabela inteira,
o mínimo e o máximo de cada atributo passam a depender do teste. Com
:func:`rf_oba_stars.model.build_model` e ``scale=True``, o escalonador faz
parte do estimador e é reajustado em cada ``fit`` — inclusive em cada
dobra da validação cruzada.

**Na seleção de modelo.** Comparações de atributos, varreduras de
hiperparâmetros e curvas de aprendizado usam só
:attr:`~rf_oba_stars.splitting.DataSplits.X_dev`. O teste é tocado uma
única vez, na avaliação final.

.. tip::
   O Random Forest é invariante a transformações monotônicas de cada
   atributo, então o Min-Max não altera as predições. Ele é mantido para
   coerência metodológica e para permitir a troca por modelos sensíveis à
   escala (SVM, k-NN, redes neurais).
