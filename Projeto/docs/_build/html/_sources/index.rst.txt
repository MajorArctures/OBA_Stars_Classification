rf_oba_stars
============

.. container:: hero

   .. rst-class:: hero-titulo

   Classificação espectral de estrelas O, B e A

   .. rst-class:: hero-sub

   Random Forest sobre os espectros XP amostrados do Gaia DR3 —
   343 pontos entre 336 e 1020 nm, um classificador interpretável.

   Pacote do Trabalho de Conclusão de Curso de Beatriz Helena e Silva
   Pinto (IFSP — Campos do Jordão), sob orientação do Prof. Josivan
   Pereira da Silva.

.. container:: cartoes

   .. container:: cartao

      :doc:`Espectros → atributos <guia/uso>`

      Correção sistemática de Huang et al. (2024), corte de SNR,
      pseudo-larguras equivalentes Lick/IDS e coeficientes C2 e C3.

   .. container:: cartao

      :doc:`Classificação <api/model>`

      Random Forest com ``class_weight='balanced'``, validação cruzada
      estratificada em 7 dobras e F1 macro como métrica principal.

   .. container:: cartao

      :ref:`Sem vazamento <vazamento>`

      ``MinMaxScaler`` acoplado ao modelo em um ``Pipeline``; teste
      isolado de toda a seleção de modelo.

   .. container:: cartao

      :doc:`Experimentos <api/experiments>`

      Comparação de conjuntos de atributos, varredura de
      hiperparâmetros, curva de aprendizado e auditoria de erros.

As três classes aparecem com cores fixas em toda a documentação:
:classe-o:`O` :classe-b:`B` :classe-a:`A`.

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Guia

   guia/instalacao
   guia/uso
   guia/metodologia

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Referência da API

   api/index

Por onde começar
----------------

* :doc:`guia/instalacao` — dependências e pacote de correção.
* :doc:`guia/uso` — o fluxo completo em poucas linhas.
* :doc:`guia/metodologia` — etapas, decisões e prevenção de vazamento.
* :doc:`api/index` — todas as funções, com parâmetros e exemplos.
* :ref:`genindex` · :ref:`modindex`
