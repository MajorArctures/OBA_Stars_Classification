Instalação
==========

O pacote exige Python 3.9 ou superior.

.. code-block:: bash

   git clone <repositório> rf_oba_stars
   cd rf_oba_stars
   pip install -e ".[dev]"          # inclui pytest e sphinx
   pip install -e ".[specutils]"    # normalização pelo contínuo com specutils

Para a correção sistemática dos espectros XP é preciso também o pacote de
Huang et al. (2024):

.. code-block:: bash

   wget https://codeload.github.com/HiromonGON/GaiaXPcorrection/zip/refs/heads/main -O gxp.zip
   unzip gxp.zip

Gerar esta documentação
-----------------------

.. code-block:: bash

   pip install sphinx furo sphinx-copybutton
   sphinx-build -b html docs docs/_build/html

Rodar os testes
---------------

.. code-block:: bash

   python -m pytest tests -q
