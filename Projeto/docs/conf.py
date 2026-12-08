"""Configuração do Sphinx para a documentação do ``rf_oba_stars``."""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath(".."))

import rf_oba_stars  # noqa: E402

# -- Projeto ---------------------------------------------------------------
project = "rf_oba_stars"
author = "Beatriz Helena e Silva Pinto"
copyright = f"{date.today().year}, {author}"
release = rf_oba_stars.__version__
version = ".".join(release.split(".")[:2])
language = "pt_BR"

# -- Extensões -------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_mock_imports = ["specutils"]
autosummary_generate = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

templates_path = ["_templates"]
exclude_patterns = ["_build"]

# -- HTML: tema Furo com a paleta do projeto -------------------------------
#
#   #0D1826  noite        #112240  azul-marinho   #373256  violeta-noturno
#   #4895D9  azul-estrela #ABDFED  céu-claro      #F5BA53  ouro (classe A)
#   #D4AA9B  rosé-poeira  #F9DFDF  rosa-névoa
#
html_theme = "furo"
html_title = f"rf_oba_stars <span class='versao'>v{release}</span>"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/logo.svg"
pygments_style = "github-dark"
pygments_dark_style = "github-dark"

html_theme_options = {
    "light_logo": "logo.svg",
    "dark_logo": "logo.svg",
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "light_css_variables": {
        "font-stack": "'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif",
        "font-stack--monospace": "'JetBrains Mono', 'Fira Code', ui-monospace, monospace",
        "color-brand-primary": "#373256",
        "color-brand-content": "#373256",
        "color-brand-visited": "#373256",
        "color-foreground-primary": "#0D1826",
        "color-foreground-secondary": "#373256",
        "color-background-primary": "#FFFFFF",
        "color-background-secondary": "#FCF1F1",
        "color-background-hover": "#F9DFDF",
        "color-background-border": "#EBD3D0",
        "color-sidebar-background": "#FCF1F1",
        "color-sidebar-background-border": "#EBD3D0",
        "color-sidebar-brand-text": "#373256",
        "color-sidebar-caption-text": "#8A6A60",
        "color-sidebar-link-text--top-level": "#373256",
        "color-sidebar-item-background--current": "#F9DFDF",
        "color-sidebar-item-background--hover": "#F9DFDF",
        "color-highlighted-background": "#ABDFED",
        "color-inline-code-background": "#F9DFDF",
        "color-api-name": "#373256",
        "color-api-pre-name": "#4895D9",
        "color-api-background": "#EEF7FB",
        "color-api-background-hover": "#ABDFED",
        "color-admonition-title--note": "#4895D9",
        "color-admonition-title-background--note": "#E3F3F9",
        "color-admonition-title--warning": "#C98A1E",
        "color-admonition-title-background--warning": "#FDF0D8",
        "color-admonition-title--tip": "#A87866",
        "color-admonition-title-background--tip": "#F6EAE5",
    },
    "dark_css_variables": {
        "color-brand-primary": "#F5BA53",
        "color-brand-content": "#ABDFED",
        "color-brand-visited": "#D4AA9B",
        "color-foreground-primary": "#F3ECEE",
        "color-foreground-secondary": "#D4AA9B",
        "color-background-primary": "#0D1826",
        "color-background-secondary": "#112240",
        "color-background-hover": "#373256",
        "color-background-border": "#26355A",
        "color-sidebar-background": "#112240",
        "color-sidebar-background-border": "#26355A",
        "color-sidebar-brand-text": "#F9DFDF",
        "color-sidebar-caption-text": "#D4AA9B",
        "color-sidebar-link-text--top-level": "#F9DFDF",
        "color-sidebar-item-background--current": "#373256",
        "color-sidebar-item-background--hover": "#373256",
        "color-highlighted-background": "#373256",
        "color-inline-code-background": "#1B2D52",
        "color-api-name": "#F5BA53",
        "color-api-pre-name": "#ABDFED",
        "color-api-background": "#112240",
        "color-api-background-hover": "#373256",
        "color-admonition-title--note": "#4895D9",
        "color-admonition-title-background--note": "#15305A",
        "color-admonition-title--warning": "#F5BA53",
        "color-admonition-title-background--warning": "#3A2E1A",
        "color-admonition-title--tip": "#D4AA9B",
        "color-admonition-title-background--tip": "#33283A",
    },
}

# -- Papéis para as classes espectrais -------------------------------------
rst_prolog = """
.. role:: classe-o
.. role:: classe-b
.. role:: classe-a
"""
