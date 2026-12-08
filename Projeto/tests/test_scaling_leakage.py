"""Testes de vazamento de dados no escalonamento e na seleção de modelos."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

import rf_oba_stars as rf


@pytest.fixture
def dados():
    rng = np.random.default_rng(71)
    n = 700
    y = pd.Series(rng.choice(["O", "B", "A"], size=n, p=[0.1, 0.25, 0.65]))
    centro = y.map({"O": -2.0, "B": 0.0, "A": 2.0}).to_numpy()
    X = pd.DataFrame(
        {
            "ew_h_beta": 10 * centro + rng.normal(0, 4, n),   # escala de Å
            "C2": 0.1 * centro + rng.normal(0, 0.05, n),      # escala ~0.1
            "color_mag": centro + rng.normal(0, 1, n),
        }
    )
    return X, y


def test_build_model_devolve_pipeline(dados):
    modelo = rf.build_model(scale=True, n_estimators=11)
    assert isinstance(modelo, Pipeline)
    assert [nome for nome, _ in modelo.steps] == ["scaler", "rf"]
    assert not isinstance(rf.build_model(scale=False), Pipeline)


def test_scaler_ajustado_so_no_treino(dados):
    X, y = dados
    splits = rf.train_val_test_split(X, y)
    modelo = rf.build_model(scale=True, n_estimators=11).fit(splits.X_train, splits.y_train)
    scaler = modelo.named_steps["scaler"]
    np.testing.assert_allclose(scaler.data_min_, splits.X_train.min().to_numpy())
    np.testing.assert_allclose(scaler.data_max_, splits.X_train.max().to_numpy())


def test_scaler_reajustado_em_cada_dobra(dados):
    X, y = dados
    cv = rf.build_cv(n_splits=5)
    saida = cross_validate(
        rf.build_model(scale=True, n_estimators=11), X, y, cv=cv,
        return_estimator=True, return_indices=True,
    )
    for est, idx_tr in zip(saida["estimator"], saida["indices"]["train"]):
        np.testing.assert_allclose(
            est.named_steps["scaler"].data_min_, X.iloc[idx_tr].min().to_numpy()
        )


def test_random_forest_invariante_ao_minmax(dados):
    X, y = dados
    s = rf.train_val_test_split(X, y)
    sem = rf.build_model(scale=False, n_estimators=31).fit(s.X_train, s.y_train)
    com = rf.build_model(scale=True, n_estimators=31).fit(s.X_train, s.y_train)
    assert (sem.predict(s.X_test) == com.predict(s.X_test)).mean() > 0.99


def test_importancias_com_pipeline(dados):
    X, y = dados
    modelo = rf.build_model(scale=True, n_estimators=11).fit(X, y)
    imp = rf.feature_importances(modelo)
    assert list(sorted(imp.index)) == sorted(X.columns)
    assert imp.sum() == pytest.approx(1.0)


def test_conjunto_dev_exclui_teste(dados):
    X, y = dados
    s = rf.train_val_test_split(X, y)
    assert s.X_dev.index.intersection(s.X_test.index).empty
    assert len(s.X_dev) + len(s.X_test) == len(X)
    assert (s.y_dev.index == s.X_dev.index).all()


def test_experimentos_aceitam_scale(dados):
    X, y = dados
    df = X.assign(spectral_type=y)
    r = rf.run_experiments(df, {"todos": list(X.columns)},
                           rf_params={**rf.config.RANDOM_FOREST_PARAMS, "n_estimators": 11},
                           scale=True, verbose=False)
    assert 0 <= r.loc[0, "f1_macro"] <= 1
