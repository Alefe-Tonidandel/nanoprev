"""Modelos e estimativa de incerteza.

Todo modelo e um Pipeline que comeca pela imputacao, para que a mediana usada
seja sempre a do conjunto de treino daquela divisao. Imputar antes de dividir
vaza informacao do teste para o treino e faz o erro parecer menor do que e.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEMENTE = 7


def _base(passos) -> Pipeline:
    return Pipeline([("imputacao", SimpleImputer(strategy="median")), *passos])


def media() -> Pipeline:
    """Referencia minima: prever sempre a media do treino."""
    return _base([("modelo", DummyRegressor(strategy="mean"))])


def linear() -> Pipeline:
    return _base([("escala", StandardScaler()), ("modelo", RidgeCV(alphas=np.logspace(-3, 3, 13)))])


def quadratico() -> Pipeline:
    """Regressao com termos quadraticos e interacoes: o modelo classico de DoE."""
    return _base(
        [
            ("escala", StandardScaler()),
            ("termos", PolynomialFeatures(degree=2, include_bias=False)),
            ("modelo", RidgeCV(alphas=np.logspace(-3, 3, 13))),
        ]
    )


def floresta() -> Pipeline:
    return _base(
        [
            (
                "modelo",
                RandomForestRegressor(
                    n_estimators=300, min_samples_leaf=2, random_state=SEMENTE, n_jobs=-1
                ),
            )
        ]
    )


def rede() -> Pipeline:
    """Rede neural pequena. Com poucas centenas de amostras, uma rede grande
    so aumenta a variancia sem ganho de ajuste."""
    return _base(
        [
            ("escala", StandardScaler()),
            (
                "modelo",
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    alpha=1e-2,
                    learning_rate_init=3e-3,
                    max_iter=4000,
                    early_stopping=True,
                    n_iter_no_change=40,
                    random_state=SEMENTE,
                ),
            ),
        ]
    )


CATALOGO = {
    "media": media,
    "linear": linear,
    "quadratico": quadratico,
    "floresta": floresta,
    "rede": rede,
}


class ComitiveIncerteza(BaseEstimator, RegressorMixin):
    """Comite de modelos iguais com sementes diferentes.

    A previsao e a media do comite; a incerteza e o desvio-padrao entre os
    membros. Isso mede apenas a discordancia do comite, ou seja, a parte da
    incerteza que vem de ter poucos dados naquela regiao. Nao inclui o ruido
    experimental, entao a barra tende a ficar curta demais. O modulo
    `validate.cobertura` mede o quanto ela fica curta, e `escala_` corrige.
    """

    def __init__(self, fabrica=floresta, n_membros: int = 8, semente: int = SEMENTE):
        self.fabrica = fabrica
        self.n_membros = n_membros
        self.semente = semente

    def fit(self, X, y):
        rng = np.random.default_rng(self.semente)
        self.membros_ = []
        n = len(y)
        for _ in range(self.n_membros):
            m = clone(self.fabrica())
            # Reamostragem com reposicao: membros veem conjuntos diferentes.
            idx = rng.integers(0, n, size=n)
            Xi = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
            semente_membro = int(rng.integers(0, 2**31 - 1))
            for nome, passo in m.named_steps.items():
                if hasattr(passo, "random_state"):
                    passo.set_params(random_state=semente_membro)
            m.fit(Xi, np.asarray(y)[idx])
            self.membros_.append(m)
        self.escala_ = 1.0
        return self

    def _bruto(self, X) -> tuple[np.ndarray, np.ndarray]:
        P = np.column_stack([m.predict(X) for m in self.membros_])
        return P.mean(axis=1), P.std(axis=1, ddof=1)

    def predict(self, X) -> np.ndarray:
        return self._bruto(X)[0]

    def prever_com_incerteza(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Devolve (previsao, desvio-padrao estimado), ja com `escala_`."""
        media, desvio = self._bruto(X)
        return media, desvio * self.escala_
