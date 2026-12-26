"""Validacao e analise de erro.

Duas formas de dividir os dados, que respondem a perguntas diferentes:

KFold aleatorio
    "o modelo acerta amostras do mesmo conjunto de lotes?"

GroupKFold por lote
    "o modelo acerta um lote que ele nunca viu?"

A segunda e a que importa para quem vai usar o modelo em um lote novo, e
costuma dar erro maior. A diferenca entre as duas mede o quanto o modelo
depende do lote.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

from .models import ComitiveIncerteza


def previsoes_cv(modelo, X, y, grupos=None, n_divisoes: int = 4, semente: int = 7) -> np.ndarray:
    """Previsao fora da amostra para cada linha."""
    if grupos is None:
        cv = KFold(n_splits=n_divisoes, shuffle=True, random_state=semente)
        return cross_val_predict(clone(modelo), X, y, cv=cv)
    cv = GroupKFold(n_splits=n_divisoes)
    return cross_val_predict(clone(modelo), X, y, cv=cv, groups=grupos)


def metricas(y, p) -> dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    erro = p - y
    ss_res = float(np.sum(erro**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "RMSE": float(np.sqrt(np.mean(erro**2))),
        "MAE": float(np.mean(np.abs(erro))),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "vies": float(np.mean(erro)),
    }


def comparar_modelos(catalogo, X, y, grupos, n_divisoes: int = 4) -> pd.DataFrame:
    """Compara os modelos nas duas divisoes, lado a lado."""
    linhas = []
    for nome, fabrica in catalogo.items():
        m = fabrica()
        aleatorio = metricas(y, previsoes_cv(m, X, y, None, n_divisoes))
        por_lote = metricas(y, previsoes_cv(m, X, y, grupos, n_divisoes))
        linhas.append(
            {
                "modelo": nome,
                "RMSE_aleatorio": aleatorio["RMSE"],
                "R2_aleatorio": aleatorio["R2"],
                "RMSE_por_lote": por_lote["RMSE"],
                "R2_por_lote": por_lote["R2"],
            }
        )
    return pd.DataFrame(linhas).sort_values("RMSE_por_lote").reset_index(drop=True)


def erro_por_lote(y, p, grupos) -> pd.DataFrame:
    """RMSE e vies em cada lote, com o lote fora do treino.

    E aqui que o efeito de lote aparece: se um lote tem vies grande e os
    outros nao, o modelo nao esta errando por acaso, esta errando aquele lote.
    """
    d = pd.DataFrame({"y": y, "p": p, "lote": grupos})
    return (
        d.groupby("lote")
        .apply(lambda g: pd.Series({"n": len(g), **metricas(g["y"], g["p"])}), include_groups=False)
        .round(3)
        .reset_index()
    )


def cobertura(y, media, desvio, k: float = 1.96) -> float:
    """Fracao das medidas dentro de media +- k*desvio.

    Com k = 1,96 o alvo e 95%. Bem abaixo disso, a incerteza esta subestimada
    e nao se deve confiar na barra para decidir o proximo experimento.
    """
    y, media, desvio = map(lambda a: np.asarray(a, float), (y, media, desvio))
    dentro = np.abs(y - media) <= k * np.maximum(desvio, 1e-12)
    return float(np.mean(dentro))


def calibrar_incerteza(
    X, y, grupos, fabrica, n_divisoes: int = 4, k: float = 1.96
) -> tuple[float, float, float]:
    """Acha o fator que leva a cobertura observada para perto de 95%.

    O fator sai de divisoes por lote, nao do conjunto de treino inteiro: a
    pergunta e quanto a barra erra em um lote novo.

    Devolve (fator, cobertura antes, cobertura depois).
    """
    cv = GroupKFold(n_splits=n_divisoes)
    medias = np.zeros(len(y))
    desvios = np.zeros(len(y))
    for treino, teste in cv.split(X, y, groups=grupos):
        c = ComitiveIncerteza(fabrica=fabrica)
        c.fit(X.iloc[treino], np.asarray(y)[treino])
        m, s = c._bruto(X.iloc[teste])
        medias[teste], desvios[teste] = m, s

    antes = cobertura(y, medias, desvios, k)
    # Fator que coloca o quantil 95% dos erros padronizados em k.
    z = np.abs(np.asarray(y, float) - medias) / np.maximum(desvios, 1e-12)
    fator = float(np.quantile(z, 0.95) / k)
    fator = float(np.clip(fator, 0.1, 50.0))
    depois = cobertura(y, medias, desvios * fator, k)
    return fator, antes, depois
