"""Aprendizagem ativa: qual experimento fazer em seguida.

A ideia: em vez de sortear a proxima formulacao, escolher aquela em que o
modelo esta menos seguro. Se a incerteza for informativa, o erro cai mais
rapido por experimento.

O ganho so e real se comparado com o sorteio, repetido com varias sementes.
Uma unica corrida pode favorecer qualquer uma das duas por acaso.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import ComitiveIncerteza, floresta
from .validate import metricas


def _erro(modelo, X, y) -> float:
    return metricas(y, modelo.predict(X))["RMSE"]


def uma_corrida(
    X,
    y,
    estrategia: str,
    n_inicial: int,
    n_rodadas: int,
    por_rodada: int,
    semente: int,
    fabrica=floresta,
    teste=None,
) -> list[float]:
    """Roda uma campanha e devolve o RMSE no teste apos cada rodada."""
    rng = np.random.default_rng(semente)
    X_teste, y_teste = teste

    disponiveis = np.arange(len(y))
    rotulados = rng.choice(disponiveis, size=n_inicial, replace=False)
    pool = np.setdiff1d(disponiveis, rotulados)

    curva = []
    for _ in range(n_rodadas + 1):
        c = ComitiveIncerteza(fabrica=fabrica, semente=semente)
        c.fit(X.iloc[rotulados], np.asarray(y)[rotulados])
        curva.append(_erro(c, X_teste, y_teste))

        if len(pool) < por_rodada:
            break
        if estrategia == "incerteza":
            _, desvio = c.prever_com_incerteza(X.iloc[pool])
            escolhidos = pool[np.argsort(desvio)[-por_rodada:]]
        elif estrategia == "aleatorio":
            escolhidos = rng.choice(pool, size=por_rodada, replace=False)
        else:
            raise ValueError(f"estrategia desconhecida: {estrategia!r}")
        rotulados = np.concatenate([rotulados, escolhidos])
        pool = np.setdiff1d(pool, escolhidos)

    return curva


def comparar(
    X,
    y,
    X_teste,
    y_teste,
    n_inicial: int = 30,
    n_rodadas: int = 8,
    por_rodada: int = 10,
    sementes: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
) -> pd.DataFrame:
    """Curva media das duas estrategias, com desvio-padrao entre as sementes."""
    linhas = []
    for estrategia in ("aleatorio", "incerteza"):
        corridas = [
            uma_corrida(
                X, y, estrategia, n_inicial, n_rodadas, por_rodada, s, teste=(X_teste, y_teste)
            )
            for s in sementes
        ]
        M = np.array(corridas)
        for i in range(M.shape[1]):
            linhas.append(
                {
                    "estrategia": estrategia,
                    "n_experimentos": n_inicial + i * por_rodada,
                    "RMSE_medio": float(M[:, i].mean()),
                    "RMSE_desvio": float(M[:, i].std(ddof=1)),
                }
            )
    return pd.DataFrame(linhas)
