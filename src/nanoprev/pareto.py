"""Otimizacao multiobjetivo: dois alvos que brigam entre si.

Queremos ao mesmo tempo:
    eficiencia de incorporacao alta
    |potencial zeta| alto (suspensao mais estavel)

Em geral nao existe uma formulacao que seja a melhor nas duas coisas. O que
existe e um conjunto de formulacoes em que melhorar uma exige piorar a outra:
a fronteira de Pareto. Escolher um ponto dessa fronteira e decisao de quem faz
o experimento, nao do algoritmo.

Aqui a busca e por amostragem aleatoria no espaco de fatores. Com cinco
fatores e um modelo barato de avaliar isso basta; para espacos maiores o
caminho usual e um algoritmo evolutivo (NSGA-II).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .simulate import FATORES, amostrar_fatores


def fronteira(objetivos: np.ndarray) -> np.ndarray:
    """Indices nao dominados, supondo que MAIOR e melhor nas duas colunas.

    Um ponto e dominado quando existe outro melhor ou igual em tudo e
    estritamente melhor em algo.
    """
    o = np.asarray(objetivos, float)
    n = len(o)
    mantidos = np.ones(n, dtype=bool)
    for i in range(n):
        if not mantidos[i]:
            continue
        domina_i = np.all(o >= o[i], axis=1) & np.any(o > o[i], axis=1)
        if domina_i.any():
            mantidos[i] = False
    return np.flatnonzero(mantidos)


def buscar(
    modelo_zeta,
    modelo_eficiencia,
    n_candidatos: int = 4000,
    semente: int = 7,
    incerteza_maxima: float | None = None,
) -> pd.DataFrame:
    """Propoe formulacoes na fronteira de Pareto prevista.

    Com `incerteza_maxima`, descarta candidatos em que o modelo esta inseguro
    demais. Sem isso, a fronteira tende a se encher de extrapolacoes: pontos
    onde a previsao e otima justamente porque nao ha dado por perto.
    """
    rng = np.random.default_rng(semente)
    C = amostrar_fatores(n_candidatos, rng)

    zeta, s_zeta = modelo_zeta.prever_com_incerteza(C)
    eficiencia, s_ef = modelo_eficiencia.prever_com_incerteza(C)

    d = C.copy()
    d["potencial_zeta_prev"] = zeta
    d["eficiencia_prev"] = eficiencia
    d["incerteza_zeta"] = s_zeta
    d["incerteza_eficiencia"] = s_ef

    if incerteza_maxima is not None:
        confiaveis = (s_zeta <= incerteza_maxima) & (s_ef <= incerteza_maxima)
        d = d[confiaveis].reset_index(drop=True)
        if d.empty:
            raise ValueError("nenhum candidato abaixo do limite de incerteza")

    objetivos = np.column_stack([np.abs(d["potencial_zeta_prev"]), d["eficiencia_prev"]])
    d = d.iloc[fronteira(objetivos)].copy()
    d["zeta_absoluto"] = d["potencial_zeta_prev"].abs()
    colunas = [
        *FATORES,
        "potencial_zeta_prev",
        "zeta_absoluto",
        "eficiencia_prev",
        "incerteza_zeta",
        "incerteza_eficiencia",
    ]
    return d[colunas].sort_values("eficiencia_prev", ascending=False).reset_index(drop=True)
