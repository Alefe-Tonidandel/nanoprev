"""Carregamento e limpeza da tabela."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .simulate import FATORES, RESPOSTAS


class ErroDeDados(ValueError):
    pass


def carregar(caminho: str | Path) -> pd.DataFrame:
    """Le o CSV e confere o que o resto do codigo supoe sobre ele.

    Falhar aqui e melhor do que treinar um modelo sobre uma tabela errada e
    so desconfiar quando o resultado sair estranho.
    """
    d = pd.read_csv(caminho)

    faltando = [c for c in [*FATORES, *RESPOSTAS, "lote"] if c not in d.columns]
    if faltando:
        raise ErroDeDados(f"colunas ausentes no CSV: {faltando}")

    for c in [*FATORES, *RESPOSTAS]:
        if not pd.api.types.is_numeric_dtype(d[c]):
            raise ErroDeDados(f"a coluna '{c}' deveria ser numerica")

    if d[RESPOSTAS].isna().any().any():
        raise ErroDeDados(
            "ha respostas ausentes; decida explicitamente se descarta essas "
            "linhas antes de treinar (este projeto nao imputa resposta)"
        )

    if (d["eficiencia"] < 0).any() or (d["eficiencia"] > 100).any():
        raise ErroDeDados("eficiencia fora de 0-100%")

    return d


def resumo_ausentes(d: pd.DataFrame) -> pd.DataFrame:
    """Quantos valores faltam em cada fator, em numero e em porcentagem."""
    n = len(d)
    contagem = d[FATORES].isna().sum()
    return pd.DataFrame(
        {"ausentes": contagem, "porcentagem": (100.0 * contagem / n).round(2)}
    ).sort_values("ausentes", ascending=False)


def matrizes(d: pd.DataFrame, resposta: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Devolve (X, y, grupos de lote) para uma resposta."""
    if resposta not in RESPOSTAS:
        raise ErroDeDados(f"resposta desconhecida: {resposta!r}")
    return d[FATORES].copy(), d[resposta].to_numpy(), d["lote"].to_numpy()
