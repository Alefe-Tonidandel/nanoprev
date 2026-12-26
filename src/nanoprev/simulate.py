"""Gerador do conjunto de dados sintético.

Os dados deste repositório NÃO são experimentais: são produzidos por este
módulo, a partir de equações escolhidas por mim. A vantagem é que a resposta
certa é conhecida, o que permite verificar se a incerteza estimada está
calibrada e se a aprendizagem ativa realmente ajuda — coisas que não dá para
checar quando só se tem o conjunto real.

As equações são inventadas e não reproduzem nenhum sistema químico real.
Com dados experimentais de verdade, troca-se este módulo por um leitor de CSV;
o resto do código não muda.

Fatores (entradas)
    ph              5.0 - 9.0
    forca_ionica    0.01 - 0.30 mol/L
    razao_polimero  0.5 - 5.0 (massa de polímero / massa de ativo)
    tempo_sonicacao 1 - 20 min
    temperatura     25 - 60 graus Celsius

Respostas (saídas)
    potencial_zeta  mV; |zeta| alto indica suspensão mais estável
    eficiencia      % de ativo incorporado (0 - 100)

Efeito de lote: cada lote recebe um deslocamento constante nas duas respostas,
imitando variações entre matérias-primas e dias de bancada. É isso que torna a
validação por lote (GroupKFold) diferente da validação aleatória.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FATORES = ["ph", "forca_ionica", "razao_polimero", "tempo_sonicacao", "temperatura"]
RESPOSTAS = ["potencial_zeta", "eficiencia"]

LIMITES = {
    "ph": (5.0, 9.0),
    "forca_ionica": (0.01, 0.30),
    "razao_polimero": (0.5, 5.0),
    "tempo_sonicacao": (1.0, 20.0),
    "temperatura": (25.0, 60.0),
}

# Desvio-padrão do ruido experimental de cada resposta.
RUIDO = {"potencial_zeta": 2.5, "eficiencia": 3.0}

# Deslocamento fixo por lote (mV, pontos percentuais).
EFEITO_LOTE = {
    "L1": (0.0, 0.0),
    "L2": (-3.5, 4.0),
    "L3": (2.0, -5.5),
    "L4": (-1.0, 1.5),
}


def _zeta_verdadeiro(d: pd.DataFrame) -> np.ndarray:
    """Potencial zeta, em mV, sem ruido e sem efeito de lote."""
    # Ponto isoeletrico perto de pH 6,3: o sinal da carga muda ao redor dele.
    carga = -11.0 * (d["ph"] - 6.3)
    # Sal comprime a dupla camada eletrica: o efeito satura.
    blindagem = 1.0 / (1.0 + 7.0 * np.sqrt(d["forca_ionica"]))
    # Polimero adsorvido contribui com carga negativa, com saturacao.
    cobertura = -9.0 * d["razao_polimero"] / (1.2 + d["razao_polimero"])
    return (carga + cobertura) * blindagem - 2.0


def _eficiencia_verdadeira(d: pd.DataFrame) -> np.ndarray:
    """Eficiencia de incorporacao, em %, sem ruido e sem efeito de lote."""
    # Mais polimero incorpora mais ativo, com retorno decrescente.
    base = 74.0 * d["razao_polimero"] / (0.9 + d["razao_polimero"])
    # Sonicacao tem optimo: pouca nao dispersa, muita degrada o sistema.
    sonicacao = 13.0 * np.exp(-((d["tempo_sonicacao"] - 9.0) ** 2) / 26.0)
    # Temperatura alta prejudica, e o prejuizo cresce mais rapido no fim da faixa.
    temperatura = -0.011 * (d["temperatura"] - 25.0) ** 2
    # Interacao: o optimo de sonicacao rende menos quando ha pouco polimero.
    interacao = 0.9 * (d["razao_polimero"] - 2.0) * (d["tempo_sonicacao"] - 9.0) / 9.0
    return np.clip(base + sonicacao + temperatura + interacao, 0.0, 100.0)


def valores_verdadeiros(d: pd.DataFrame) -> pd.DataFrame:
    """Respostas sem ruido nem efeito de lote: o alvo que o modelo tenta aprender."""
    return pd.DataFrame(
        {"potencial_zeta": _zeta_verdadeiro(d), "eficiencia": _eficiencia_verdadeira(d)},
        index=d.index,
    )


def amostrar_fatores(n: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(
        {f: rng.uniform(*LIMITES[f], size=n) for f in FATORES}
    )


def gerar(
    n: int = 240,
    semente: int = 7,
    fracao_ausente: float = 0.06,
    lotes: tuple[str, ...] = tuple(EFEITO_LOTE),
) -> pd.DataFrame:
    """Gera o conjunto completo, com ruido, efeito de lote e valores ausentes.

    Os valores ausentes aparecem apenas nos fatores e de forma aleatoria
    (MCAR), que e a hipotese mais simples. Em dados reais a ausencia costuma
    depender da propria medida, e ai imputar pela mediana ja nao basta.
    """
    rng = np.random.default_rng(semente)
    d = amostrar_fatores(n, rng)
    d["lote"] = rng.choice(list(lotes), size=n)

    verdade = valores_verdadeiros(d)
    for resposta in RESPOSTAS:
        desvio = np.array([EFEITO_LOTE[l][RESPOSTAS.index(resposta)] for l in d["lote"]])
        ruido = rng.normal(0.0, RUIDO[resposta], size=n)
        d[resposta] = verdade[resposta] + desvio + ruido
    d["eficiencia"] = d["eficiencia"].clip(0.0, 100.0)

    # Buracos nos fatores, como acontece quando uma medida se perde.
    mascara = rng.random((n, len(FATORES))) < fracao_ausente
    for j, f in enumerate(FATORES):
        d.loc[mascara[:, j], f] = np.nan

    d.insert(0, "amostra", [f"A{i:03d}" for i in range(1, n + 1)])
    return d


def escrever_csv(caminho: str, **kwargs) -> pd.DataFrame:
    d = gerar(**kwargs)
    d.to_csv(caminho, index=False, float_format="%.4f")
    return d
