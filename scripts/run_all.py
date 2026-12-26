"""Roda a analise completa e grava tabelas, figuras e resultados.md.

    python scripts/run_all.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from nanoprev import active, data, models, pareto, validate  # noqa: E402
from nanoprev.models import ComitiveIncerteza  # noqa: E402
from nanoprev.simulate import FATORES, escrever_csv, valores_verdadeiros  # noqa: E402

FIGS = RAIZ / "figs"
DADOS = RAIZ / "data"
COR = {"aleatorio": "#7a8793", "incerteza": "#0a7d6e"}


def figura(nome: str):
    FIGS.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGS / nome, dpi=140, bbox_inches="tight")
    plt.close()


def main() -> int:
    DADOS.mkdir(exist_ok=True)
    escrever_csv(DADOS / "nanoformulacoes.csv")
    d = data.carregar(DADOS / "nanoformulacoes.csv")
    linhas = [f"# Resultados\n", f"Gerado por `scripts/run_all.py`. Amostras: {len(d)}.\n"]

    linhas.append("## Valores ausentes\n")
    linhas.append(data.resumo_ausentes(d).to_markdown() + "\n")

    tabelas: dict[str, pd.DataFrame] = {}
    comites: dict[str, ComitiveIncerteza] = {}

    for resposta, unidade in (("potencial_zeta", "mV"), ("eficiencia", "%")):
        X, y, grupos = data.matrizes(d, resposta)
        linhas.append(f"\n## {resposta} ({unidade})\n")

        tabela = validate.comparar_modelos(models.CATALOGO, X, y, grupos)
        tabelas[resposta] = tabela
        linhas.append(tabela.round(3).to_markdown(index=False) + "\n")

        melhor = tabela.loc[0, "modelo"]
        fabrica = models.CATALOGO[melhor]
        linhas.append(f"\nMelhor na validacao por lote: **{melhor}**.\n")

        p = validate.previsoes_cv(fabrica(), X, y, grupos)
        linhas.append("\n### Erro por lote (lote fora do treino)\n")
        linhas.append(validate.erro_por_lote(y, p, grupos).to_markdown(index=False) + "\n")

        fator, antes, depois = validate.calibrar_incerteza(X, y, grupos, fabrica)
        linhas.append(
            f"\n### Incerteza\n\nCobertura de 95% antes de calibrar: "
            f"**{antes:.1%}**. Fator aplicado: **{fator:.2f}**. Depois: **{depois:.1%}**.\n"
        )

        c = ComitiveIncerteza(fabrica=fabrica)
        c.fit(X, y)
        c.escala_ = fator
        comites[resposta] = c

        plt.figure(figsize=(5, 5))
        plt.scatter(y, p, s=18, alpha=0.7, color="#0b2340", edgecolor="none")
        lim = [min(y.min(), p.min()), max(y.max(), p.max())]
        plt.plot(lim, lim, "--", color="#c96a2b", lw=1.2)
        plt.xlabel(f"medido ({unidade})")
        plt.ylabel(f"previsto ({unidade})")
        plt.title(f"{resposta}: validacao por lote ({melhor})")
        plt.grid(alpha=0.25)
        figura(f"paridade_{resposta}.png")

    # Aprendizagem ativa, na resposta de eficiencia.
    X, y, grupos = data.matrizes(d, "eficiencia")
    treino = grupos != "L4"
    curvas = active.comparar(
        X[treino].reset_index(drop=True),
        y[treino],
        X[~treino].reset_index(drop=True),
        y[~treino],
    )
    curvas.to_csv(RAIZ / "data" / "curva_aprendizagem_ativa.csv", index=False)
    linhas.append("\n## Aprendizagem ativa (eficiencia, teste no lote L4)\n")
    linhas.append(curvas.round(3).to_markdown(index=False) + "\n")

    plt.figure(figsize=(6.5, 4.2))
    for estrategia, g in curvas.groupby("estrategia"):
        plt.plot(g["n_experimentos"], g["RMSE_medio"], "-o", ms=4, color=COR[estrategia], label=estrategia)
        plt.fill_between(
            g["n_experimentos"],
            g["RMSE_medio"] - g["RMSE_desvio"],
            g["RMSE_medio"] + g["RMSE_desvio"],
            color=COR[estrategia],
            alpha=0.15,
        )
    plt.xlabel("experimentos usados")
    plt.ylabel("RMSE no lote nunca visto (%)")
    plt.title("Escolher por incerteza vs sortear")
    plt.legend()
    plt.grid(alpha=0.25)
    figura("aprendizagem_ativa.png")

    # Fronteira de Pareto.
    frente = pareto.buscar(comites["potencial_zeta"], comites["eficiencia"])
    frente.to_csv(RAIZ / "data" / "fronteira_pareto.csv", index=False)
    linhas.append("\n## Fronteira de Pareto prevista\n")
    linhas.append(
        f"{len(frente)} formulacoes nao dominadas entre 4000 candidatos. "
        "As dez de maior eficiencia:\n\n"
    )
    linhas.append(frente.head(10).round(2).to_markdown(index=False) + "\n")

    verdade = valores_verdadeiros(frente[FATORES])
    erro_ef = float(np.sqrt(np.mean((frente["eficiencia_prev"] - verdade["eficiencia"]) ** 2)))
    erro_z = float(
        np.sqrt(np.mean((frente["potencial_zeta_prev"] - verdade["potencial_zeta"]) ** 2))
    )
    linhas.append(
        "\nComo os dados sao simulados, da para conferir a fronteira contra o gerador: "
        f"RMSE de {erro_ef:.2f} pontos percentuais na eficiencia e {erro_z:.2f} mV no zeta. "
        "Com dados reais isso so se saberia fazendo os experimentos propostos.\n"
    )

    rng = np.random.default_rng(7)
    from nanoprev.simulate import amostrar_fatores

    C = amostrar_fatores(1500, rng)
    z, _ = comites["potencial_zeta"].prever_com_incerteza(C)
    e, _ = comites["eficiencia"].prever_com_incerteza(C)
    plt.figure(figsize=(6.2, 4.6))
    plt.scatter(np.abs(z), e, s=12, alpha=0.35, color="#9aa6b2", edgecolor="none", label="candidatos")
    plt.scatter(
        frente["zeta_absoluto"], frente["eficiencia_prev"], s=34, color="#c96a2b", label="fronteira"
    )
    plt.xlabel("|potencial zeta| previsto (mV)")
    plt.ylabel("eficiencia prevista (%)")
    plt.title("As duas respostas competem entre si")
    plt.legend()
    plt.grid(alpha=0.25)
    figura("pareto.png")

    (RAIZ / "resultados.md").write_text("\n".join(linhas), encoding="utf-8")
    print("resultados.md, data/ e figs/ atualizados")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
