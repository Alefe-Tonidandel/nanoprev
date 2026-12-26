"""Testes da logica que nao depende de dados reais."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nanoprev import data, models, pareto, validate
from nanoprev.simulate import FATORES, RESPOSTAS, gerar, valores_verdadeiros


@pytest.fixture(scope="module")
def tabela() -> pd.DataFrame:
    return gerar(n=160, semente=3)


def test_gerador_respeita_limites_e_faixa(tabela):
    assert tabela["eficiencia"].between(0, 100).all()
    assert tabela[RESPOSTAS].notna().all().all(), "resposta nunca deve faltar"
    assert tabela["ph"].dropna().between(5.0, 9.0).all()


def test_gerador_e_reprodutivel():
    a, b = gerar(n=50, semente=11), gerar(n=50, semente=11)
    pd.testing.assert_frame_equal(a, b)
    assert not gerar(n=50, semente=12).equals(a)


def test_carregar_rejeita_coluna_ausente(tmp_path, tabela):
    caminho = tmp_path / "ruim.csv"
    tabela.drop(columns=["ph"]).to_csv(caminho, index=False)
    with pytest.raises(data.ErroDeDados, match="colunas ausentes"):
        data.carregar(caminho)


def test_carregar_rejeita_resposta_ausente(tmp_path, tabela):
    t = tabela.copy()
    t.loc[0, "eficiencia"] = np.nan
    caminho = tmp_path / "ruim.csv"
    t.to_csv(caminho, index=False)
    with pytest.raises(data.ErroDeDados, match="respostas ausentes"):
        data.carregar(caminho)


def test_carregar_rejeita_eficiencia_fora_da_faixa(tmp_path, tabela):
    t = tabela.copy()
    t.loc[0, "eficiencia"] = 140.0
    caminho = tmp_path / "ruim.csv"
    t.to_csv(caminho, index=False)
    with pytest.raises(data.ErroDeDados, match="fora de 0-100"):
        data.carregar(caminho)


def test_imputacao_acontece_dentro_do_pipeline(tabela):
    """O modelo precisa aceitar NaN; se nao aceitar, a imputacao escapou do pipeline."""
    X, y, _ = data.matrizes(tabela, "eficiencia")
    assert X.isna().any().any(), "o teste perde o sentido sem valores ausentes"
    m = models.floresta().fit(X, y)
    assert np.isfinite(m.predict(X)).all()


def test_metricas_de_previsao_perfeita():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = validate.metricas(y, y)
    assert m["RMSE"] == pytest.approx(0.0)
    assert m["R2"] == pytest.approx(1.0)


def test_modelo_bom_supera_a_media(tabela):
    X, y, grupos = data.matrizes(tabela, "eficiencia")
    ref = validate.metricas(y, validate.previsoes_cv(models.media(), X, y, grupos))["RMSE"]
    bom = validate.metricas(y, validate.previsoes_cv(models.floresta(), X, y, grupos))["RMSE"]
    assert bom < ref


def test_divisao_por_lote_nao_mistura_lotes(tabela):
    """Com GroupKFold, nenhuma linha do lote testado aparece no treino."""
    from sklearn.model_selection import GroupKFold

    X, y, grupos = data.matrizes(tabela, "eficiencia")
    for treino, teste in GroupKFold(n_splits=4).split(X, y, groups=grupos):
        assert not set(grupos[treino]) & set(grupos[teste])


def test_comite_da_incerteza_positiva_e_media_coerente(tabela):
    X, y, _ = data.matrizes(tabela, "eficiencia")
    c = models.ComitiveIncerteza(fabrica=models.floresta, n_membros=4).fit(X, y)
    media, desvio = c.prever_com_incerteza(X)
    assert (desvio >= 0).all()
    assert media == pytest.approx(c.predict(X))


def test_incerteza_cresce_fora_da_regiao_treinada():
    """Longe dos dados, o comite deve discordar mais."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({f: rng.uniform(0, 1, 120) for f in FATORES})
    y = X["ph"] * 3 + rng.normal(0, 0.1, 120)
    c = models.ComitiveIncerteza(fabrica=models.floresta, n_membros=6).fit(X, y)

    dentro = X.sample(40, random_state=1)
    fora = dentro.copy()
    fora["ph"] = 9.0  # fora da faixa vista no treino
    assert c.prever_com_incerteza(fora)[1].mean() > c.prever_com_incerteza(dentro)[1].mean()


def test_cobertura_entre_zero_e_um():
    y = np.array([0.0, 1.0, 2.0])
    assert validate.cobertura(y, y, np.ones(3)) == 1.0
    assert validate.cobertura(y, y + 100, np.ones(3)) == 0.0


def test_fronteira_de_pareto_em_caso_conhecido():
    # (2,2) domina (1,1); (3,0) e (0,3) sao extremos nao dominados.
    o = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 0.0], [0.0, 3.0]])
    assert sorted(pareto.fronteira(o)) == [1, 2, 3]


def test_fronteira_nao_descarta_pontos_empatados():
    o = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert len(pareto.fronteira(o)) == 2


def test_fronteira_nao_e_dominada_por_ninguem():
    rng = np.random.default_rng(5)
    o = rng.normal(size=(200, 2))
    frente = o[pareto.fronteira(o)]
    for p in frente:
        domina = np.all(o >= p, axis=1) & np.any(o > p, axis=1)
        assert not domina.any()


def test_busca_respeita_limite_de_incerteza(tabela):
    X, y, _ = data.matrizes(tabela, "eficiencia")
    cz = models.ComitiveIncerteza(fabrica=models.floresta, n_membros=4).fit(X, y)
    Xz, yz, _ = data.matrizes(tabela, "potencial_zeta")
    cs = models.ComitiveIncerteza(fabrica=models.floresta, n_membros=4).fit(Xz, yz)
    frente = pareto.buscar(cs, cz, n_candidatos=400, incerteza_maxima=50.0)
    assert (frente["incerteza_eficiencia"] <= 50.0).all()


def test_gerador_sem_ruido_e_deterministico(tabela):
    a = valores_verdadeiros(tabela[FATORES].fillna(1.0))
    b = valores_verdadeiros(tabela[FATORES].fillna(1.0))
    pd.testing.assert_frame_equal(a, b)
