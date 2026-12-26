# nanoprev

Previsão de propriedades de nanoformulações a partir de dados tabulares pequenos, com
**validação por lote**, **incerteza calibrada**, **aprendizagem ativa** e **fronteira de Pareto**.

> **Os dados deste repositório são simulados.** Nenhum valor veio de bancada. Eles saem de
> `src/nanoprev/simulate.py`, a partir de equações que escrevi. Não reproduzem nenhum sistema
> químico real e não servem para tirar conclusão química nenhuma.
>
> Isso é uma escolha, não uma limitação acidental: como a resposta certa é conhecida, dá para
> verificar se a incerteza estimada está calibrada e se a aprendizagem ativa realmente ajuda —
> duas coisas que não se consegue checar quando só existe o conjunto real. Para usar com dados
> de verdade, troque `simulate.py` por um leitor de CSV; o resto do código não muda.

## O problema

Cinco fatores de formulação (pH, força iônica, razão de polímero, tempo de sonicação,
temperatura) e duas respostas que competem entre si:

| Resposta | Unidade | O que se quer |
|---|---|---|
| `potencial_zeta` | mV | `\|zeta\|` alto, indicando suspensão mais estável |
| `eficiencia` | % | alta, ou seja, mais ativo incorporado |

São 240 amostras, repartidas em quatro lotes, com ruído de medida, deslocamento por lote e
cerca de 6% de valores ausentes nos fatores.

## As quatro decisões que importam

### 1. Validar por lote, não por sorteio

Sortear linhas responde "o modelo acerta amostras dos mesmos lotes que ele já viu?". Quem vai
preparar um lote novo precisa de outra resposta, e ela sai do `GroupKFold` por lote. A diferença
entre as duas mede o quanto o modelo está apoiado no lote.

| Resposta | RMSE sorteio | RMSE por lote |
|---|---|---|
| potencial_zeta (mV) | 3,82 | 4,23 |
| eficiencia (%) | 6,32 | 7,25 |

O sorteio é otimista nas duas respostas. O erro por lote também não é parecido entre os lotes:
na eficiência, o lote L3 sai com viés de +8,2 pontos percentuais e o L2 com −5,7. O modelo não
está errando ao acaso, está errando o lote — exatamente o deslocamento que o gerador introduziu.

### 2. O modelo mais simples ganhou

| modelo | RMSE por lote (eficiência) | R² por lote |
|---|---|---|
| **quadrático (DoE)** | **7,25** | **0,645** |
| floresta aleatória | 7,52 | 0,617 |
| linear | 8,49 | 0,513 |
| rede neural | 11,95 | 0,035 |
| média (referência) | 12,87 | −0,12 |

Regressão com termos quadráticos e interações — o modelo clássico de planejamento de
experimentos — venceu a floresta e a rede neural. Com algumas centenas de amostras e cinco
fatores, uma rede neural tem parâmetros demais para dados de menos. Incluí a rede justamente
para medir isso, e não para enfeitar o repositório. A referência `média` está ali para mostrar
o piso: um modelo precisa ao menos superar "chutar sempre a média".

### 3. A incerteza do comitê vinha errada, e por muito

A incerteza é o desvio-padrão entre oito modelos treinados em reamostragens. Medindo quantas
medidas caíram dentro de ±1,96 desvio em lotes nunca vistos:

| Resposta | Cobertura antes | Fator | Cobertura depois |
|---|---|---|---|
| potencial_zeta | 36,7% | 6,04 | 95,0% |
| eficiencia | 31,2% | 5,37 | 95,0% |

O alvo era 95% e o comitê entregava cerca de um terço disso. A razão é que a discordância entre
membros mede só a falta de dados naquela região; ela ignora o ruído experimental e o
deslocamento de lote. Sem a correção, a barra de erro passaria uma confiança que o modelo não
tem — e seria justamente ela a guiar a escolha do próximo experimento. O fator é estimado em
lotes fora do treino, pelo `validate.calibrar_incerteza`.

### 4. A aprendizagem ativa não ajudou aqui

![curva de aprendizagem ativa](figs/aprendizagem_ativa.png)

Escolher o próximo experimento pela maior incerteza **não** superou o sorteio, em oito sementes.
Com 110 experimentos, o sorteio ficou em 6,05 ± 0,23 de RMSE e a escolha por incerteza em
6,25 ± 0,22. As faixas se sobrepõem o tempo todo.

Esse resultado é o esperado quando se usa incerteza pura: a estratégia corre para os cantos do
espaço de fatores, onde o modelo discorda mais, e gasta experimentos em regiões extremas que
pouco melhoram a previsão no resto. O caminho usual é equilibrar incerteza e representatividade
(amostragem por diversidade, ou critérios como o esperado ganho de informação).

Deixei o resultado negativo no repositório porque ele é a conclusão que os dados sustentam.
A comparação com o sorteio é o que torna a afirmação verificável; sem ela, qualquer curva
descendente pareceria um sucesso.

### 5. Duas respostas que não melhoram juntas

![fronteira de Pareto](figs/pareto.png)

Entre 4000 candidatos, 8 formulações ficaram na fronteira de Pareto: nenhuma delas pode melhorar
em eficiência sem perder estabilidade. Escolher um ponto da fronteira é decisão de quem faz o
experimento, não do algoritmo.

A busca aceita um limite de incerteza (`incerteza_maxima`). Sem ele, a fronteira se enche de
extrapolações: pontos cuja previsão é ótima justamente porque não há dado por perto.

Como os dados são simulados, dá para conferir a fronteira contra o gerador: RMSE de 3,85 pontos
percentuais na eficiência e 1,78 mV no zeta. Com dados reais, isso só se saberia fazendo os
experimentos propostos.

## Como rodar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                      # 17 testes, poucos segundos
python scripts/run_all.py   # refaz dados, figuras e resultados.md (alguns minutos)
```

`resultados.md` traz todas as tabelas acima geradas do zero, inclusive as que não couberam aqui.

## Estrutura

```
src/nanoprev/
  simulate.py   gerador dos dados sintéticos (as equações ficam todas aqui)
  data.py       leitura e verificações da tabela
  models.py     modelos e comitê com incerteza
  validate.py   validação por lote, erro por lote, calibração da incerteza
  active.py     aprendizagem ativa vs sorteio
  pareto.py     fronteira de Pareto
scripts/run_all.py
tests/          pytest, sem rede
```

## O que os testes cobrem

Imputação dentro do pipeline (imputar antes de dividir vaza o teste para o treino), lotes que
não se misturam no `GroupKFold`, incerteza que cresce fora da região treinada, fronteira de
Pareto em caso conhecido e com empates, e a tabela rejeitada quando falta coluna, falta resposta
ou a eficiência sai de 0–100%.

## Limitações

- Dados simulados; as equações são invenção minha e não modelam química real.
- Os valores ausentes são sorteados ao acaso (MCAR). Em dados reais a ausência costuma depender
  da própria medida, e imputar pela mediana deixa de bastar.
- Quatro lotes é pouco para estimar o efeito de lote com segurança; um modelo de efeitos
  mistos seria mais adequado que a correção por fator único.
- A calibração usa um fator multiplicativo único, igual em todo o espaço de fatores. O certo
  seria deixá-lo variar com a região.
- A busca de Pareto é por amostragem aleatória. Com mais fatores, caberia um algoritmo
  evolutivo (NSGA-II).

## Autoria

Álefe Tonidandel — Ciência da Computação, UFOP.
