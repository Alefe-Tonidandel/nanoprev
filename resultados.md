# Resultados

Gerado por `scripts/run_all.py`. Amostras: 240.

## Valores ausentes

|                 |   ausentes |   porcentagem |
|:----------------|-----------:|--------------:|
| tempo_sonicacao |         16 |          6.67 |
| temperatura     |         14 |          5.83 |
| ph              |         13 |          5.42 |
| forca_ionica    |         13 |          5.42 |
| razao_polimero  |         11 |          4.58 |


## potencial_zeta (mV)

| modelo     |   RMSE_aleatorio |   R2_aleatorio |   RMSE_por_lote |   R2_por_lote |
|:-----------|-----------------:|---------------:|----------------:|--------------:|
| quadratico |            3.816 |          0.508 |           4.234 |         0.394 |
| floresta   |            3.822 |          0.506 |           4.288 |         0.379 |
| linear     |            3.763 |          0.522 |           4.291 |         0.378 |
| rede       |            4.224 |          0.397 |           4.374 |         0.353 |
| media      |            5.472 |         -0.012 |           5.801 |        -0.137 |


Melhor na validacao por lote: **quadratico**.


### Erro por lote (lote fora do treino)

| lote   |   n |   RMSE |   MAE |     R2 |   vies |
|:-------|----:|-------:|------:|-------:|-------:|
| L1     |  52 |  4.083 | 3.404 |  0.32  | -2.338 |
| L2     |  60 |  5.43  | 4.687 | -0.075 |  4.468 |
| L3     |  62 |  4.364 | 3.622 |  0.228 | -3.064 |
| L4     |  66 |  2.711 | 2.148 |  0.645 |  0.807 |


### Incerteza

Cobertura de 95% antes de calibrar: **36.7%**. Fator aplicado: **6.04**. Depois: **95.0%**.


## eficiencia (%)

| modelo     |   RMSE_aleatorio |   R2_aleatorio |   RMSE_por_lote |   R2_por_lote |
|:-----------|-----------------:|---------------:|----------------:|--------------:|
| quadratico |            6.322 |          0.73  |           7.246 |         0.645 |
| floresta   |            6.725 |          0.694 |           7.522 |         0.617 |
| linear     |            7.828 |          0.586 |           8.488 |         0.513 |
| rede       |            9.415 |          0.401 |          11.949 |         0.035 |
| media      |           12.379 |         -0.036 |          12.871 |        -0.12  |


Melhor na validacao por lote: **quadratico**.


### Erro por lote (lote fora do treino)

| lote   |   n |   RMSE |   MAE |    R2 |   vies |
|:-------|----:|-------:|------:|------:|-------:|
| L1     |  52 |  5.499 | 4.243 | 0.795 |  0.237 |
| L2     |  60 |  7.338 | 6.024 | 0.473 | -5.65  |
| L3     |  62 |  9.478 | 8.333 | 0.308 |  8.207 |
| L4     |  66 |  5.812 | 4.856 | 0.732 | -1.968 |


### Incerteza

Cobertura de 95% antes de calibrar: **31.2%**. Fator aplicado: **5.37**. Depois: **95.0%**.


## Aprendizagem ativa (eficiencia, teste no lote L4)

| estrategia   |   n_experimentos |   RMSE_medio |   RMSE_desvio |
|:-------------|-----------------:|-------------:|--------------:|
| aleatorio    |               30 |        7.464 |         0.84  |
| aleatorio    |               40 |        6.917 |         0.621 |
| aleatorio    |               50 |        6.849 |         0.525 |
| aleatorio    |               60 |        6.649 |         0.598 |
| aleatorio    |               70 |        6.358 |         0.243 |
| aleatorio    |               80 |        6.193 |         0.132 |
| aleatorio    |               90 |        6.123 |         0.138 |
| aleatorio    |              100 |        6.25  |         0.223 |
| aleatorio    |              110 |        6.049 |         0.225 |
| incerteza    |               30 |        7.464 |         0.84  |
| incerteza    |               40 |        6.59  |         0.686 |
| incerteza    |               50 |        6.808 |         0.476 |
| incerteza    |               60 |        6.59  |         0.602 |
| incerteza    |               70 |        6.446 |         0.38  |
| incerteza    |               80 |        6.269 |         0.241 |
| incerteza    |               90 |        6.347 |         0.191 |
| incerteza    |              100 |        6.342 |         0.199 |
| incerteza    |              110 |        6.248 |         0.217 |


## Fronteira de Pareto prevista

8 formulacoes nao dominadas entre 4000 candidatos. As dez de maior eficiencia:


|   ph |   forca_ionica |   razao_polimero |   tempo_sonicacao |   temperatura |   potencial_zeta_prev |   zeta_absoluto |   eficiencia_prev |   incerteza_zeta |   incerteza_eficiencia |
|-----:|---------------:|-----------------:|------------------:|--------------:|----------------------:|----------------:|------------------:|-----------------:|-----------------------:|
| 8.81 |           0.06 |             4.75 |             14.28 |         25.05 |                -14.1  |           14.1  |             77.29 |            10.67 |                  10.73 |
| 8.77 |           0.01 |             4.61 |             10.64 |         31.32 |                -17.29 |           17.29 |             76.69 |             5.7  |                   9.88 |
| 8.88 |           0.03 |             3.96 |              8.84 |         33.59 |                -17.41 |           17.41 |             73.92 |             5.29 |                   7.35 |
| 8.97 |           0.04 |             3.45 |              5.81 |         38.04 |                -17.49 |           17.49 |             67.24 |             6.03 |                   6.1  |
| 8.79 |           0.02 |             4.59 |             18.72 |         32.53 |                -17.57 |           17.57 |             67.17 |            12.82 |                  12.25 |
| 8.97 |           0.02 |             3.44 |              6.89 |         41.11 |                -18.84 |           18.84 |             66.77 |             4.6  |                   5.25 |
| 8.84 |           0.02 |             4.72 |              8.96 |         48.78 |                -19.33 |           19.33 |             66.01 |             4.9  |                  12.62 |
| 8.91 |           0.03 |             4.78 |             17.36 |         58.47 |                -20.5  |           20.5  |             53.97 |             8.52 |                  23.56 |


Como os dados sao simulados, da para conferir a fronteira contra o gerador: RMSE de 3.85 pontos percentuais na eficiencia e 1.78 mV no zeta. Com dados reais isso so se saberia fazendo os experimentos propostos.
