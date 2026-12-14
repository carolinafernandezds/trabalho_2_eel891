# Precificação de Imóveis Urbanos em Recife (Real Estate Price Regression)

Projeto ponta a ponta de **Aprendizado de Máquina em dados tabulares** para estimação do preço de venda (`preco`) de imóveis urbanos situados majoritariamente na cidade do Recife (PE). A partir de 19 atributos de localização (`bairro`), tipologia (`tipo`), anunciante (`tipo_vendedor`), dimensões físicas (`quartos`, `suites`, `vagas`, `area_util`, `area_extra`) e amenidades (`diferenciais` e 10 indicadores binários) de 4.683 anúncios de treinamento (4.679 válidos após limpeza de 4 erros grosseiros de digitação no alvo) e 2.000 imóveis de avaliação, o sistema minimiza a métrica oficial **RMSPE** (*Root Mean Square Percentage Error*).

## Visão Geral da Solução

O fluxo experimental foi estruturado em **três rodadas iterativas orientadas à análise de erros**, com foco em reprodutibilidade, rigor estatístico e **zero vazamento de dados (*data leakage*)**, encapsulando limpeza, engenharia de atributos, codificadores e modelos em transformadores compatíveis com `Pipeline` e `ColumnTransformer` do `scikit-learn`:

- **Análise Exploratória (EDA) e Saneamento Forense:**
  - Remoção de 4 erros inequívocos de digitação no alvo (`R$ 750` e `R$ 65M–630M`), além da filtragem estritamente dentro do `.fit()` de 2 erros de digitação `10×` ocultos (`> R$ 30.000/m²`).
  - Correção determinística da omissão do ponto decimal (`10×`) em `area_util` para apartamentos (`area_util / quartos > 200`, separação limpa de 100% sem usar o alvo, corrigindo 21 imóveis no treino e 3 no teste) e saneamento de contaminação de `area_extra > 300` em apartamentos.
  - Validação Adversarial (`ROC AUC = 0,5060`) confirmando ausência de *covariate shift* global entre treino e teste.
- **Alinhamento Matemático ao RMSPE e Engenharia de Atributos (V1 → V5):**
  - Alinhamento exato da função de custo ao RMSPE via ponderação `1/y²`, modelagem de `R$/m²` ponderada por `1/(y/A)²` e funções objetivo customizadas **Pseudo-Huber RMSPE** (`δ = 0,50`) e **Log-RMSPE** em espaço logarítmico centralizado (redução de `> 4,0 p.p.` frente ao MSE bruto).
  - **Camada Espacial Real de Recife (69/69 bairros):** coordenadas `(lat, lon, RPA)` dos 66 bairros do treino e dos 3 bairros inéditos do teste (`Beberibe`, `Fundao`, `Ibura`), distâncias à orla, Parque da Jaqueira, Centro e UFPE, *prior* espacial por kernel gaussiano (*leave-one-bairro-out*) e *Comparable Sales* espaciais (`SpatialComps_V4`).
  - **Três representações especializadas:** `V5-Compact` (codificador hierárquico espacial sem KNN interno + impressão digital de planta exata, líder em Boa Viagem), `V5-TE` (com `SpatialComps` e dispersão intra-planta, líder nos demais bairros) e `V5-Pure` (zero *Target Encoding*, frequências não supervisionadas e sinal arquitetônico `area % 5 / % 10`).
  - Área efetiva para `Casa` (`area_eff = area_fix + 0,35 * area_extra`) e arquitetura **`GAM + Residual Boosting`** (`SmoothElasticityGAM` + `XGBoost`/`CatBoost` residuais) eliminando o teto artificial no alto luxo e em grandes terrenos.
- **Benchmark, Validação e Conformalized Quantile Regression (CQR):**
  - Benchmark inicial de **26 algoritmos *baseline*** (lineares, SVM, KNN, árvore, *bagging*, *gradient boosting* e MLP), estudo de ablação e validação rigorosa em `StratifiedKFold(10)`, `NoDup_OOF` e `GroupKFold(5)` por assinatura de edifício.
  - Replicação empírica de **Regressão Quantílica Conformalizada (CQR)** (Romano et al., 2019; Manokhin) em modelos de 9 quantis no `LightGBM`: eliminação de `24,5%–28,4%` de *quantile crossing* para `0,0%`, correção exata da subcobertura fora da amostra (`80,9% → 89,9%` em 90% nominal) e queda direta do RMSPE *raw* de `0,21237` para `0,21006`.
- **Ensemble Final e Meta-Learner Heterocedástico Bayes-Ótimo:**
  - Combinação de **31 sinais *out-of-fold*** (28 arquiteturas diversas de `XGBoost` com CUDA, `LightGBM`, `CatBoost`, `ExtraTrees`, `Laplacian SVR`, `Kernel Ridge`, `GAM-Residual`, `SpatialComps` e `9-Quantis CQR`) via **Meta-Learner em 2 Estágios**: `Non-Neg Log-NNLS` (`w_j >= 0`) + camada de decisão Bayesiana heterocedástica guiada pelas larguras conformais CQR e incerteza local (`CV-Bagging 10-fold` 65% + `Refit` 35%).

## Principais Resultados

| Etapa | Estratégia | RMSPE CV | OOF Global | MedAPE |
|---|---|---:|---:|---:|
| Baseline trivial (5-fold CV) | `DummyRegressor (mediana)` | 0,6262 | — | — |
| Árvore sem alinhamento ao RMSPE (5-fold CV) | `ExtraTrees (MSE bruto)` | 0,2646 | — | — |
| Alinhamento `1/y²` / `R$/m²` (5-fold CV) | `XGBoost (R$/m², V2)` | 0,2219 ± 0,0057 | — | — |
| Rodada 1 — 1ª submissão (10-fold CV, 14 modelos) | `Blending NNLS (V1/V2)` | 0,20971 ± 0,01122 | 0,21001 | 12,01% |
| Rodada 2 — 2ª submissão (10-fold CV, 22 modelos) | `NNLS + PP-6 (V1/V2/V3)` | 0,20604 ± 0,01319 | 0,20646 | 11,84% |
| Melhor modelo individual (Rodada 3, 10-fold CV) | `LGB_Compact_ET_Huber_V5` | — | 0,20932 | — |
| **Ensemble Final — Rodada 3 (31 sinais, 10-fold CV)** | **Non-Neg Log-NNLS + CQR-Hetero** | **0,20336 ± 0,01345** | **0,20381** | **11,41%** |

> Em avaliação no conjunto de teste da competição no Kaggle, a evolução iterativa reduziu o RMSPE no *Public Leaderboard* de **0,2184** (11º lugar, Rodada 1) para **0,2157** (10º lugar, Rodada 2) e atingiu **0,2115** na Rodada 3 (**5º lugar geral**, a apenas 0,0028 do 1º colocado `0,2087`).

## Estrutura do Projeto

```text
.
├── trabalho_2_eel891.ipynb   # Notebook completo (EDA, 3 rodadas experimentais, gráficos e submissão)
├── requirements.txt          # Dependências Python
├── submissao_trabalho2.csv   # Previsões finais validadas (Rodada 3 — 5º lugar LB)
├── data/                     # Base de dados, descrição dos campos e exemplo de submissão
└── trabalho2_eel891.pdf          # Relatório técnico completo em LaTeX
```

## Tecnologias Utilizadas

- **Python 3.11**
- **Manipulação e Visualização:** `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`
- **Modelagem:** `scikit-learn`, `XGBoost` (com aceleração CUDA em GPU NVIDIA e *fallback* para CPU), `LightGBM`, `CatBoost`, `joblib`
- **Documentação:** Jupyter Notebook e LaTeX

## Como Executar

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Abra `trabalho_2_eel891.ipynb` no Jupyter / VS Code (ou no Kaggle Notebook) e execute **Restart & Run All**. O notebook detecta automaticamente o ambiente (local ou Kaggle) e a disponibilidade de GPU NVIDIA.
