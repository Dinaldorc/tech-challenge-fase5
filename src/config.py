"""Configuração central do pipeline.

Tudo que muda entre ambientes (catálogo, schema, nomes de tabela/modelo) e as
decisões que precisam ser fixadas ANTES do treino (alvo, features, quality gate)
fica aqui, versionado no Git. Nenhum segredo ou token deve ser colocado neste arquivo.
"""

# ---------------------------------------------------------------------------
# Unity Catalog (Free Edition cria por padrão o catálogo "workspace")
# ---------------------------------------------------------------------------
CATALOG = "workspace"
SCHEMA = "passos_magicos"
VOLUME = "raw"

VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
RAW_FILE_NAME = "BASE DE DADOS PEDE - DATATHON.xlsx"  # abas PEDE2022..PEDE2025

TABLE_BRONZE = f"{CATALOG}.{SCHEMA}.bronze_pede"
TABLE_SILVER = f"{CATALOG}.{SCHEMA}.silver_pede"
TABLE_FEATURES = f"{CATALOG}.{SCHEMA}.gold_features"
TABLE_QUALITY = f"{CATALOG}.{SCHEMA}.data_quality_report"
TABLE_INFERENCE_LOG = f"{CATALOG}.{SCHEMA}.inference_log"
# Tabela de inferência do endpoint (AI Gateway): grava toda chamada, inclusive as externas (cliente REST).
INFERENCE_TABLE_PREFIX = "endpoint_risco"
TABLE_ENDPOINT_PAYLOAD = f"{CATALOG}.{SCHEMA}.{INFERENCE_TABLE_PREFIX}_payload"
# client_request_id das chamadas feitas pelos próprios notebooks (já ficam no inference_log)
INTERNAL_REQUEST_IDS = ("smoke_test", "demo_nb03")

# ---------------------------------------------------------------------------
# MLflow / registro
# ---------------------------------------------------------------------------
EXPERIMENT_NAME = "/Shared/passos_magicos_risco"  # ajustar para /Users/<seu_usuario>/... se preferir
MODEL_NAME = f"{CATALOG}.{SCHEMA}.risco_acompanhamento"
CHAMPION_ALIAS = "champion"
PREVIOUS_ALIAS = "anterior"  # champion substituído no último deploy; alvo padrão do rollback
SERVING_ENDPOINT_NAME = "passos-magicos-risco"

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Problema de ML
# ---------------------------------------------------------------------------
# Unidade de análise: estudante-ano.
# Momento da previsão: fechamento da avaliação do ano t (indicadores do ano t já
# calculados). O alvo é observado no ano t+1. Assim nenhuma feature depende de
# informação posterior ao momento da previsão.
#
# Alvo: o estudante está na Pedra Quartzo (faixa mais baixa do INDE, classificação
# oficial da Passos Mágicos; INDE < 6,0 em 2022-2025) no ano t+1.
# Por que não "defasagem em t+1": a regra da fase ideal mudou em 2024 (idade -> série) e
# a escala de fases mudou em 2025, então o rótulo não é comparável entre anos e o
# modelo reprovou no quality gate. A Casa Mágica (Fase 11, 2025) usa outra fórmula de
# INDE e fica fora do alvo. Ver docs/model_card.md.
TARGET_COL = "target"
TARGET_STRATEGY = "quartzo_next_year"  # opções em features.TARGET_STRATEGIES

# Colunas canônicas da camada silver (formato longo: 1 linha por estudante-ano)
ID_COL = "student_id"  # hash do RA: usado só para juntar anos e agrupar validação
YEAR_COL = "ano"

# Anos em que a numeração do RA recomeçou (na base PEDE, a aba 2025 volta a "RA-1").
# Nesses anos o estudante é vinculado ao ano anterior por data de nascimento + gênero +
# ano de ingresso (ver data.link_reset_year); sem isso os pares t -> t+1 seriam espúrios.
RA_RESET_YEARS = (2025,)

# Em 2025 a numeração das fases mudou: até 2024 algumas fases cobriam dois anos escolares
# (Fase 2 = 5º e 6º ano); a partir de 2025 cada fase é um ano escolar (Fase 3 = 5º, Fase 4 = 6º...).
# Para que fase e defasagem sejam comparáveis entre anos, a fase (e a fase ideal) de 2025 é
# convertida para a escala antiga e a defasagem é recalculada como fase - fase_ideal.
# Fase 11 = "Casa Mágica" (programa, não série escolar): sem equivalente -> defasagem nula.
# Os valores originais ficam em fase_original / defasagem_original.
FASE_SCALE_MAP = {
    2025: {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7},
}

INDICATOR_COLS = ["inde", "iaa", "ieg", "ips", "ipp", "ida", "ipv", "ian"]
NUMERIC_FEATURES = INDICATOR_COLS + ["fase", "idade", "anos_pm", "defasagem"]

# Tendência: variação do indicador entre t-1 e t (<col>_delta). Também conhecida no momento
# da previsão. Nula quando o estudante não estava na base em t-1 (o imputador marca isso).
TREND_SOURCE_COLS = ["inde", "ida", "ieg", "iaa", "ips", "ipp", "ipv"]
TREND_FEATURES = [f"{c}_delta" for c in TREND_SOURCE_COLS]

# Colunas que NUNCA entram como feature (identificadores, sensíveis ou derivadas do alvo)
EXCLUDED_FROM_FEATURES = [
    "nome", "ra", ID_COL, "genero", "instituicao_ensino", "turma",
    "avaliador", "rec_psicologia", "indicado", "pedra",
]

# Colunas do ano t mantidas na gold só para análise de erros (não entram no modelo).
# "pedra" separa quem já está em Quartzo (permanência) de quem cai para Quartzo (queda).
# "genero" serve só para a verificação agregada de equidade (métricas por gênero); nunca é feature.
AUX_COLS = ["pedra", "genero"]
QUARTZO = "quartzo"

# Faixas plausíveis para validação de dados e de entrada do modelo
INDICATOR_RANGE = (0.0, 10.0)
FEATURE_RANGES = {
    **{c: INDICATOR_RANGE for c in INDICATOR_COLS},
    "fase": (0, 9),
    "idade": (5, 30),
    "anos_pm": (0, 15),
    "defasagem": (-9, 9),
    **{c: (-10.0, 10.0) for c in TREND_FEATURES},
}

# ---------------------------------------------------------------------------
# Quality gate — definido ANTES do treino (Requisito 6)
# ---------------------------------------------------------------------------
PRIMARY_METRIC = "pr_auc"  # classe positiva minoritária; custo maior em falso negativo
QUALITY_GATE = {
    # candidato precisa superar o melhor baseline na métrica principal por esta margem
    "min_gain_over_baseline_pr_auc": 0.02,
    # piso absoluto de recall no limiar operacional (não deixar passar quem precisa de apoio)
    "min_recall": 0.60,
    # piso de precisão para não sobrecarregar a equipe pedagógica com falsos alarmes
    "min_precision": 0.30,
    # calibração mínima aceitável
    "max_brier": 0.25,
}
TARGET_RECALL_FOR_THRESHOLD = 0.70  # limiar escolhido na validação cruzada do treino
# Faixas da saída (probabilidade calibrada): baixa < limiar <= media < FAIXA_ALTA <= alta.
# FAIXA_ALTA = 0,30: cerca de 3x a prevalência do treino (10,4%); prioriza, entre os sinalizados,
# quem tem risco estimado bem acima da média. Definida pela prevalência do treino, não pelo teste.
FAIXA_ALTA = 0.30

# ---------------------------------------------------------------------------
# Monitoramento (notebook 04, Job mensal) — limites de docs/monitoring_plan.md
# ---------------------------------------------------------------------------
TABLE_MONITORING = f"{CATALOG}.{SCHEMA}.monitoring_report"
MONITORING = {
    "janela_dias": 30,            # log de inferência considerado em cada execução
    "min_registros": 30,          # abaixo disso, verificações do log = "amostra_insuficiente"
    "max_pct_rejeitadas": 0.10,   # entradas com status = erro
    "razao_max_sinal": 2.0,       # % de sinal "sim" no log vs. no ano de referência (para mais ou para menos)
    "min_pr_auc": 0.45,           # limite inferior do IC 95% do teste
    "min_recall": 0.60,           # critério do quality gate
    "min_recall_queda": 0.50,     # limite inferior do IC 95% do teste
    "min_recall_permanece": 0.90, # esperado perto de 100%
}

# Regra de promoção v2 (adicionada após a 1ª execução local, antes da execução oficial no
# Databricks; registrada no model card):
#   1. O candidato escolhido na CV do treino é promovido se passar em TODOS os critérios acima.
#   2. Se não passar, promove-se o primeiro modelo desta lista (do mais simples ao mais
#      complexo) que cumpra os critérios absolutos (recall, precisão, Brier) e supere o
#      baseline_prior (que só repete a prevalência) pela margem mínima de PR-AUC.
#   3. Se nenhum cumprir, nada é promovido e o @champion anterior permanece.
FALLBACK_ORDER = ["baseline_inde", "baseline_defasagem"]
