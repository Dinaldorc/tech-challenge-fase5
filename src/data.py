"""Ingestão, padronização e verificações de qualidade dos dados.

As funções trabalham com pandas para poderem ser testadas localmente. Nos
notebooks, o resultado é gravado em tabelas Delta (bronze/silver).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np
import pandas as pd

from src import config

# Nome bruto normalizado -> nome canônico. Ajustar após inspecionar a base real.
COLUMN_ALIASES = {
    "ra": "ra",
    "nome": "nome",
    "nome_anonimizado": "nome",
    "fase": "fase",
    "turma": "turma",
    "idade": "idade",
    "idade_aluno": "idade",
    "genero": "genero",
    "ano_ingresso": "ano_ingresso",
    "anos_pm": "anos_pm",
    "instituicao_de_ensino": "instituicao_ensino",
    "instituicao_ensino_aluno": "instituicao_ensino",
    "pedra": "pedra",
    "inde": "inde",
    "iaa": "iaa",
    "ieg": "ieg",
    "ips": "ips",
    "ipp": "ipp",
    "ida": "ida",
    "ipv": "ipv",
    "ian": "ian",
    "atingiu_pv": "atingiu_pv",
    "ponto_virada": "atingiu_pv",
    "fase_ideal": "fase_ideal",
    "defas": "defasagem",
    "defasagem": "defasagem",
    "indicado": "indicado",
    "rec_psicologia": "rec_psicologia",
    # quase-identificadores: usados só para vincular anos em que o RA foi renumerado,
    # removidos antes de gravar a silver
    "data_de_nasc": "data_nasc",
}

_YEAR_SUFFIX = re.compile(r"[\s_]*(20)?(2[0-9])$")

# Valores até esta folga acima de 10 são arredondamento da planilha (ex.: IAA 10.002, IPV 10.01)
ROUNDING_TOLERANCE = 0.05


def normalize_column_name(name: str) -> str:
    """'INDE 2023' -> 'inde'; 'Instituição de ensino' -> 'instituicao_de_ensino'."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.strip().lower()
    s = _YEAR_SUFFIX.sub("", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def column_year(name: str) -> int | None:
    """'INDE 22' -> 2022; 'Pedra 2023' -> 2023; 'IAA' -> None."""
    m = _YEAR_SUFFIX.search(str(name).strip())
    return 2000 + int(m.group(2)) if m else None


def parse_fase(series: pd.Series) -> pd.Series:
    """'ALFA' -> 0; 'FASE 3' -> 3; '3B' (fase + turma, 2024+) -> 3; 7 -> 7."""
    s = series.astype(str).str.upper().str.replace("ALFA", "0", regex=False)
    return pd.to_numeric(s.str.extract(r"(\d+)")[0], errors="coerce")


def parse_idade(series: pd.Series) -> pd.Series:
    """Corrige idades que o Excel gravou como data (11 -> 1900-01-11, aba de 2023)."""
    def fix(v):
        if isinstance(v, (pd.Timestamp, np.datetime64)) or hasattr(v, "year"):
            return (pd.Timestamp(v) - pd.Timestamp("1899-12-31")).days
        return v
    return to_numeric_br(series.map(fix))


def hash_id(value) -> str | None:
    """Pseudonimiza o identificador do estudante (não reversível sem a base original)."""
    if pd.isna(value):
        return None
    return hashlib.sha256(str(value).strip().encode()).hexdigest()[:16]


def to_numeric_br(series: pd.Series) -> pd.Series:
    """Converte números com vírgula decimal ('7,5') e textos inválidos para float."""
    if series.dtype == object:
        series = series.astype(str).str.replace(",", ".", regex=False).str.strip()
    return pd.to_numeric(series, errors="coerce")


CASA_MAGICA_FASE = 11  # numeração de 2025: programa de Ensino Médio Técnico com INDE de fórmula própria
CASA_MAGICA_COL = "casa_magica"

PEDRAS = ("quartzo", "agata", "ametista", "topazio")


def normalize_pedra(series: pd.Series) -> pd.Series:
    """'Ágata'/'Agata' -> 'agata'; valores fora das 4 pedras (ex.: 'INCLUIR') -> nulo."""
    s = series.map(
        lambda v: None if pd.isna(v)
        else unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode().strip().lower()
    )
    return s.where(s.isin(PEDRAS))


GENERO_MAP = {"menina": "Feminino", "feminino": "Feminino", "menino": "Masculino", "masculino": "Masculino"}


def normalize_genero(series: pd.Series) -> pd.Series:
    """2022 usa 'Menina'/'Menino'; 2023-2025 usam 'Feminino'/'Masculino'. Outros valores -> nulo."""
    return series.map(lambda v: None if pd.isna(v) else GENERO_MAP.get(str(v).strip().lower()))


def harmonize_fase_scale(df: pd.DataFrame, mapping: dict[int, int]) -> pd.DataFrame:
    """Converte fase e fase ideal para a escala anterior e recalcula a defasagem.

    Fases sem equivalente (ex.: Casa Mágica) ficam nulas, e a defasagem também.
    """
    out = df.copy()
    out["fase_original"] = out["fase"]
    out[CASA_MAGICA_COL] = out["fase"] == CASA_MAGICA_FASE
    out["fase"] = out["fase"].map(mapping)
    if "fase_ideal" in out.columns:
        fase_ideal = parse_fase(out["fase_ideal"]).map(mapping)
        if "defasagem" in out.columns:
            out["defasagem_original"] = to_numeric_br(out["defasagem"])
        out["defasagem"] = out["fase"] - fase_ideal
    return out


def standardize_year(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Converte a planilha de um ano para o esquema canônico (formato longo).

    Colunas com sufixo de ano (ex.: 'INDE 22', 'Pedra 23') só são aceitas quando o sufixo
    é o próprio ano da aba: as abas trazem também o histórico de anos anteriores.
    """
    renamed = {}
    for col in df.columns:
        norm = normalize_column_name(col)
        col_year = column_year(col)
        if col_year is not None and col_year != year:
            continue
        if norm in COLUMN_ALIASES and COLUMN_ALIASES[norm] not in renamed.values():
            renamed[col] = COLUMN_ALIASES[norm]
    out = df[list(renamed)].rename(columns=renamed).copy()
    out[config.YEAR_COL] = year

    if "fase" in out.columns:
        out["fase"] = parse_fase(out["fase"])
    if year in config.FASE_SCALE_MAP:
        out = harmonize_fase_scale(out, config.FASE_SCALE_MAP[year])
    if "idade" in out.columns:
        out["idade"] = parse_idade(out["idade"])

    for col in config.NUMERIC_FEATURES:
        if col in out.columns and col not in ("fase", "idade"):
            out[col] = to_numeric_br(out[col])

    for col in config.INDICATOR_COLS:
        if col in out.columns:
            hi = config.INDICATOR_RANGE[1]
            over = (out[col] > hi) & (out[col] <= hi + ROUNDING_TOLERANCE)
            out.loc[over, col] = hi

    if "ano_ingresso" in out.columns:
        out["ano_ingresso"] = to_numeric_br(out["ano_ingresso"])
        out["anos_pm"] = year - out["ano_ingresso"]

    if "atingiu_pv" in out.columns:
        out["atingiu_pv"] = (
            out["atingiu_pv"].astype(str).str.strip().str.lower().map({"sim": 1, "nao": 0, "não": 0})
        )

    if "pedra" in out.columns:
        out["pedra"] = normalize_pedra(out["pedra"])
    if "genero" in out.columns:
        out["genero"] = normalize_genero(out["genero"])
    if CASA_MAGICA_COL not in out.columns:
        out[CASA_MAGICA_COL] = False

    if "data_nasc" in out.columns:
        out["data_nasc"] = pd.to_datetime(out["data_nasc"], errors="coerce", format="mixed").dt.normalize()

    if "ra" in out.columns:
        out["ra"] = out["ra"].astype(str).str.strip()
    return out


# ---------------------------------------------------------------------------
# Vínculo do estudante entre anos
# ---------------------------------------------------------------------------
LINK_KEYS = ["data_nasc", "genero", "ano_ingresso"]


def _link_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["data_nasc"].dt.strftime("%Y-%m-%d")
        + "|" + df["genero"].astype(str).str.strip().str.lower()
        + "|" + df["ano_ingresso"].astype("Int64").astype(str)
    )


def link_reset_year(prev: pd.DataFrame, cur: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Recupera a identidade dos estudantes de um ano em que o RA foi renumerado.

    Casa cada registro de `cur` com `prev` por (data de nascimento, gênero, ano de ingresso),
    aceitando só correspondências 1-para-1 e com idade exatamente +1. Registros sem
    correspondência recebem um identificador novo (tratados como estudantes novos).
    Retorna o identificador bruto (antes do hash) de cada linha de `cur` e estatísticas.
    """
    missing = [c for c in LINK_KEYS if c not in prev or c not in cur]
    if missing:
        raise KeyError(f"colunas ausentes para o vínculo: {missing}")
    kp, kc = _link_key(prev), _link_key(cur)
    unique_p = kp[kp.notna() & ~kp.duplicated(keep=False)]
    unique_c = kc[kc.notna() & ~kc.duplicated(keep=False)]
    prev_by_key = pd.Series(prev.loc[unique_p.index, "ra"].values, index=unique_p.values)
    prev_age = pd.Series(prev.loc[unique_p.index, "idade"].values, index=unique_p.values)

    year = int(cur[config.YEAR_COL].iloc[0])
    ids = cur["ra"].map(lambda ra: f"{year}:{ra}")
    matched = unique_c[unique_c.isin(prev_by_key.index)]
    age_ok = (cur.loc[matched.index, "idade"].values - prev_age.loc[matched.values].values) == 1
    matched = matched[age_ok]
    ids.loc[matched.index] = prev_by_key.loc[matched.values].values

    stats = {
        "ano": year,
        "registros": int(len(cur)),
        "vinculados": int(len(matched)),
        "ingresso_anterior_ao_ano": int((cur["ano_ingresso"] < year).sum()),
        "chaves_ambiguas": int(kc.duplicated(keep=False).sum()),
        "descartados_por_idade": int((~age_ok).sum()),
    }
    return ids, stats


def assign_student_ids(frames: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, list[dict]]:
    """Cria `student_id` (hash) consistente entre anos, tratando anos com RA renumerado."""
    years = sorted(frames)
    out, stats = [], []
    for y in years:
        df = frames[y].copy()
        if y in config.RA_RESET_YEARS and (y - 1) in frames:
            raw_ids, st = link_reset_year(frames[y - 1], df)
            stats.append(st)
        else:
            raw_ids = df["ra"]
        df[config.ID_COL] = raw_ids.map(hash_id)
        out.append(df)
    return pd.concat(out, ignore_index=True), stats


def drop_direct_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove identificadores diretos e quase-identificadores antes de gravar a camada silver."""
    return df.drop(columns=[c for c in ("nome", "ra", "data_nasc") if c in df.columns])


def load_raw_excel(path: str) -> dict[str, pd.DataFrame]:
    """Lê todas as abas do Excel (uma aba por ano, ex.: PEDE2022, PEDE2023...)."""
    return pd.read_excel(path, sheet_name=None)


def bronze_column_name(name: str) -> str:
    """Nome técnico aceito pelo Delta, preservando o sufixo de ano: 'Fase Ideal' -> 'fase_ideal',
    'INDE 22' -> 'inde_22', 'Nº Av' -> 'n_av'."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_") or "coluna"


def build_bronze(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Empilha as abas como texto, sem transformar valores, com nomes de coluna padronizados.

    O Delta não diferencia maiúsculas ('Fase ideal' x 'Fase Ideal') e não aceita espaços nos
    nomes; colunas que colidem dentro da mesma aba recebem sufixo (_2, _3...).
    """
    frames = []
    for name, df in sheets.items():
        cols, seen = [], {}
        for c in df.columns:
            base = bronze_column_name(c)
            seen[base] = seen.get(base, 0) + 1
            cols.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
        out = df.copy()
        out.columns = cols
        frames.append(out.map(lambda v: None if pd.isna(v) else str(v)).assign(_sheet=name))
    bronze = pd.concat(frames, ignore_index=True).astype(object)
    # colunas ausentes em alguma aba viram NaN no concat; o Spark precisa de None (null)
    return bronze.where(bronze.notna(), None)


def year_from_sheet(sheet_name: str) -> int | None:
    m = re.search(r"(20\d{2})", sheet_name)
    return int(m.group(1)) if m else None


def build_silver(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Padroniza todas as abas, vincula estudantes entre anos e remove identificadores.

    As estatísticas do vínculo ficam em `silver.attrs["linkage"]`.
    """
    frames = {}
    for name, df in sheets.items():
        year = year_from_sheet(name)
        if year is None:
            continue
        frames[year] = standardize_year(df, year)
    silver, linkage = assign_student_ids(frames)
    silver = drop_direct_identifiers(silver)
    # colunas texto com tipos misturados (ex.: turma int/str) quebram a conversão para Spark
    for col in silver.columns:
        if not pd.api.types.is_numeric_dtype(silver[col]) and not pd.api.types.is_bool_dtype(silver[col]):
            silver[col] = silver[col].map(lambda v: None if pd.isna(v) else str(v)).astype(object)
    silver.attrs["linkage"] = linkage
    return silver


# ---------------------------------------------------------------------------
# Qualidade de dados (Requisito 2)
# ---------------------------------------------------------------------------
def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por coluna: tipo, % nulos, distintos, fora da faixa plausível."""
    rows = []
    for col in df.columns:
        s = df[col]
        out_of_range = np.nan
        if col in config.FEATURE_RANGES and pd.api.types.is_numeric_dtype(s):
            lo, hi = config.FEATURE_RANGES[col]
            out_of_range = int(((s < lo) | (s > hi)).sum())
        rows.append(
            {
                "coluna": col,
                "dtype": str(s.dtype),
                "n": int(len(s)),
                "pct_nulos": round(float(s.isna().mean()) * 100, 2),
                "n_distintos": int(s.nunique(dropna=True)),
                "fora_da_faixa": out_of_range,
            }
        )
    return pd.DataFrame(rows)


def duplicate_check(df: pd.DataFrame) -> dict:
    keys = [config.ID_COL, config.YEAR_COL]
    keys = [k for k in keys if k in df.columns]
    return {
        "linhas_duplicadas_exatas": int(df.duplicated().sum()),
        "chave_duplicada_estudante_ano": int(df.duplicated(subset=keys).sum()) if keys else None,
    }


def assert_quality(df: pd.DataFrame, max_null_pct: float = 30.0) -> list[str]:
    """Retorna lista de problemas bloqueantes (vazia = ok)."""
    problems = []
    rep = quality_report(df)
    for _, r in rep.iterrows():
        if r["coluna"] in config.NUMERIC_FEATURES and r["pct_nulos"] > max_null_pct:
            problems.append(f"{r['coluna']}: {r['pct_nulos']}% nulos (> {max_null_pct}%)")
        if pd.notna(r["fora_da_faixa"]) and r["fora_da_faixa"] > 0:
            problems.append(f"{r['coluna']}: {int(r['fora_da_faixa'])} valores fora da faixa")
    dups = duplicate_check(df)
    if dups.get("chave_duplicada_estudante_ano"):
        problems.append(f"{dups['chave_duplicada_estudante_ano']} chaves estudante-ano duplicadas")
    return problems
