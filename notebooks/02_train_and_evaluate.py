# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 — Treino e avaliação com MLflow
# MAGIC
# MAGIC * Divisão **temporal**: treino = pares com origem nos anos anteriores; teste = último ano de origem.
# MAGIC * Seleção do candidato e do limiar **somente no treino** (validação cruzada agrupada por estudante).
# MAGIC * O teste é usado uma única vez, para o quality gate.
# MAGIC * Métrica principal: **PR-AUC** (classe positiva minoritária). Complementares: recall, precisão, F1,
# MAGIC   ROC-AUC e Brier (calibração).

# COMMAND ----------

import json
import os
import subprocess
import sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
# Descarta versões do src/ já carregadas nesta sessão: depois de um Pull no Git folder, o import
# passa a ler os arquivos atualizados do disco sem precisar reiniciar o Python.
for _mod in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[_mod]

import mlflow
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature

from src import config
from src.features import feature_columns, temporal_split
from src.predict import RiscoAcompanhamentoModel
from src.train import (
    PlattCalibrator, bootstrap_difference, bootstrap_metrics, build_models, calibration_table, choose_threshold,
    evaluate, inde_rule_comparison, learned_inde_cut, oof_predictions, operational_summary, promotion_decision,
    segment_report, trajectory_metrics, trajectory_report, used_features,
)

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(config.EXPERIMENT_NAME)

# COMMAND ----------

gold = spark.table(config.TABLE_FEATURES).toPandas()
features = feature_columns(gold)
train, test = temporal_split(gold)
X_tr, y_tr, g_tr = train[features], train[config.TARGET_COL], train[config.ID_COL]
X_te, y_te = test[features], test[config.TARGET_COL]
print("features:", features)
print(f"treino={len(train)} (anos {sorted(train[config.YEAR_COL].unique())}, prev={y_tr.mean():.3f}) | "
      f"teste={len(test)} (ano {test[config.YEAR_COL].unique()}, prev={y_te.mean():.3f})")

try:
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
except Exception:
    git_commit = "indisponivel"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validação cruzada no treino (baselines + candidatos)
# MAGIC
# MAGIC Para cada modelo: previsões out-of-fold (folds agrupados por estudante) → **calibração de Platt**
# MAGIC ajustada nessas previsões → limiar escolhido na escala calibrada. A calibração preserva a ordem dos
# MAGIC estudantes (não muda PR-AUC, ROC-AUC nem quem é sinalizado); ela corrige as probabilidades infladas
# MAGIC pelo `class_weight="balanced"`.

# COMMAND ----------

results = {}
with mlflow.start_run(run_name="comparacao_modelos") as parent:
    mlflow.set_tags({"git_commit": git_commit, "target_strategy": config.TARGET_STRATEGY})
    mlflow.log_dict(config.QUALITY_GATE, "quality_gate_criteria.json")
    for name, model in build_models(features).items():
        with mlflow.start_run(run_name=name, nested=True) as run:
            oof_raw = oof_predictions(model, X_tr, y_tr, g_tr)
            calibrator = PlattCalibrator().fit(oof_raw, y_tr)
            oof = calibrator.transform(oof_raw)
            thr = choose_threshold(y_tr, oof)
            cv_metrics = evaluate(y_tr, oof, thr)
            # n_features = o que o modelo consome (baseline_inde: 1); n_features_candidatas = o que foi oferecido
            mlflow.log_params({"model": name, "n_features": len(used_features(model)),
                               "n_features_candidatas": len(features), **{
                k: v for k, v in model.named_steps["clf"].get_params().items() if isinstance(v, (int, float, str))
            }})
            mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items()})
            mlflow.log_metric("cv_brier_sem_calibracao", evaluate(y_tr, oof_raw, 0.5)["brier"])
            results[name] = {"run_id": run.info.run_id, "cv": cv_metrics, "threshold": thr,
                             "calibrator": calibrator}

cv_table = pd.DataFrame({k: v["cv"] for k, v in results.items()}).T.sort_values("pr_auc", ascending=False)
display(cv_table.reset_index(names="modelo"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Escolha do candidato (pela CV do treino) e avaliação única no teste
# MAGIC
# MAGIC **Regra de promoção v2** (`config.FALLBACK_ORDER`): o candidato é promovido se passar em todos os
# MAGIC critérios do gate. Se não passar, promove-se o modelo mais simples (`baseline_inde`, depois
# MAGIC `baseline_defasagem`) que cumpra os critérios absolutos. Se nenhum cumprir, nada é promovido.

# COMMAND ----------

baselines = [n for n in results if n.startswith("baseline")]
candidates = [n for n in results if n.startswith("cand")]
best_cand = max(candidates, key=lambda n: results[n]["cv"]["pr_auc"])
print("Candidato escolhido na CV do treino:", best_cand)

models = build_models(features)
test_metrics = {}
fitted = {}


def test_proba(name: str):
    """Probabilidade calibrada no teste (calibrador ajustado só no treino)."""
    return results[name]["calibrator"].transform(fitted[name].predict_proba(X_te)[:, 1])


for name in baselines + [best_cand]:
    fitted[name] = models[name].fit(X_tr, y_tr)
    test_metrics[name] = evaluate(y_te, test_proba(name), results[name]["threshold"])

display(pd.DataFrame(test_metrics).T.reset_index(names="modelo"))
decision = promotion_decision(test_metrics, best_cand)
print("Gate do candidato:", "APROVADO" if decision["candidate_passed"] else "REPROVADO",
      f"(comparado com {decision['best_baseline']})")
display(pd.DataFrame(decision["checks"]))
for name, checks in decision["fallback_checks"].items():
    print(f"Critérios absolutos — {name}:")
    display(pd.DataFrame(checks))
print("MODELO PROMOVIDO:", decision["promoted"], "|", decision["rule"])

# Sensibilidade (só relato, não muda a decisão acima): o mesmo gate aplicado às previsões out-of-fold do
# treino, sem usar o teste. A precisão depende da prevalência (treino ~10%, teste ~13%).
cv_decision = promotion_decision({n: results[n]["cv"] for n in baselines + [best_cand]}, best_cand)
print("Sensibilidade — gate na CV do treino:", cv_decision["promoted"], "|", cv_decision["rule"])
display(pd.DataFrame(cv_decision["checks"]))

# COMMAND ----------

# MAGIC %md ## Análise de erros por fase (modelo promovido)

# COMMAND ----------

final_name = decision["promoted"] or best_cand
final_model = fitted[final_name]
final_threshold = results[final_name]["threshold"]
final_proba = test_proba(final_name)
seg = segment_report(test, y_te, final_proba, final_threshold, "fase")
display(seg)
# Equidade: mesmas métricas por gênero (atributo sensível NÃO é feature; usado só nesta verificação agregada)
seg_genero = segment_report(test, y_te, final_proba, final_threshold, "genero") if "genero" in test else None
if seg_genero is not None:
    display(seg_genero)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Calibração e comparação com regras fixas de INDE
# MAGIC
# MAGIC * Calibração: probabilidade média prevista x taxa observada por quintil, antes e depois de Platt.
# MAGIC * Regras fixas: o que a equipe faria sem modelo (sinalizar quem tem INDE abaixo de um corte). Comparação
# MAGIC   descritiva no teste; o corte aprendido é o INDE em que a probabilidade calibrada cruza o limiar
# MAGIC   (escolhido só no treino).

# COMMAND ----------

calib_before = calibration_table(y_te, fitted[final_name].predict_proba(X_te)[:, 1]).assign(etapa="sem calibração")
calib_after = calibration_table(y_te, final_proba).assign(etapa="com calibração (Platt)")
calib = pd.concat([calib_before, calib_after], ignore_index=True)
display(calib)

cut = learned_inde_cut(fitted[final_name], results[final_name]["calibrator"], final_threshold, features)
rules = inde_rule_comparison(test, y_te, [6.0, 6.5, 7.0], learned_cut=cut)
print("Corte de INDE equivalente ao modelo promovido:", None if cut is None else round(cut, 2))
display(rules)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quem permanece e quem cai para Quartzo
# MAGIC
# MAGIC Só avaliação: nada aqui muda o quality gate ou o modelo promovido (decididos acima).
# MAGIC
# MAGIC Os estudantes em Quartzo no ano t+1 têm duas trajetórias bem diferentes:
# MAGIC * **permanece_quartzo**: já estava em Quartzo no ano t. É o caso fácil: o INDE já está baixo.
# MAGIC * **cai_para_quartzo**: estava em Ágata, Ametista ou Topázio e caiu. É o caso que a equipe mais
# MAGIC   precisa antecipar, porque o estudante ainda não aparece como prioridade.
# MAGIC
# MAGIC Um recall agregado alto pode esconder um modelo que só reconhece quem já está em Quartzo. Por isso
# MAGIC o recall é separado por trajetória e a queda é detalhada pela pedra de origem. Os intervalos de
# MAGIC confiança (bootstrap, 1.000 reamostragens dos estudantes do teste) mostram a incerteza de um teste
# MAGIC pequeno.

# COMMAND ----------

traj_compare = sorted({final_name, best_cand, decision["best_baseline"]})
traj_metrics = pd.DataFrame({
    n: trajectory_metrics(test["pedra"], y_te, test_proba(n), results[n]["threshold"])
    for n in traj_compare
}).T
display(traj_metrics.reset_index(names="modelo"))

traj_reports = {}
for n in traj_compare:
    traj_reports[n] = trajectory_report(test["pedra"], y_te, test_proba(n), results[n]["threshold"])
    print(f"Trajetórias — {n}:")
    display(traj_reports[n])

# COMMAND ----------

ci_final = bootstrap_metrics(y_te, final_proba, final_threshold, test["pedra"])
print(f"Intervalos de confiança de 95% — {final_name}:")
display(ci_final)

diff_vs = {}
for n in traj_compare:
    if n != final_name:
        diff_vs[n] = bootstrap_difference(y_te, test_proba(n), final_proba)
        print(f"PR-AUC({n}) - PR-AUC({final_name}):", {k: round(v, 3) for k, v in diff_vs[n].items()})

ops = operational_summary(test["pedra"], y_te, final_proba, final_threshold)
print(f"Resumo operacional — {final_name} (ciclo de teste):")
print(json.dumps(ops, indent=2, ensure_ascii=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log do modelo final (pyfunc com validação de entrada)
# MAGIC
# MAGIC O modelo é logado no run de origem (promovido ou, se nada foi promovido, o candidato, para
# MAGIC rastreabilidade). Ele só exige as features que de fato usa.

# COMMAND ----------

final_features = used_features(final_model)
wrapper = RiscoAcompanhamentoModel(final_model, final_features, final_threshold,
                                   calibrator=results[final_name]["calibrator"])
example = X_te[final_features].head(5)
signature = infer_signature(example, wrapper.predict(None, example))
passed = decision["promoted"] is not None

with mlflow.start_run(run_id=results[final_name]["run_id"]):
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics[final_name].items()})
    best_base = decision["best_baseline"]
    mlflow.log_metrics({f"test_baseline_{k}": v for k, v in test_metrics[best_base].items()})
    mlflow.log_table(seg, "segment_report_fase.json")
    if seg_genero is not None:
        mlflow.log_table(seg_genero, "segment_report_genero.json")
    mlflow.log_table(calib, "calibracao.json")
    mlflow.log_table(rules, "regras_fixas_inde.json")
    mlflow.log_dict({"promovido_na_cv": cv_decision["promoted"], "regra": cv_decision["rule"],
                     "checks": cv_decision["checks"]}, "sensibilidade_gate_cv.json")
    mlflow.log_metrics({f"test_{k}": v for k, v in traj_metrics.loc[final_name].items()})
    for n, rep in traj_reports.items():
        mlflow.log_table(rep, f"trajetorias_{n}.json")
    mlflow.log_table(ci_final, "intervalos_confianca.json")
    mlflow.log_dict({"comparacoes_pr_auc": diff_vs, "resumo_operacional": ops}, "incerteza_e_operacao.json")
    mlflow.set_tags({
        "quality_gate": "passed" if passed else "failed",
        "promotion_rule": decision["rule"],
        "git_commit": git_commit,
        "target_strategy": config.TARGET_STRATEGY,
    })
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=wrapper,
        signature=signature,
        input_example=example,
        code_paths=[os.path.join(repo_root, "src")],
        # versões do ambiente de treino: o endpoint instala as mesmas e desserializa o modelo sem surpresa
        pip_requirements=[f"mlflow=={mlflow.__version__}", f"scikit-learn=={sklearn.__version__}",
                          f"pandas=={pd.__version__}", f"numpy=={np.__version__}"],
    )
    # gravado depois do log_model para levar o identificador do modelo (models:/m-...) ao notebook 03
    mlflow.log_dict({**decision, "passed": passed, "model": final_name, "model_uri": info.model_uri,
                     "test_metrics": test_metrics}, "quality_gate_result.json")

handoff = {"run_id": results[final_name]["run_id"], "model_uri": info.model_uri, "passed": passed,
           "model": final_name, "rule": decision["rule"], "features": final_features}
print(json.dumps(handoff, indent=2, ensure_ascii=False))
# No Job, o run_id vai direto para a tarefa t03 (task values). Fora do Job, o notebook 03 localiza
# o run mais recente com a tag `quality_gate`.
try:
    dbutils.jobs.taskValues.set(key="run_id", value=results[final_name]["run_id"])
except Exception as e:
    print("task values indisponíveis fora de um Job:", type(e).__name__)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Complemento: em qual pedra o estudante estará em t+1 (multiclasse)
# MAGIC
# MAGIC Análise **complementar**: o alvo oficial continua sendo Pedra Quartzo em t+1 (binário, acima).
# MAGIC Este modelo não passa pelo quality gate, não é registrado nem servido.
# MAGIC
# MAGIC * Mesmos pares t → t+1, mesmas features e mesma divisão temporal do alvo oficial; Casa Mágica em t+1 fora.
# MAGIC * Classes ordenadas: Quartzo < Ágata < Ametista < Topázio. Métrica principal: **kappa com peso quadrático
# MAGIC   (QWK)**, que pune mais errar três faixas do que uma.
# MAGIC * Baselines: `baseline_repete` (repete a pedra atual) e `baseline_inde` (só o INDE do ano t).
# MAGIC * Candidatos: logística multinomial, ordinal de Frank & Hall e gradient boosting. Escolha pela CV do
# MAGIC   treino; teste usado uma única vez.
# MAGIC * `acerto_quem_muda`: acerto entre os estudantes que mudam de pedra (o baseline que repete acerta 0%).

# COMMAND ----------

from src import multiclass as mc

silver = spark.table(config.TABLE_SILVER).toPandas()
pedra_df = mc.build_pedra_dataset(silver)
pedra_features = feature_columns(pedra_df)
pedra_cols = pedra_features + [mc.CURRENT_PEDRA_COL]
p_train, p_test = temporal_split(pedra_df)
pX_tr, py_tr, pg_tr = p_train[pedra_cols], p_train[mc.PEDRA_TARGET_COL], p_train[config.ID_COL]
pX_te, py_te = p_test[pedra_cols], p_test[mc.PEDRA_TARGET_COL]
print(f"pares={len(pedra_df)} | treino={len(p_train)} | teste={len(p_test)}")

print("Transição de pedra (todos os pares, contagem):")
display(mc.transition_matrix(pedra_df).reset_index())
print("Transição de pedra (proporção por linha):")
display(mc.transition_matrix(pedra_df, normalize=True).round(3).reset_index())

# COMMAND ----------

pedra_models = mc.build_models(pedra_features)
pedra_cv = {
    name: mc.evaluate(py_tr, mc.oof_predictions(m, pX_tr, py_tr, pg_tr), p_train[mc.CURRENT_PEDRA_COL])
    for name, m in pedra_models.items()
}
pedra_cv_table = pd.DataFrame(pedra_cv).T.sort_values(mc.PRIMARY_METRIC, ascending=False)
display(pedra_cv_table.reset_index(names="modelo"))

pedra_best = max([n for n in pedra_models if n.startswith("cand")], key=lambda n: pedra_cv[n][mc.PRIMARY_METRIC])
print("Candidato escolhido na CV do treino:", pedra_best)

pedra_test = {}
for name in ["baseline_repete", "baseline_inde", pedra_best]:
    fitted_p = pedra_models[name].fit(pX_tr, py_tr)
    pred = fitted_p.predict(pX_te)
    pedra_test[name] = mc.evaluate(py_te, pred, p_test[mc.CURRENT_PEDRA_COL])
    if name == pedra_best:
        pedra_confusion = mc.confusion_table(py_te, pred)
pedra_test_table = pd.DataFrame(pedra_test).T
display(pedra_test_table.reset_index(names="modelo"))
print(f"Matriz de confusão no teste ({pedra_best}):")
display(pedra_confusion.reset_index(names="real"))

# COMMAND ----------

# Run separado, sem a tag quality_gate (o notebook 03 só procura runs com essa tag) e sem log de modelo.
with mlflow.start_run(run_name="complemento_pedra_multiclasse"):
    mlflow.set_tags({"analise": "complementar", "alvo": "pedra_next_year", "git_commit": git_commit})
    mlflow.log_params({"candidato": pedra_best, "metrica_principal": mc.PRIMARY_METRIC,
                       "n_features": len(pedra_features)})
    for name, m in pedra_cv.items():
        mlflow.log_metrics({f"cv_{name}_{k}": v for k, v in m.items()})
    for name, m in pedra_test.items():
        mlflow.log_metrics({f"test_{name}_{k}": v for k, v in m.items()})
    mlflow.log_table(mc.transition_matrix(pedra_df).reset_index(), "transicao_pedra.json")
    mlflow.log_table(pedra_confusion.reset_index(names="real"), "confusao_pedra_teste.json")
