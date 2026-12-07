"""Analiza los resultados del experimento comparativo (120+ respuestas).

Calcula:
- Exact Match (EM) y Token F1 en preguntas respondibles
- Tasa de abstención correcta en no respondibles y falsas abstenciones en respondibles
- Consistencia entre repeticiones (rep1 vs rep2)
- Latencia (carga vs inferencia), throughput (tokens/s) y truncamientos
- Matriz de decisión ponderada y casos representativos
- Gráficos PNG y plantilla de evaluación humana
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RAW_PATH = RESULTS_DIR / "avance_raw.json"
DEV_PATH = ROOT_DIR / "data" / "eval" / "dev_questions.json"

ABSTENTION_MARKERS = [
    "insufficient evidence",
    "not enough information",
    "no evidence",
    "cannot be answered",
    "can't be answered",
    "not mentioned in the context",
    "not provided in the context",
    "does not contain enough information",
    "does not provide",
    "no information",
]

MODEL_LICENSES = {
    "llama3.2:3b": {"license": "Llama 3.2 Community", "license_score": 4.0, "resource_score": 5.0},
    "qwen2.5:7b": {"license": "Apache 2.0", "license_score": 5.0, "resource_score": 4.0},
    "gemma2:9b": {"license": "Gemma Terms of Use", "license_score": 3.5, "resource_score": 3.0},
}


def normalize_text(text: str) -> str:
    """Normalización estándar estilo SQuAD: minúsculas, sin artículos ni puntuación."""
    if not text:
        return ""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def is_abstention(response: str) -> bool:
    """Detecta si el modelo se abstuvo de responder por falta de evidencia."""
    norm = normalize_text(response)
    if not norm:
        return True
    return any(marker in norm for marker in ABSTENTION_MARKERS)


def compute_em_f1(prediction: str, gold_list: list[str]) -> tuple[float, float]:
    """Calcula Exact Match y Token F1 máximos contra la lista de referencias."""
    if not gold_list:
        return 0.0, 0.0
    pred_norm = normalize_text(prediction)
    pred_tokens = pred_norm.split()

    best_em = 0.0
    best_f1 = 0.0
    for gold in gold_list:
        gold_norm = normalize_text(gold)
        gold_tokens = gold_norm.split()
        if pred_norm == gold_norm:
            best_em = 1.0

        if not pred_tokens and not gold_tokens:
            f1 = 1.0
        elif not pred_tokens or not gold_tokens:
            f1 = 0.0
        else:
            common = Counter(pred_tokens) & Counter(gold_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                f1 = 0.0
            else:
                precision = num_same / len(pred_tokens)
                recall = num_same / len(gold_tokens)
                f1 = (2 * precision * recall) / (precision + recall)
        best_f1 = max(best_f1, f1)

    return best_em, best_f1


def score_records(
    raw_records: list[dict[str, Any]], dev_map: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    """Evalúa cada registro con métricas automáticas y clasificación de comportamiento."""
    rows: list[dict[str, Any]] = []
    for rec in raw_records:
        q_meta = dev_map[rec["question_id"]]
        is_imp = bool(rec["is_impossible"])
        resp = rec.get("response", "")
        abstained = is_abstention(resp)

        if is_imp:
            em = 1.0 if abstained else 0.0
            f1 = 1.0 if abstained else 0.0
            outcome = "true_abstention" if abstained else "hallucination_unanswerable"
        else:
            gold_list = q_meta.get("all_reference_answers", [])
            if abstained:
                em, f1 = 0.0, 0.0
                outcome = "false_abstention"
            else:
                em, f1 = compute_em_f1(resp, gold_list)
                if em == 1.0:
                    outcome = "exact_match"
                elif f1 >= 0.5:
                    outcome = "partial_match"
                else:
                    outcome = "incorrect_answerable"

        rows.append(
            {
                "run_id": rec["run_id"],
                "model": rec["model"],
                "repetition": rec["repetition"],
                "seed": rec["seed"],
                "question_id": rec["question_id"],
                "doc_id": rec["doc_id"],
                "title": rec["title"],
                "is_impossible": is_imp,
                "question": rec["question"],
                "reference_answer": rec.get("reference_answer") or "[UNANSWERABLE]",
                "response": resp,
                "abstained": abstained,
                "em": em,
                "f1": f1,
                "outcome": outcome,
                "truncated": bool(rec.get("truncated", False)),
                "error": rec.get("error"),
                "load_duration_ms": float(rec.get("load_duration_ms", 0.0)),
                "inference_duration_ms": float(rec.get("inference_duration_ms", 0.0)),
                "total_duration_ms": float(rec.get("total_duration_ms", 0.0)),
                "tokens_per_sec": float(rec.get("tokens_per_sec", 0.0)),
                "eval_count": int(rec.get("eval_count", 0)),
            }
        )
    return pd.DataFrame(rows)


def summarize_models(df: pd.DataFrame) -> pd.DataFrame:
    """Construye la tabla resumen por modelo."""
    summaries = []
    for model, grp in df.groupby("model", sort=False):
        ans_grp = grp[~grp["is_impossible"]]
        unans_grp = grp[grp["is_impossible"]]

        # Consistencia entre rep 1 y rep 2
        piv = grp.pivot(index="question_id", columns="repetition", values="response")
        if 1 in piv.columns and 2 in piv.columns:
            consistency = float(
                (piv[1].map(normalize_text) == piv[2].map(normalize_text)).mean()
            )
        else:
            consistency = np.nan

        summaries.append(
            {
                "model": model,
                "total_runs": len(grp),
                "errors": int(grp["error"].notna().sum()),
                "truncations": int(grp["truncated"].sum()),
                "answerable_em": round(float(ans_grp["em"].mean()), 4),
                "answerable_f1": round(float(ans_grp["f1"].mean()), 4),
                "false_abstention_rate": round(float(ans_grp["abstained"].mean()), 4),
                "unanswerable_abstention_acc": round(float(unans_grp["abstained"].mean()), 4),
                "overall_em": round(float(grp["em"].mean()), 4),
                "overall_f1": round(float(grp["f1"].mean()), 4),
                "rep_consistency": round(consistency, 4) if not np.isnan(consistency) else None,
                "mean_load_ms": round(float(grp["load_duration_ms"].mean()), 2),
                "mean_inference_ms": round(float(grp["inference_duration_ms"].mean()), 2),
                "mean_total_ms": round(float(grp["total_duration_ms"].mean()), 2),
                "mean_tokens_per_sec": round(float(grp["tokens_per_sec"].mean()), 2),
            }
        )
    return pd.DataFrame(summaries)


def build_decision_matrix(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Genera la matriz de decisión ponderada exigida en el punto 5 del Avance."""
    weights = {
        "calidad": 0.25,
        "respaldo_documental": 0.25,
        "abstencion": 0.20,
        "latencia": 0.10,
        "recursos": 0.10,
        "licencia": 0.10,
    }
    max_inf = max(float(summary_df["mean_inference_ms"].max()), 1.0)
    min_inf = float(summary_df["mean_inference_ms"].min())

    rows = []
    for _, r in summary_df.iterrows():
        model = r["model"]
        calidad = round(1.0 + 4.0 * float(r["answerable_f1"]), 2)
        respaldo = round(
            1.0 + 4.0 * (1.0 - float(r["false_abstention_rate"])) * float(r["answerable_f1"]),
            2,
        )
        abstencion = round(1.0 + 4.0 * float(r["unanswerable_abstention_acc"]), 2)
        if max_inf > min_inf:
            lat_norm = (max_inf - float(r["mean_inference_ms"])) / (max_inf - min_inf)
        else:
            lat_norm = 1.0
        latencia = round(1.0 + 4.0 * lat_norm, 2)
        meta = MODEL_LICENSES.get(model, {"resource_score": 3.0, "license_score": 3.0})
        recursos = meta["resource_score"]
        licencia = meta["license_score"]

        total = (
            calidad * weights["calidad"]
            + respaldo * weights["respaldo_documental"]
            + abstencion * weights["abstencion"]
            + latencia * weights["latencia"]
            + recursos * weights["recursos"]
            + licencia * weights["licencia"]
        )
        rows.append(
            {
                "model": model,
                "calidad_25pct": calidad,
                "respaldo_documental_25pct": respaldo,
                "abstencion_20pct": abstencion,
                "latencia_10pct": latencia,
                "recursos_10pct": recursos,
                "licencia_10pct": licencia,
                "puntaje_ponderado": round(total, 3),
            }
        )
    return pd.DataFrame(rows).sort_values("puntaje_ponderado", ascending=False)


def select_representative_cases(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Extrae al menos 5 casos representativos (aciertos, errores, abstención y diferencias)."""
    rep1 = df[df["repetition"] == 1]
    by_q: dict[str, list[dict[str, Any]]] = {}
    for _, r in rep1.iterrows():
        by_q.setdefault(r["question_id"], []).append(r.to_dict())

    cases: list[dict[str, Any]] = []
    picked_q: set[str] = set()

    def add_case(qid: str, category: str) -> None:
        if qid in picked_q or qid not in by_q:
            return
        picked_q.add(qid)
        items = by_q[qid]
        cases.append(
            {
                "category": category,
                "question_id": qid,
                "doc_id": items[0]["doc_id"],
                "title": items[0]["title"],
                "is_impossible": items[0]["is_impossible"],
                "question": items[0]["question"],
                "reference_answer": items[0]["reference_answer"],
                "model_outputs": {
                    it["model"]: {
                        "response": it["response"],
                        "outcome": it["outcome"],
                        "f1": round(it["f1"], 3),
                        "inference_ms": it["inference_duration_ms"],
                    }
                    for it in items
                },
            }
        )

    for qid, items in by_q.items():
        outcomes = {it["outcome"] for it in items}
        if not items[0]["is_impossible"] and outcomes == {"exact_match"}:
            add_case(qid, "Acierto unánime en pregunta respondible")
            break

    for qid, items in by_q.items():
        outcomes = {it["outcome"] for it in items}
        if not items[0]["is_impossible"] and len(outcomes) > 1:
            add_case(qid, "Discrepancia entre modelos en pregunta respondible")
            break

    for qid, items in by_q.items():
        if items[0]["is_impossible"] and any(it["outcome"] == "hallucination_unanswerable" for it in items):
            add_case(qid, "Error de abstención / alucinación en pregunta sin evidencia")
            break

    for qid, items in by_q.items():
        if items[0]["is_impossible"] and all(it["outcome"] == "true_abstention" for it in items):
            add_case(qid, "Abstención correcta unánime sin evidencia")
            break

    for qid, items in by_q.items():
        if any(it["outcome"] == "false_abstention" for it in items):
            add_case(qid, "Falsa abstención en pregunta respondible")
            break

    # Rellenar hasta al menos 5 casos si alguno de los patrones no ocurrió
    for qid in by_q:
        if len(cases) >= 5:
            break
        add_case(qid, "Caso comparativo adicional")

    return cases


def generate_plots(df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    """Genera gráficos comparativos limpios para el informe."""
    models = summary_df["model"].tolist()
    x = np.arange(len(models))

    # 1. Calidad y Abstención
    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.25
    ax.bar(x - w, summary_df["answerable_em"] * 100, width=w, label="Exact Match (Respondibles)")
    ax.bar(x, summary_df["answerable_f1"] * 100, width=w, label="Token F1 (Respondibles)")
    ax.bar(x + w, summary_df["unanswerable_abstention_acc"] * 100, width=w, label="Abstención Correcta (No respondibles)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("Comparación de Corrección y Abstención por Modelo")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_quality_metrics.png", dpi=150)
    plt.close(fig)

    # 2. Latencia y Throughput
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.bar(models, summary_df["mean_inference_ms"], color=["#4C72B0", "#55A868", "#C44E52"])
    ax1.set_title("Latencia Media de Inferencia (sin carga)")
    ax1.set_ylabel("Milisegundos (ms)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar(models, summary_df["mean_tokens_per_sec"], color=["#4C72B0", "#55A868", "#C44E52"])
    ax2.set_title("Velocidad de Generación")
    ax2.set_ylabel("Tokens / segundo")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_latency_throughput.png", dpi=150)
    plt.close(fig)

    # 3. Distribución de resultados
    outcome_order = [
        "exact_match",
        "partial_match",
        "true_abstention",
        "false_abstention",
        "incorrect_answerable",
        "hallucination_unanswerable",
    ]
    counts = pd.crosstab(df["model"], df["outcome"]).reindex(index=models, columns=outcome_order, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    counts.plot(kind="bar", stacked=True, ax=ax, colormap="tab10")
    ax.set_title("Distribución de Comportamientos por Modelo (40 ejecuciones c/u)")
    ax.set_ylabel("Cantidad de respuestas")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Resultado", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_outcomes_distribution.png", dpi=150)
    plt.close(fig)


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"No existe {RAW_PATH}. Ejecuta primero: python src/run_experiment.py"
        )

    raw_records = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    dev_questions = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    dev_map = {q["question_id"]: q for q in dev_questions}

    scored_df = score_records(raw_records, dev_map)
    summary_df = summarize_models(scored_df)
    decision_df = build_decision_matrix(summary_df)
    cases = select_representative_cases(scored_df)

    scored_df.to_csv(RESULTS_DIR / "avance_scored.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / "summary_metrics.csv", index=False)
    decision_df.to_csv(RESULTS_DIR / "decision_matrix.csv", index=False)
    (RESULTS_DIR / "representative_cases.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Plantilla para revisión humana (rep 1)
    human_df = scored_df[scored_df["repetition"] == 1][
        ["question_id", "model", "is_impossible", "question", "reference_answer", "response", "outcome"]
    ].copy()
    human_df["human_score_0_1_2"] = ""
    human_df["uses_prior_knowledge_yes_no"] = ""
    human_df["notes"] = ""
    human_df.to_csv(RESULTS_DIR / "human_eval_template.csv", index=False)

    generate_plots(scored_df, summary_df)

    print("=== RESUMEN POR MODELO ===")
    print(summary_df.to_string(index=False))
    print("\n=== MATRIZ DE DECISIÓN PONDERADA ===")
    print(decision_df.to_string(index=False))
    print(f"\nCasos representativos guardados: {len(cases)}")


if __name__ == "__main__":
    main()
