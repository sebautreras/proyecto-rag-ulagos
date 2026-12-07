"""Evaluación completa de Etapa 2 (30 puntos):

1. Compara dos configuraciones de recuperación en DEV (20 preguntas):
   - Config A: chunk_size=350, overlap=60, top_k=3
   - Config B: chunk_size=650, overlap=120, top_k=5
   Calcula Recall@k, Precision@k (definiendo evidencia relevante y denominadores),
   EM, Token F1 y abstención usando exclusivamente las 20 preguntas de desarrollo.
2. Selecciona la configuración ganadora, reindexa el corpus completo y evalúa las
   20 preguntas reservadas de TEST comparando:
   - Baseline: mismo LLM (llama3.2:3b) sin documentos
   - RAG: mismo LLM con recuperación automática en ChromaDB
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_results import compute_em_f1, is_abstention, normalize_text
from rag_engine import (
    ABSTENTION_TEXT,
    DEFAULT_CHUNKS_DIR,
    DEFAULT_CORPUS_PATH,
    DEFAULT_INDEX_DIR,
    LLM_MODEL,
    LLM_OPTIONS,
    OLLAMA_BASE_URL,
    detect_abstention,
    generate_answer,
    index_documents,
    retrieve_chunks,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT_DIR / "data" / "eval"
RESULTS_DIR = ROOT_DIR / "results"

RETRIEVAL_CONFIGS = [
    {"name": "config_A_350_k3", "chunk_size": 350, "chunk_overlap": 60, "top_k": 3},
    {"name": "config_B_650_k5", "chunk_size": 650, "chunk_overlap": 120, "top_k": 5},
]

BASELINE_SYSTEM_PROMPT = (
    "You are a factual question-answering assistant. "
    "Answer the question concisely with the shortest exact phrase or entity possible. "
    "If you are not sure or lack evidence, reply exactly with: "
    f"{ABSTENTION_TEXT}"
)


def is_chunk_relevant(chunk_doc_id: str, chunk_text: str, question_item: dict[str, Any]) -> bool:
    """Define si un fragmento contiene evidencia relevante para una pregunta respondible.

    Criterio explícito:
    1) Pertenece al documento esperado (doc_id) AND
    2) Contiene literalmente (normalizado) alguna respuesta de referencia o
       comparte >= 50% de los tokens significativos del evidence_span.
    """
    if chunk_doc_id != question_item["doc_id"]:
        return False

    norm_chunk = normalize_text(chunk_text)
    for ans in question_item.get("all_reference_answers", []):
        norm_ans = normalize_text(ans)
        if norm_ans and norm_ans in norm_chunk:
            return True

    ev_tokens = set(normalize_text(question_item.get("evidence_span") or "").split())
    ch_tokens = set(norm_chunk.split())
    if ev_tokens and len(ev_tokens & ch_tokens) / len(ev_tokens) >= 0.5:
        return True
    return False


def query_baseline_no_docs(question: str) -> dict[str, Any]:
    """Ejecuta el mismo LLM y parámetros pero SIN documentos recuperados."""
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\nAnswer:"},
        ],
        "stream": False,
        "options": LLM_OPTIONS,
    }
    resp = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    answer = data.get("message", {}).get("content", "").strip()
    inf_ms = (data.get("prompt_eval_duration", 0) + data.get("eval_duration", 0)) / 1e6
    return {
        "answer": answer,
        "abstained": detect_abstention(answer),
        "inference_ms": round(inf_ms, 2),
    }


def evaluate_config_on_split(
    config: dict[str, Any],
    questions: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    eval_index_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Indexa con una configuración dada y evalúa recuperación + generación."""
    chunk_size = config["chunk_size"]
    chunk_overlap = config["chunk_overlap"]
    top_k = config["top_k"]

    index_documents(
        docs=corpus,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        index_dir=eval_index_dir,
        manifest_path=eval_index_dir / "manifest.json",
        collection_name=f"eval_{config['name']}",
        reset=True,
    )

    chunks_file = DEFAULT_CHUNKS_DIR / f"chunks_{chunk_size}_{chunk_overlap}.json"
    all_chunks = json.loads(chunks_file.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    for q in questions:
        retrieved = retrieve_chunks(
            question=q["question"],
            top_k=top_k,
            index_dir=eval_index_dir,
            collection_name=f"eval_{config['name']}",
        )
        gen = generate_answer(question=q["question"], retrieved_chunks=retrieved)

        if not q["is_impossible"]:
            relevant_total_chunks = [
                c for c in all_chunks if is_chunk_relevant(c["doc_id"], c["text"], q)
            ]
            denom_recall = max(1, len(relevant_total_chunks))
            relevant_retrieved = [
                c for c in retrieved if is_chunk_relevant(c["doc_id"], c["text"], q)
            ]
            hits = len(relevant_retrieved)
            recall_at_k = hits / denom_recall
            precision_at_k = hits / top_k
            doc_hit = any(c["doc_id"] == q["doc_id"] for c in retrieved)

            if gen["abstained"]:
                em, f1 = 0.0, 0.0
            else:
                em, f1 = compute_em_f1(gen["answer"], q.get("all_reference_answers", []))
        else:
            denom_recall = 0
            hits = 0
            recall_at_k = np.nan
            precision_at_k = np.nan
            doc_hit = False
            em = 1.0 if gen["abstained"] else 0.0
            f1 = 1.0 if gen["abstained"] else 0.0

        rows.append(
            {
                "config": config["name"],
                "question_id": q["question_id"],
                "doc_id": q["doc_id"],
                "is_impossible": q["is_impossible"],
                "question": q["question"],
                "reference_answer": q.get("reference_answer") or "[UNANSWERABLE]",
                "rag_answer": gen["answer"],
                "abstained": gen["abstained"],
                "em": em,
                "f1": f1,
                "top_k": top_k,
                "relevant_in_top_k": hits,
                "total_relevant_in_corpus": denom_recall,
                "recall_at_k": recall_at_k,
                "precision_at_k": precision_at_k,
                "doc_hit_at_k": doc_hit,
                "retrieved_doc_ids": ",".join(c["doc_id"] for c in retrieved),
                "inference_ms": gen["inference_ms"],
            }
        )

    df = pd.DataFrame(rows)
    ans_df = df[~df["is_impossible"]]
    unans_df = df[df["is_impossible"]]
    summary = {
        "config": config["name"],
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "total_chunks_indexed": len(all_chunks),
        "recall_at_k_mean": round(float(ans_df["recall_at_k"].mean()), 4),
        "precision_at_k_mean": round(float(ans_df["precision_at_k"].mean()), 4),
        "doc_hit_rate_at_k": round(float(ans_df["doc_hit_at_k"].mean()), 4),
        "answerable_em": round(float(ans_df["em"].mean()), 4),
        "answerable_f1": round(float(ans_df["f1"].mean()), 4),
        "unanswerable_abstention_acc": round(float(unans_df["abstained"].mean()), 4),
        "overall_em": round(float(df["em"].mean()), 4),
        "overall_f1": round(float(df["f1"].mean()), 4),
        "mean_inference_ms": round(float(df["inference_ms"].mean()), 2),
        "relevance_definition": (
            "Un chunk es relevante si pertenece al doc_id esperado AND contiene la respuesta "
            "normalizada o >=50% de los tokens del evidence_span."
        ),
        "denominators": {
            "Precision@k": f"k = {top_k} fragmentos recuperados por consulta",
            "Recall@k": "total_relevant_in_corpus = cantidad total de chunks relevantes en el índice para esa pregunta",
        },
    }
    return df, summary


def evaluate_test_baseline_vs_rag(
    best_config: dict[str, Any],
    test_questions: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evalúa las 20 preguntas reservadas: LLM sin documentos vs Sistema RAG definitivo."""
    # Reconstruir índice de producción definitivo en DEFAULT_INDEX_DIR
    index_documents(
        docs=corpus,
        chunk_size=best_config["chunk_size"],
        chunk_overlap=best_config["chunk_overlap"],
        index_dir=DEFAULT_INDEX_DIR,
        reset=True,
    )
    chunks_file = DEFAULT_CHUNKS_DIR / f"chunks_{best_config['chunk_size']}_{best_config['chunk_overlap']}.json"
    all_chunks = json.loads(chunks_file.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    for q in test_questions:
        base = query_baseline_no_docs(q["question"])
        retrieved = retrieve_chunks(
            question=q["question"],
            top_k=best_config["top_k"],
            index_dir=DEFAULT_INDEX_DIR,
        )
        rag = generate_answer(question=q["question"], retrieved_chunks=retrieved)

        for mode, out in [("baseline_no_docs", base), ("rag_system", rag)]:
            if not q["is_impossible"]:
                if out["abstained"]:
                    em, f1 = 0.0, 0.0
                else:
                    em, f1 = compute_em_f1(out["answer"], q.get("all_reference_answers", []))
                relevant_total = max(
                    1,
                    sum(1 for c in all_chunks if is_chunk_relevant(c["doc_id"], c["text"], q)),
                )
                hits = (
                    sum(1 for c in retrieved if is_chunk_relevant(c["doc_id"], c["text"], q))
                    if mode == "rag_system"
                    else 0
                )
                rec = hits / relevant_total if mode == "rag_system" else np.nan
                prec = hits / best_config["top_k"] if mode == "rag_system" else np.nan
            else:
                em = 1.0 if out["abstained"] else 0.0
                f1 = 1.0 if out["abstained"] else 0.0
                rec = np.nan
                prec = np.nan

            rows.append(
                {
                    "mode": mode,
                    "question_id": q["question_id"],
                    "doc_id": q["doc_id"],
                    "is_impossible": q["is_impossible"],
                    "question": q["question"],
                    "reference_answer": q.get("reference_answer") or "[UNANSWERABLE]",
                    "answer": out["answer"],
                    "abstained": out["abstained"],
                    "em": em,
                    "f1": f1,
                    "recall_at_k": rec,
                    "precision_at_k": prec,
                    "retrieved_doc_ids": ",".join(c["doc_id"] for c in retrieved) if mode == "rag_system" else "",
                    "inference_ms": out["inference_ms"],
                }
            )

    df = pd.DataFrame(rows)
    summary = {}
    for mode, grp in df.groupby("mode", sort=False):
        ans = grp[~grp["is_impossible"]]
        unans = grp[grp["is_impossible"]]
        summary[mode] = {
            "answerable_em": round(float(ans["em"].mean()), 4),
            "answerable_f1": round(float(ans["f1"].mean()), 4),
            "false_abstention_rate": round(float(ans["abstained"].mean()), 4),
            "unanswerable_abstention_acc": round(float(unans["abstained"].mean()), 4),
            "overall_em": round(float(grp["em"].mean()), 4),
            "overall_f1": round(float(grp["f1"].mean()), 4),
            "recall_at_k": round(float(ans["recall_at_k"].mean()), 4) if mode == "rag_system" else None,
            "precision_at_k": round(float(ans["precision_at_k"].mean()), 4) if mode == "rag_system" else None,
            "mean_inference_ms": round(float(grp["inference_ms"].mean()), 2),
        }
    return df, summary


def plot_rag_results(dev_summaries: list[dict[str, Any]], test_summary: dict[str, Any]) -> None:
    """Genera gráfico comparativo de recuperación (Dev) y Baseline vs RAG (Test)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Dev retrieval configs
    cfgs = [s["config"] for s in dev_summaries]
    x = np.arange(len(cfgs))
    w = 0.25
    ax1.bar(x - w, [s["recall_at_k_mean"] * 100 for s in dev_summaries], width=w, label="Recall@k")
    ax1.bar(x, [s["precision_at_k_mean"] * 100 for s in dev_summaries], width=w, label="Precision@k")
    ax1.bar(x + w, [s["answerable_f1"] * 100 for s in dev_summaries], width=w, label="Answerable F1")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cfgs)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Porcentaje (%)")
    ax1.set_title("Dev: Comparación de Configuraciones RAG")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Test baseline vs RAG
    modes = ["baseline_no_docs", "rag_system"]
    labels = ["Baseline (Sin Docs)", "Sistema RAG"]
    x2 = np.arange(len(modes))
    ax2.bar(x2 - w, [test_summary[m]["answerable_em"] * 100 for m in modes], width=w, label="Answerable EM")
    ax2.bar(x2, [test_summary[m]["answerable_f1"] * 100 for m in modes], width=w, label="Answerable F1")
    ax2.bar(x2 + w, [test_summary[m]["unanswerable_abstention_acc"] * 100 for m in modes], width=w, label="Abstención")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Porcentaje (%)")
    ax2.set_title("Test (20 reservadas): Sin Documentos vs RAG")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_rag_eval.png", dpi=150)
    plt.close(fig)


def main() -> None:
    corpus = json.loads(DEFAULT_CORPUS_PATH.read_text(encoding="utf-8"))
    dev_questions = json.loads((EVAL_DIR / "dev_questions.json").read_text(encoding="utf-8"))
    test_questions = json.loads((EVAL_DIR / "test_questions.json").read_text(encoding="utf-8"))

    eval_index_dir = ROOT_DIR / "data" / "index" / "eval_tmp"
    dev_dfs = []
    dev_summaries = []

    print("=== 1. Comparando configuraciones de recuperación en DEV (20 preguntas) ===")
    for cfg in RETRIEVAL_CONFIGS:
        df_cfg, sum_cfg = evaluate_config_on_split(cfg, dev_questions, corpus, eval_index_dir)
        dev_dfs.append(df_cfg)
        dev_summaries.append(sum_cfg)
        print(f"Resumen {cfg['name']}:", json.dumps(sum_cfg, ensure_ascii=False))

    # Selección basada exclusivamente en DEV (mayor F1 + Recall@k)
    best_summary = max(
        dev_summaries,
        key=lambda s: (s["overall_f1"], s["recall_at_k_mean"], s["precision_at_k_mean"]),
    )
    best_config = next(c for c in RETRIEVAL_CONFIGS if c["name"] == best_summary["config"])
    print(f"\nConfiguración seleccionada para RAG definitivo: {best_config}")

    print("\n=== 2. Evaluando 20 preguntas reservadas de TEST: Baseline vs RAG ===")
    test_df, test_summary = evaluate_test_baseline_vs_rag(best_config, test_questions, corpus)
    print("Resumen TEST:", json.dumps(test_summary, indent=2, ensure_ascii=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(dev_dfs, ignore_index=True).to_csv(RESULTS_DIR / "rag_dev_comparison.csv", index=False)
    (RESULTS_DIR / "rag_dev_summary.json").write_text(
        json.dumps({"selected_config": best_config, "configs": dev_summaries}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    test_df.to_csv(RESULTS_DIR / "rag_test_comparison.csv", index=False)
    (RESULTS_DIR / "rag_test_summary.json").write_text(
        json.dumps({"selected_config": best_config, "comparison": test_summary}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    plot_rag_results(dev_summaries, test_summary)
    print(f"\nEvaluación RAG guardada en {RESULTS_DIR}.")


if __name__ == "__main__":
    main()
