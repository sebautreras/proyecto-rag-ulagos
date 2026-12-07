"""Ejecuta el experimento comparativo del Avance sobre Ollama (3 LLMs x 20 dev x 2 reps = 120).

Guarda resultados detallados en:
- results/avance_raw.json
- results/avance_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
MODELS = ["llama3.2:3b", "qwen2.5:7b", "gemma2:9b"]
SEEDS = [42, 43]  # 2 repeticiones por pregunta y modelo

COMMON_OPTIONS = {
    "temperature": 0.0,
    "top_p": 0.9,
    "top_k": 40,
    "num_ctx": 4096,
    "num_predict": 512,
}

ABSTENTION_TEXT = "Insufficient evidence in the provided context."

SYSTEM_PROMPT = (
    "You are a strict, factual question-answering assistant. "
    "Answer ONLY using the provided context. Do NOT use external or prior knowledge. "
    "If the answer is directly supported by the context, give the shortest exact answer possible "
    "(a short phrase or entity, without extra explanation). "
    f"If the context does not contain enough information to answer with certainty, "
    f"reply exactly with: {ABSTENTION_TEXT}"
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT_DIR / "data" / "processed" / "corpus.json"
DEV_PATH = ROOT_DIR / "data" / "eval" / "dev_questions.json"
RESULTS_DIR = ROOT_DIR / "results"


def build_user_prompt(doc: dict[str, Any], question: str) -> str:
    """Construye el prompt de usuario uniforme para todos los modelos."""
    return (
        f"Context (Document {doc['doc_id']} - {doc['title']}):\n"
        f"\"\"\"\n{doc['text']}\n\"\"\"\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def query_ollama(
    model: str,
    user_prompt: str,
    seed: int,
    keep_alive: str | int = "10m",
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Envía una consulta controlada a /api/chat de Ollama y mide latencias."""
    options = {**COMMON_OPTIONS, "seed": seed}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "keep_alive": keep_alive,
        "options": options,
    }

    t0 = time.perf_counter()
    try:
        resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=timeout_sec)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        data = resp.json()

        load_ms = data.get("load_duration", 0) / 1e6
        prompt_eval_ms = data.get("prompt_eval_duration", 0) / 1e6
        eval_ms = data.get("eval_duration", 0) / 1e6
        total_ms = data.get("total_duration", 0) / 1e6
        inference_ms = prompt_eval_ms + eval_ms
        eval_count = int(data.get("eval_count", 0) or 0)
        tokens_per_sec = (eval_count / (eval_ms / 1000.0)) if eval_ms > 0 else 0.0

        return {
            "response": data.get("message", {}).get("content", "").strip(),
            "done_reason": data.get("done_reason", ""),
            "truncated": data.get("done_reason") == "length",
            "prompt_eval_count": int(data.get("prompt_eval_count", 0) or 0),
            "eval_count": eval_count,
            "load_duration_ms": round(load_ms, 2),
            "prompt_eval_duration_ms": round(prompt_eval_ms, 2),
            "eval_duration_ms": round(eval_ms, 2),
            "inference_duration_ms": round(inference_ms, 2),
            "total_duration_ms": round(total_ms, 2),
            "wall_time_ms": round(wall_ms, 2),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "error": None,
            "options": options,
        }
    except Exception as exc:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "response": "",
            "done_reason": "error",
            "truncated": False,
            "prompt_eval_count": 0,
            "eval_count": 0,
            "load_duration_ms": 0.0,
            "prompt_eval_duration_ms": 0.0,
            "eval_duration_ms": 0.0,
            "inference_duration_ms": 0.0,
            "total_duration_ms": 0.0,
            "wall_time_ms": round(wall_ms, 2),
            "tokens_per_sec": 0.0,
            "error": str(exc),
            "options": options,
        }


def save_outputs(records: list[dict[str, Any]]) -> None:
    """Persiste resultados en JSON completo y CSV tabular."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RESULTS_DIR / "avance_raw.json"
    csv_path = RESULTS_DIR / "avance_results.csv"

    raw_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not records:
        return

    fieldnames = [
        "run_id",
        "timestamp_utc",
        "model",
        "repetition",
        "seed",
        "question_id",
        "doc_id",
        "title",
        "is_impossible",
        "question",
        "reference_answer",
        "response",
        "done_reason",
        "truncated",
        "prompt_eval_count",
        "eval_count",
        "load_duration_ms",
        "prompt_eval_duration_ms",
        "eval_duration_ms",
        "inference_duration_ms",
        "total_duration_ms",
        "wall_time_ms",
        "tokens_per_sec",
        "error",
        "context",
        "config_json",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            csv_row = {k: row.get(k) for k in fieldnames}
            csv_row["config_json"] = json.dumps(row["options"], ensure_ascii=False)
            writer.writerow(csv_row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta experimento comparativo en Ollama.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELS,
        help="Lista de modelos de Ollama a evaluar.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Opcional: limitar número de preguntas (para prueba rápida).",
    )
    args = parser.parse_args()

    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    corpus_map = {d["doc_id"]: d for d in corpus}
    dev_questions = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    if args.limit is not None:
        dev_questions = dev_questions[: args.limit]

    records: list[dict[str, Any]] = []
    run_counter = 0
    total_runs = len(args.models) * len(dev_questions) * len(SEEDS)

    for model in args.models:
        print(f"\n=== Evaluando modelo: {model} ({len(dev_questions) * len(SEEDS)} consultas) ===")
        model_tasks = [
            (rep_idx, seed, q)
            for rep_idx, seed in enumerate(SEEDS, start=1)
            for q in dev_questions
        ]
        for task_idx, (rep_idx, seed, q) in enumerate(model_tasks):
            run_counter += 1
            doc = corpus_map[q["doc_id"]]
            user_prompt = build_user_prompt(doc, q["question"])
            # Liberar VRAM al terminar la última consulta de cada modelo
            keep_alive: str | int = 0 if task_idx == len(model_tasks) - 1 else "10m"

            res = query_ollama(
                model=model,
                user_prompt=user_prompt,
                seed=seed,
                keep_alive=keep_alive,
            )

            record = {
                "run_id": run_counter,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model": model,
                "repetition": rep_idx,
                "seed": seed,
                "question_id": q["question_id"],
                "doc_id": q["doc_id"],
                "title": q["title"],
                "is_impossible": q["is_impossible"],
                "question": q["question"],
                "reference_answer": q.get("reference_answer"),
                "all_reference_answers": q.get("all_reference_answers", []),
                "context": doc["text"],
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                **res,
            }
            records.append(record)

            status = "ERR" if res["error"] else ("TRUNC" if res["truncated"] else "OK")
            print(
                f"[{run_counter}/{total_runs}] {model} | {q['question_id']} rep{rep_idx} | "
                f"{status} | inf={res['inference_duration_ms']:.0f}ms | "
                f"ans={res['response'][:55]!r}"
            )

        # Guardado incremental tras terminar cada modelo
        save_outputs(records)

    print(f"\nExperimento completado: {len(records)} registros guardados en {RESULTS_DIR}.")


if __name__ == "__main__":
    main()
