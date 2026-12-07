"""Construye un subconjunto trazable, deduplicado y controlado de SQuAD 2.0.

Genera:
- data/raw/dev-v2.0.json (descarga oficial si no existe)
- data/raw/docs/doc_01.txt ... doc_16.txt (solo texto limpio, sin preguntas ni respuestas)
- data/processed/corpus.json (16 unidades documentales únicas con metadatos y hash SHA-256)
- data/processed/corpus_metadata.json (ficha técnica completa exigida por la pauta)
- data/eval/dev_questions.json (20 preguntas: 16 respondibles + 4 no respondibles)
- data/eval/test_questions.json (20 preguntas: 16 respondibles + 4 no respondibles)
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SEED = 20261207

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
DOCS_DIR = RAW_DIR / "docs"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
EVAL_DIR = ROOT_DIR / "data" / "eval"


def normalize_whitespace(text: str) -> str:
    """Limpia espacios múltiples y saltos de línea conservando el texto fiel."""
    return re.sub(r"\s+", " ", text).strip()


def sha256_text(text: str) -> str:
    """Retorna el hash SHA-256 de un texto normalizado."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_evidence_sentence(context: str, answer_text: str, answer_start: int) -> str:
    """Extrae la oración exacta del contexto que contiene la respuesta de referencia."""
    if not answer_text:
        return ""
    # Dividir respetando límites simples de oración y localizar el offset
    sentences = re.split(r"(?<=[.!?])\s+", context)
    cursor = 0
    for sent in sentences:
        idx = context.find(sent, cursor)
        end = idx + len(sent)
        if idx <= answer_start < end or answer_text in sent:
            return sent.strip()
        cursor = end
    # Respaldo por ventana de caracteres si la puntuación no delimitó la oración
    start = max(0, answer_start - 100)
    end = min(len(context), answer_start + len(answer_text) + 100)
    return context[start:end].strip()


def download_squad_if_needed(target_path: Path) -> str:
    """Descarga dev-v2.0.json desde la fuente oficial si aún no existe."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if not target_path.exists():
        print(f"Descargando SQuAD 2.0 desde {SQUAD_URL} ...")
        urllib.request.urlretrieve(SQUAD_URL, target_path)
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def select_candidate_paragraphs(squad_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Filtra párrafos únicos con suficientes preguntas respondibles y no respondibles."""
    seen_hashes: set[str] = set()
    seen_titles: set[str] = set()
    candidates: list[dict[str, Any]] = []

    for article in squad_data["data"]:
        title = article["title"].replace("_", " ").strip()
        if title in seen_titles:
            continue

        for para in article["paragraphs"]:
            context = normalize_whitespace(para["context"])
            ctx_hash = sha256_text(context.lower())
            if ctx_hash in seen_hashes:
                continue

            # Longitud manejable y representativa (entre 450 y 1500 caracteres)
            if not (450 <= len(context) <= 1500):
                continue

            answerable = []
            unanswerable = []
            seen_q: set[str] = set()

            for qa in para["qas"]:
                q_text = normalize_whitespace(qa["question"])
                if q_text.lower() in seen_q:
                    continue
                seen_q.add(q_text.lower())

                if qa.get("is_impossible", False):
                    plausible = [
                        normalize_whitespace(p["text"])
                        for p in qa.get("plausible_answers", [])
                        if p.get("text")
                    ]
                    unanswerable.append(
                        {
                            "squad_id": qa["id"],
                            "question": q_text,
                            "plausible_answers": list(dict.fromkeys(plausible)),
                        }
                    )
                else:
                    valid_answers = [
                        a for a in qa.get("answers", []) if a.get("text", "").strip()
                    ]
                    if not valid_answers:
                        continue
                    primary = valid_answers[0]
                    ans_text = normalize_whitespace(primary["text"])
                    # Verificar que la respuesta exista literalmente en el contexto limpio
                    ans_pos = context.find(ans_text)
                    if ans_pos == -1:
                        continue
                    all_ans = list(
                        dict.fromkeys(
                            normalize_whitespace(a["text"]) for a in valid_answers
                        )
                    )
                    answerable.append(
                        {
                            "squad_id": qa["id"],
                            "question": q_text,
                            "reference_answer": ans_text,
                            "all_reference_answers": all_ans,
                            "answer_start": ans_pos,
                            "evidence_span": extract_evidence_sentence(
                                context, ans_text, ans_pos
                            ),
                        }
                    )

            if len(answerable) >= 2 and len(unanswerable) >= 1:
                seen_hashes.add(ctx_hash)
                seen_titles.add(title)
                candidates.append(
                    {
                        "title": title,
                        "context": context,
                        "sha256": ctx_hash,
                        "answerable": answerable,
                        "unanswerable": unanswerable,
                    }
                )
                break  # 1 contexto por artículo para máxima diversidad temática

    return candidates


def build_split_questions(
    selected_docs: list[dict[str, Any]],
    split_name: str,
) -> list[dict[str, Any]]:
    """Construye exactamente 20 preguntas (16 respondibles + 4 no respondibles)."""
    questions: list[dict[str, Any]] = []
    idx = 1

    # 2 preguntas respondibles por cada uno de los 8 documentos = 16 respondibles
    for doc in selected_docs:
        for qa in doc["answerable"][:2]:
            questions.append(
                {
                    "question_id": f"{split_name}_{idx:02d}",
                    "split": split_name,
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "squad_id": qa["squad_id"],
                    "question": qa["question"],
                    "is_impossible": False,
                    "reference_answer": qa["reference_answer"],
                    "all_reference_answers": qa["all_reference_answers"],
                    "evidence_span": qa["evidence_span"],
                }
            )
            idx += 1

    # 1 pregunta no respondible de los primeros 4 documentos = 4 no respondibles
    for doc in selected_docs[:4]:
        qa = doc["unanswerable"][0]
        questions.append(
            {
                "question_id": f"{split_name}_{idx:02d}",
                "split": split_name,
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "squad_id": qa["squad_id"],
                "question": qa["question"],
                "is_impossible": True,
                "reference_answer": None,
                "all_reference_answers": [],
                "evidence_span": None,
                "unanswerable_reason": (
                    f"La pregunta consulta sobre un hecho o detalle ausente en {doc['doc_id']} "
                    f"('{doc['title']}'). Aunque el pasaje comparte palabras clave del tema, "
                    "no contiene evidencia que permita responderla sin suponer o usar conocimiento externo."
                ),
            }
        )
        idx += 1

    return questions


def main() -> None:
    """Genera los archivos del corpus y los conjuntos de evaluación."""
    squad_path = RAW_DIR / "dev-v2.0.json"
    access_date = download_squad_if_needed(squad_path)

    with squad_path.open("r", encoding="utf-8") as f:
        squad_data = json.load(f)

    candidates = select_candidate_paragraphs(squad_data)
    if len(candidates) < 16:
        raise RuntimeError(
            f"Solo se encontraron {len(candidates)} contextos candidatos; se requieren 16."
        )

    # Selección determinista distribuida uniformemente entre los artículos disponibles
    step = max(1, len(candidates) // 16)
    selected = [candidates[i * step] for i in range(16)]

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    corpus_records: list[dict[str, Any]] = []
    for i, item in enumerate(selected, start=1):
        doc_id = f"doc_{i:02d}"
        item["doc_id"] = doc_id
        text = item["context"]

        # Guardar archivo limpio individual (sin preguntas ni respuestas)
        doc_file = DOCS_DIR / f"{doc_id}.txt"
        doc_file.write_text(text + "\n", encoding="utf-8")

        corpus_records.append(
            {
                "doc_id": doc_id,
                "title": item["title"],
                "source": "SQuAD 2.0 (dev-v2.0.json)",
                "source_url": SQUAD_URL,
                "access_date": access_date,
                "license": "CC BY-SA 4.0",
                "language": "en",
                "location": f"Article '{item['title']}', Paragraph 1",
                "char_count": len(text),
                "word_count": len(text.split()),
                "sha256": item["sha256"],
                "text": text,
            }
        )

    # Particiones disjuntas de documentos: 8 para desarrollo, 8 para prueba final
    dev_questions = build_split_questions(selected[:8], "dev")
    test_questions = build_split_questions(selected[8:16], "test")

    (PROCESSED_DIR / "corpus.json").write_text(
        json.dumps(corpus_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (EVAL_DIR / "dev_questions.json").write_text(
        json.dumps(dev_questions, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (EVAL_DIR / "test_questions.json").write_text(
        json.dumps(test_questions, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    total_chars = sum(d["char_count"] for d in corpus_records)
    total_words = sum(d["word_count"] for d in corpus_records)
    metadata = {
        "corpus_name": "Stanford Question Answering Dataset (SQuAD 2.0) — Subconjunto controlado",
        "topic": "Conocimiento general enciclopédico multisectorial (artículos de Wikipedia)",
        "provenance": "Stanford NLP / Rajpurkar et al. (2018)",
        "source_url": SQUAD_URL,
        "reference_urls": [
            "https://rajpurkar.github.io/SQuAD-explorer/",
            "https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset",
        ],
        "access_date": access_date,
        "license": "Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)",
        "redistribution_allowed": True,
        "language": "Inglés (en) — declarado explícitamente, sin traducción automática",
        "formats": ["JSON (origen y corpus procesado)", "TXT (unidades documentales limpias)"],
        "document_count": len(corpus_records),
        "total_characters": total_chars,
        "total_words": total_words,
        "inclusion_criteria": [
            "Párrafos provenientes de dev-v2.0.json entre 450 y 1500 caracteres",
            "Máximo 1 párrafo por artículo temático para evitar redundancia",
            "Presencia de al menos 2 preguntas respondibles con evidencia literal y 1 pregunta no respondible",
        ],
        "exclusion_and_cleaning": [
            "Deduplicación estricta por hash SHA-256 sobre contexto normalizado",
            "Normalización de espacios en blanco",
            "Separación estricta entre unidades documentales (corpus) y preguntas/respuestas de evaluación",
        ],
        "pretraining_contamination_note": (
            "SQuAD 2.0 es un benchmark público ampliamente difundido; es probable que sus "
            "artículos hayan formado parte del preentrenamiento de uno o más modelos evaluados."
        ),
        "evaluation_splits": {
            "dev": {
                "total": len(dev_questions),
                "answerable": sum(1 for q in dev_questions if not q["is_impossible"]),
                "unanswerable": sum(1 for q in dev_questions if q["is_impossible"]),
                "doc_ids": [d["doc_id"] for d in selected[:8]],
            },
            "test": {
                "total": len(test_questions),
                "answerable": sum(1 for q in test_questions if not q["is_impossible"]),
                "unanswerable": sum(1 for q in test_questions if q["is_impossible"]),
                "doc_ids": [d["doc_id"] for d in selected[8:16]],
            },
        },
        "document_ids": [
            {"doc_id": d["doc_id"], "title": d["title"], "sha256": d["sha256"]}
            for d in corpus_records
        ],
    }
    (PROCESSED_DIR / "corpus_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Corpus construido: {len(corpus_records)} documentos únicos ({total_words} palabras).")
    print(f"Dev: {len(dev_questions)} preguntas | Test: {len(test_questions)} preguntas.")


if __name__ == "__main__":
    main()
