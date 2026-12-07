"""API REST con FastAPI e interfaz web para inspección de fuentes del sistema RAG."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_engine import (
    COLLECTION_NAME,
    DEFAULT_INDEX_DIR,
    DEFAULT_MANIFEST_PATH,
    EMBED_MODEL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    IndexNotReadyError,
    OllamaServiceError,
    answer_query,
    get_chroma_collection,
    index_documents,
)

INDEX_DIR = Path(os.getenv("CHROMA_DIR", str(DEFAULT_INDEX_DIR)))
MANIFEST_PATH = Path(os.getenv("MANIFEST_PATH", str(DEFAULT_MANIFEST_PATH)))

app = FastAPI(
    title="Proyecto RA II — Sistema RAG con Ollama",
    description="API de consulta documental trazable con ChromaDB, nomic-embed-text y llama3.2:3b.",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000, description="Pregunta en lenguaje natural")
    top_k: int = Field(default=3, ge=1, le=10, description="Cantidad de fragmentos a recuperar")

    @field_validator("question")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("La pregunta no puede estar vacía ni contener solo espacios.")
        return cleaned


class SourceItem(BaseModel):
    doc_id: str | None
    chunk_id: str | None
    title: str | None
    source: str | None
    access_date: str | None
    location: str | None
    score: float
    text: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    sources: list[SourceItem]
    llm_model: str
    embed_model: str
    latency_ms: float
    inference_ms: float


class IngestDocumentRequest(BaseModel):
    doc_id: str = Field(..., min_length=2, max_length=64)
    title: str = Field(..., min_length=2, max_length=200)
    text: str = Field(..., min_length=20, max_length=50000)
    source: str = Field(default="Actualización manual")
    location: str = Field(default="Sección única")


HTML_UI = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sistema RAG — Proyecto RA II (ULagos)</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --err: #ef4444; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    .container { max-width: 960px; margin: 2rem auto; padding: 0 1rem; }
    .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1rem; margin-bottom: 1.5rem; }
    .badge { padding: 0.3rem 0.75rem; border-radius: 999px; font-size: 0.85rem; font-weight: 600; background: #334155; }
    .badge.ok { background: rgba(34,197,94,.2); color: #86efac; }
    .badge.err { background: rgba(239,68,68,.2); color: #fca5a5; }
    .card { background: var(--card); border-radius: 12px; padding: 1.25rem; margin-bottom: 1.25rem; border: 1px solid #334155; }
    textarea { width: 100%; padding: 0.75rem; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: var(--text); font-size: 1rem; resize: vertical; }
    .controls { display: flex; gap: 1rem; align-items: center; margin-top: 0.75rem; flex-wrap: wrap; }
    input[type="number"] { width: 70px; padding: 0.45rem; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: var(--text); }
    button { background: var(--accent); color: #0f172a; font-weight: 700; border: none; padding: 0.6rem 1.25rem; border-radius: 8px; cursor: pointer; }
    button:disabled { opacity: 0.5; cursor: wait; }
    .source { background: #0f172a; border-left: 4px solid var(--accent); padding: 0.85rem; border-radius: 6px; margin-top: 0.75rem; }
    .source-meta { font-size: 0.82rem; color: var(--muted); margin-bottom: 0.35rem; }
    .abstained { color: var(--warn); font-weight: 700; }
    .grounded { color: var(--ok); font-weight: 700; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1 style="margin:0;">Sistema RAG Documental</h1>
        <small style="color: var(--muted);">Generación: llama3.2:3b | Embeddings: nomic-embed-text | Vector DB: ChromaDB</small>
      </div>
      <span id="healthBadge" class="badge">Verificando estado...</span>
    </div>

    <div class="card">
      <label for="question"><strong>Consulta al corpus documental:</strong></label>
      <textarea id="question" rows="3" placeholder="Ej: In what country is Normandy located?"></textarea>
      <div class="controls">
        <label>Top-K fragmentos: <input id="topK" type="number" min="1" max="10" value="3" /></label>
        <button id="askBtn" onclick="sendQuery()">Consultar RAG</button>
      </div>
    </div>

    <div id="resultCard" class="card" style="display:none;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
        <h2 style="margin:0;">Respuesta</h2>
        <span id="statusTag"></span>
      </div>
      <p id="answerText" style="font-size:1.1rem; margin:0.75rem 0;"></p>
      <small id="metricsText" style="color:var(--muted);"></small>
      <h3 style="margin-top:1.25rem; margin-bottom:0.25rem;">Fuentes y Fragmentos Recuperados</h3>
      <div id="sourcesList"></div>
    </div>
  </div>

  <script>
    async function checkHealth() {
      const badge = document.getElementById('healthBadge');
      try {
        const res = await fetch('/health');
        const data = await res.json();
        if (res.ok) {
          badge.textContent = `Operativo (${data.indexed_chunks} fragmentos)`;
          badge.className = 'badge ok';
        } else {
          badge.textContent = `Degradado: ${data.detail || 'Error'}`;
          badge.className = 'badge err';
        }
      } catch (e) {
        badge.textContent = 'API sin conexión';
        badge.className = 'badge err';
      }
    }

    async function sendQuery() {
      const q = document.getElementById('question').value;
      const topK = parseInt(document.getElementById('topK').value, 10) || 3;
      const btn = document.getElementById('askBtn');
      const card = document.getElementById('resultCard');
      btn.disabled = true;
      btn.textContent = 'Consultando...';
      try {
        const res = await fetch('/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, top_k: topK })
        });
        const data = await res.json();
        card.style.display = 'block';
        if (!res.ok) {
          document.getElementById('statusTag').innerHTML = '<span style="color:#ef4444;">Error HTTP ' + res.status + '</span>';
          document.getElementById('answerText').textContent = JSON.stringify(data.detail);
          document.getElementById('metricsText').textContent = '';
          document.getElementById('sourcesList').innerHTML = '';
          return;
        }
        document.getElementById('statusTag').innerHTML = data.abstained
          ? '<span class="abstained">Abstención por falta de evidencia</span>'
          : '<span class="grounded">Respuesta fundamentada</span>';
        document.getElementById('answerText').textContent = data.answer;
        document.getElementById('metricsText').textContent =
          `Latencia total: ${data.latency_ms} ms | Inferencia LLM: ${data.inference_ms} ms | LLM: ${data.llm_model} | Embeddings: ${data.embed_model}`;
        const list = document.getElementById('sourcesList');
        list.innerHTML = data.sources.map(s => `
          <div class="source">
            <div class="source-meta">
              <strong>${s.doc_id}</strong> (${s.chunk_id}) — <em>${s.title}</em> | ${s.location} | Similitud coseno: <strong>${s.score}</strong>
            </div>
            <div>${s.text}</div>
          </div>
        `).join('');
      } finally {
        btn.disabled = false;
        btn.textContent = 'Consultar RAG';
      }
    }

    checkHealth();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def ui_home() -> HTMLResponse:
    """Sirve la interfaz web para realizar consultas e inspeccionar fuentes."""
    return HTMLResponse(content=HTML_UI)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Verifica disponibilidad del índice vectorial y conectividad con Ollama."""
    index_ok = False
    chunk_count = 0
    index_error = None
    try:
        col = get_chroma_collection(index_dir=INDEX_DIR, collection_name=COLLECTION_NAME)
        chunk_count = col.count()
        index_ok = chunk_count > 0
    except IndexNotReadyError as exc:
        index_error = str(exc)

    ollama_ok = False
    ollama_error = None
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        ollama_ok = True
    except requests.RequestException as exc:
        ollama_error = str(exc)

    if not index_ok or not ollama_ok:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "degraded",
                "index_ok": index_ok,
                "indexed_chunks": chunk_count,
                "index_error": index_error,
                "ollama_ok": ollama_ok,
                "ollama_error": ollama_error,
            },
        )

    return {
        "status": "ok",
        "index_ok": True,
        "indexed_chunks": chunk_count,
        "ollama_ok": True,
        "llm_model": LLM_MODEL,
        "embed_model": EMBED_MODEL,
    }


@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest) -> dict[str, Any]:
    """Ejecuta una consulta RAG validada y retorna respuesta con referencias verificables."""
    try:
        return answer_query(
            question=req.question,
            top_k=req.top_k,
            index_dir=INDEX_DIR,
            collection_name=COLLECTION_NAME,
            embed_model=EMBED_MODEL,
            llm_model=LLM_MODEL,
            ollama_url=OLLAMA_BASE_URL,
        )
    except IndexNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Índice documental no disponible: {exc}",
        ) from exc
    except OllamaServiceError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Error al comunicarse con Ollama: {exc}",
        ) from exc


@app.post("/ingest")
def ingest_document(doc: IngestDocumentRequest) -> dict[str, Any]:
    """Permite agregar o actualizar un documento en el índice con control de duplicados."""
    try:
        stats = index_documents(
            docs=[doc.model_dump()],
            chunk_size=350,
            chunk_overlap=60,
            index_dir=INDEX_DIR,
            manifest_path=MANIFEST_PATH,
            collection_name=COLLECTION_NAME,
            embed_model=EMBED_MODEL,
            ollama_url=OLLAMA_BASE_URL,
            reset=False,
        )
        return {"status": "ok", "stats": stats}
    except OllamaServiceError as exc:
        raise HTTPException(status_code=502, detail=f"Error de embeddings en Ollama: {exc}") from exc
