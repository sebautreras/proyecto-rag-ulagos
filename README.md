# Proyecto RA II: Experimentación con LLMs y Desarrollo de un Sistema RAG

**Asignatura:** Electivo Profesional: Deep Learning
**Docente:** Joel Torres Carrasco
**Integrantes:** Sebastiàn Utreras y Melian Lucabeche

## Estructura del Proyecto

```text
proyecto-rag-ulagos/
├── data/
│   ├── raw/                  # dev-v2.0.json (ignorado en Git) y docs/*.txt limpios
│   ├── processed/            # corpus.json, corpus_metadata.json y chunks_*.json
│   ├── eval/                 # dev_questions.json (20) y test_questions.json (20)
│   └── index/                # Índice vectorial ChromaDB persistente e index_manifest.json
├── notebooks/
│   ├── 01_avance_llm_experiment.ipynb  # Informe Etapa 1 (Avance)
│   └── 02_entrega_final_rag.ipynb      # Informe Etapa 2 (Entrega Final)
├── results/                  # Métricas CSV/JSON, pruebas QA/seguridad y gráficos PNG
├── src/
│   ├── build_corpus.py       # Construcción trazable y deduplicada del corpus
│   ├── run_experiment.py     # Experimento comparativo (120 respuestas en Ollama)
│   ├── analyze_results.py    # Métricas EM, F1, abstención, latencia y matriz de decisión
│   ├── rag_engine.py         # Chunking, embeddings (nomic-embed-text), ChromaDB y generación
│   ├── eval_rag.py           # Comparación Recall@k/Precision@k (Dev) y Baseline vs RAG (Test)
│   ├── api.py                # API FastAPI (/health, /query, /ingest) + interfaz web (/)
│   └── test_suite.py         # Pruebas de calidad, fallas, actualización y prompt injection
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Arquitectura del Sistema RAG

```text
[Documentos .txt / corpus.json]
        │  (Limpieza + Hash SHA-256 + Deduplicación)
        ▼
[Fragmentación (Chunking)] ──► Tamaño / Solapamiento justificado + Metadatos (doc_id, chunk_id, ubicación)
        │
        ▼
[Embeddings: nomic-embed-text] ──► (Ollama /api/embed) ──► [ChromaDB persistente (similitud coseno)]
                                                                   ▲
[Usuario / Interfaz Web] ──► POST /query ──► [FastAPI] ────────────┘ (Top-k fragmentos)
                                                 │
                                                 ▼
                                      [Prompt con <context>...</context>]
                                                 │
                                                 ▼
                                      [Generación: llama3.2:3b] ──► Respuesta + Fuentes verificables
```

- **Modelo de embeddings:** `nomic-embed-text` (dedicado exclusivamente a vectorización).
- **Modelo de generación:** `llama3.2:3b` (seleccionado en el Avance mediante matriz ponderada).

---

## Reproducibilidad — Ejecución Local

### 1. Requisitos previos
- Python `3.10+`
- [Ollama](https://ollama.com/) en ejecución (`http://localhost:11434`)
- Modelos en Ollama:
  ```powershell
  ollama pull llama3.2:3b
  ollama pull qwen2.5:7b
  ollama pull gemma2:9b
  ollama pull nomic-embed-text
  ```

### 2. Instalación y Etapa 1 (Avance)
```powershell
pip install -r requirements.txt
python src/build_corpus.py
python src/run_experiment.py
python src/analyze_results.py
jupyter notebook notebooks/01_avance_llm_experiment.ipynb
```

### 3. Etapa 2 (RAG, Evaluación, Pruebas y API)
```powershell
# 1. Comparar configuraciones de recuperación en DEV (Recall@k, Precision@k) y evaluar TEST (Baseline vs RAG)
python src/eval_rag.py

# 2. Ejecutar suite de calidad, fallas de servicio, actualización documental y prompt injection
python src/test_suite.py

# 3. Levantar API FastAPI + Interfaz Web
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
Luego abre en tu navegador: `http://localhost:8000` (UI de consulta e inspección de fuentes) o `http://localhost:8000/docs` (Swagger).

---

## Despliegue con Docker y Docker Compose

### Servicios y Puertos
| Servicio | Contenedor | Puerto | Función |
| :--- | :--- | :--- | :--- |
| `ollama` | `rag-ollama` | `11434:11434` | Servidor local de LLMs y embeddings |
| `ollama-init` | `rag-ollama-init` | — | Descarga automática de `llama3.2:3b` y `nomic-embed-text` |
| `rag-api` | `rag-fastapi` | `8000:8000` | API FastAPI (`src/api.py`) e interfaz web |

### Variables de Entorno (`rag-api`)
- `OLLAMA_BASE_URL`: URL del servicio Ollama (`http://ollama:11434` en Docker; `http://localhost:11434` en local).
- `LLM_MODEL`: `llama3.2:3b`
- `EMBED_MODEL`: `nomic-embed-text`
- `CHROMA_DIR`: `/app/data/index/chroma_db`
- `MANIFEST_PATH`: `/app/data/index/index_manifest.json`
- `RAG_COLLECTION`: `squad_rag_corpus`

### Volúmenes y Persistencia
- `ollama_data:/root/.ollama`: persiste los pesos descargados de `llama3.2:3b` y `nomic-embed-text` entre reinicios.
- `./data:/app/data`: persiste el corpus, manifiesto de hashes SHA-256 y la base vectorial ChromaDB (`data/index/chroma_db`).

### Levantar el sistema con Docker
```powershell
docker compose up --build -d
```
*(La primera ejecución descargará `llama3.2:3b` y `nomic-embed-text` en el contenedor `ollama-init` antes de iniciar `rag-api`. Si tienes `nvidia-container-toolkit`, descomenta el bloque `deploy.resources` en `docker-compose.yml` para usar GPU).*

---

## Actualización del Índice y Control de Duplicados
- Cada documento se normaliza y se calcula su hash **SHA-256**.
- Si el contenido coincide con otro documento existente (`seen_content_hashes`), se omite para evitar duplicación.
- Si un `doc_id` se modifica, `index_documents()` elimina sus fragmentos previos en ChromaDB y re-indexa únicamente ese documento (o vía `POST /ingest`).

## Limitaciones Conocidas
- Corpus basado en SQuAD 2.0 (en inglés), cuyo contenido público puede formar parte del preentrenamiento de los LLMs evaluados.
- `llama3.2:3b` presenta menor tasa de abstención natural ante preguntas adversarias muy sutiles que `qwen2.5:7b`, lo cual se mitiga parcialmente con el umbral de similitud y las instrucciones en `<context>`.
- En contenedores Docker sin GPU passthrough, la inferencia corre en CPU con mayor latencia que en GPU nativa.
