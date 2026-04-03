# Astra: Autonomous Offline AI Response System

Astra is an **offline-first**, **edge-oriented** assistant stack that combines:

- **Local RAG** over curated medical, disaster, and education references  
- **Multi-agent orchestration** (input → context → reasoning → validation → action)  
- **Gemma-class reasoning** via **Ollama** (primary) with **Hugging Face** and **RAG-only** fallbacks  
- **Explainable outputs**: decision, reasoning summary, confidence, next steps  
- **Multimodal hooks**: image captioning (BLIP) and offline speech-to-text (faster-whisper)  

> **Disclaimer:** Medical content is for **basic triage education** only—not diagnosis or treatment. Always follow licensed professionals and local emergency procedures.

---

## Architecture (text)

```
                    ┌─────────────────────────────────────────┐
                    │            FastAPI (/analyze)             │
                    └────────────────────┬────────────────────┘
                                         │
         ┌───────────────────────────────┼───────────────────────────────┐
         ▼                               ▼                               ▼
 ┌───────────────┐               ┌────────────────┐               ┌─────────────────┐
 │  InputAgent   │               │ Multimodal Svc │               │   Health /docs  │
 │ normalize text│               │ BLIP / Whisper │               │                 │
 │ + captions    │               └────────────────┘               └─────────────────┘
 └───────┬───────┘
         ▼
 ┌───────────────┐     embed (MiniLM)      ┌──────────────────────────────┐
 │ ContextAgent  │ ───────────────────────▶│ FAISS + metadata.json (local) │
 │  retrieve.py  │ ◀───────────────────────│ built by rag/embed.py         │
 └───────┬───────┘                         └──────────────────────────────┘
         ▼
 ┌───────────────┐     HTTP localhost     ┌──────────────────────────────┐
 │ReasoningAgent │ ──────────────────────▶│ Ollama: gemma:7b (preferred)  │
 │ JSON contract │ ◀──────────────────────│ fallback: tinyllama + RAG-only│
 └───────┬───────┘                         └──────────────────────────────┘
         ▼
 ┌───────────────┐
 │ValidationAgent│── confidence + uncertainty notes
 └───────┬───────┘
         ▼
 ┌───────────────┐
 │  ActionAgent  │── ensure actionable next steps
 └───────────────┘
```

---

## Repository layout

```
gemma-4.0/
├── astra/
│   ├── main.py              # FastAPI app
│   ├── config.py
│   ├── agents/              # Input, Context, Reasoning, Validation, Action + orchestrator
│   ├── api/routes.py        # /analyze, /explain, /health
│   ├── models/              # Ollama, HF Gemma helpers, RAG fallback
│   ├── rag/
│   │   ├── embed.py         # documents → embeddings → FAISS
│   │   └── retrieve.py      # query → embedding → similarity → chunks
│   └── services/            # multimodal, explainability payload
├── data/                    # Offline knowledge (markdown)
│   ├── medical/
│   ├── disaster/
│   └── education/
├── rag_index/               # Generated after embed (gitignored by default)
├── examples/ollama_generate.py
├── frontend/index.html      # Optional minimal UI (no build step)
├── tests/
├── requirements.txt
└── README.md
```

---

## Prerequisites

- Python **3.10+**  
- (Recommended) **[Ollama](https://ollama.com)** for local Gemma-class inference  
- **ffmpeg** on the server if you use audio upload with faster-whisper  

---

## 1. Gemma / Gemma-class local setup (mandatory path)

### Option A — Ollama (preferred)

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma:7b
ollama run gemma:7b
```

- **Generate API:** `POST http://localhost:11434/api/generate`  
- **Example body:**

```json
{
  "model": "gemma:7b",
  "prompt": "Explain flood evacuation priorities in 3 bullets.",
  "stream": false,
  "options": { "temperature": 0.2 }
}
```

**Python (`requests`):** see `examples/ollama_generate.py` or:

```python
import requests

r = requests.post(
    "http://127.0.0.1:11434/api/generate",
    json={
        "model": "gemma:7b",
        "prompt": "Summarize START-style triage in one paragraph.",
        "stream": False,
        "options": {"temperature": 0.2},
    },
    timeout=120,
)
print(r.json().get("response", ""))
```

> **Note:** Ollama model tags evolve. If `gemma:7b` is unavailable in your build, try `gemma2:2b`, `gemma2:9b`, or `gemma3` variants and set `ASTRA_OLLAMA_MODEL` accordingly.

Configure Astra:

```bash
export ASTRA_OLLAMA_MODEL=gemma:7b
export ASTRA_OLLAMA_FALLBACK_MODEL=tinyllama
```

### Option B — Hugging Face (advanced, quantized)

```bash
pip install transformers accelerate bitsandbytes sentencepiece torch
```

Use `astra/models/hf_gemma.py`:

- `load_model_4bit(model_id)` — NF4 4-bit, `device_map="auto"`  
- `load_model_8bit(model_id)` — 8-bit LLM.int8()  
- `generate_hf(model, tokenizer, prompt)` — sample inference  

Uncomment and adapt the `__main__` example in that file for a local Gemma instruction-tuned checkpoint you are licensed to use. After weights are cached, inference is offline.

### Option C — Edge optimization

| Format        | Role                          | Tradeoff                          |
|---------------|-------------------------------|-----------------------------------|
| **GGUF**      | `llama.cpp` / Ollama          | Lowest RAM vs quality tuning knobs |
| **4-bit NF4** | HF + bitsandbytes on GPU      | Strong quality, needs GPU driver   |
| **Ollama**    | Easiest ops for field laptops | Pull once, run offline             |

**RAM / device (rule of thumb):** 7B Q4 often needs **~5–8 GB** RAM/VRAM depending on context; 2B-class fits **edge SBCs** better. Prefer smaller instruct models when power and thermals are constrained.

---

## 2. Install Astra (Python)

```bash
cd gemma-4.0
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Build the **offline vector index** (downloads embedding model once, then works offline):

```bash
python -m astra.rag.embed
```

This writes to `rag_index/` (`index.faiss`, `metadata.json`).

---

## 3. Run the API

```bash
uvicorn astra.main:app --host 127.0.0.1 --port 8000
```

- **Swagger:** http://127.0.0.1:8000/docs  
- **Health:** `GET /health`  
- **Analyze:** `POST /analyze` (multipart: `text`, optional `domain`, `image`, `audio`)  
- **JSON analyze:** `POST /analyze/json`  
- **Explain payload:** `POST /explain`  

**Optional UI:** open `frontend/index.html` (from a static server if needed) and set the API base URL.

---

## 4. Sample requests

### Medical (triage education)

```bash
curl -s -X POST http://127.0.0.1:8000/analyze/json \
  -H "Content-Type: application/json" \
  -d '{"text":"Sudden one-sided weakness and slurred speech. What should we do?", "domain":"medical"}'
```

### Disaster

```bash
curl -s -X POST http://127.0.0.1:8000/analyze/json \
  -H "Content-Type: application/json" \
  -d '{"text":"Earthquake just happened indoors — what is the first action?", "domain":"disaster"}'
```

### Education

```bash
curl -s -X POST http://127.0.0.1:8000/analyze/json \
  -H "Content-Type: application/json" \
  -d '{"text":"How do I add two fractions with different denominators?", "domain":"education"}'
```

---

## 5. Tests

```bash
pip install -r requirements.txt
pytest tests/test_pipeline.py -q
```

---

## 6. Three-minute hackathon demo script

1. **0:00–0:30** — Show `data/` corpora: medical first aid, disaster guides, school STEM refs.  
2. **0:30–1:00** — Run `python -m astra.rag.embed`; open `rag_index/` to prove local artifacts.  
3. **1:00–1:45** — Start Ollama with `gemma:7b`, launch `uvicorn`, hit `/analyze/json` with a **stroke FAST** prompt; point at **decision + confidence + next steps**.  
4. **1:45–2:30** — Upload an **image** via `/analyze` (BLIP caption → Gemma reasoning).  
5. **2:30–3:00** — Disconnect Wi‑Fi, repeat query: **RAG + local model** still respond; summarize **rural / disaster / field clinic** value.

---

## 7. Real-world impact (positioning)

- **Healthcare:** reinforces **red-flag recognition** and **first-aid sequencing** using **offline** references—critical when connectivity fails.  
- **Disaster response:** packages **protocols and hazard-specific checklists** for command posts and community hubs.  
- **Rural education:** gives **STEM primers** where bandwidth and devices are limited.  

---

## 8. Key differentiators

- **No cloud dependency** in the inference path once models and index exist.  
- **Explicit JSON explainability contract** on every analysis.  
- **Domain-aware retrieval** with graceful **cross-domain fill**.  
- **Triple model strategy:** Ollama Gemma → smaller Ollama model → **RAG-only** text fallback.  

---

## Environment variables

| Variable                     | Default                         | Purpose                |
|-----------------------------|---------------------------------|------------------------|
| `ASTRA_OLLAMA_BASE_URL`     | `http://127.0.0.1:11434`        | Ollama API             |
| `ASTRA_OLLAMA_MODEL`        | `gemma:7b`                      | Primary LLM            |
| `ASTRA_OLLAMA_FALLBACK_MODEL` | `tinyllama`                   | Secondary LLM          |
| `ASTRA_DATA_DIR`            | `<project>/data`                | Knowledge markdown     |
| `ASTRA_RAG_INDEX_DIR`       | `<project>/rag_index`          | FAISS output           |

(`data_dir` / `rag_index_dir` are derived from `ASTRA_PROJECT_ROOT` if you extend `config.py`.)

---

## License / data

Bundled markdown is **synthetic / educational** reference material for demonstration. Replace or extend with **organization-approved** clinical and operational content before production medical or incident use.
