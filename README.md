# 🏏 IPL AI Intelligence Platform

> **Production-grade AI system** combining Hybrid RAG, XGBoost ML, LangGraph multi-agent orchestration, and real-time WebSocket inference over 18 seasons of IPL data (2008–2025).

[![CI](https://github.com/your-org/ipl-ai-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/ipl-ai-platform/actions)
[![RAGAS Faithfulness](https://img.shields.io/badge/RAGAS%20Faithfulness-≥0.88-green)](eval/last_ragas_scores.json)
[![Python](https://img.shields.io/badge/python-3.11-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688)](https://fastapi.tiangolo.com)

---

## 🏗️ Architecture Overview

```
User Query
    │
    ▼
┌───────────────────────────────────────────────────────────┐
│                  FastAPI Backend (SSE + WebSocket)         │
│                                                           │
│   ┌─────────────────────────────────────────────────┐    │
│   │              LangGraph Router                   │    │
│   │  STATS │ NARRATIVE │ PREDICTION │ MATCHUP │ T2T │    │
│   └──────────┬──────────────────────────────────────┘    │
│              │                                            │
│   ┌──────────▼──────────┐  ┌───────────────────────┐    │
│   │  Hybrid RAG Pipeline│  │   XGBoost ML Models   │    │
│   │  BGE-M3 + BM25      │  │  Win Prob │ Intent    │    │
│   │  Qdrant + RRF       │  │  SHAP Explanations    │    │
│   │  Cross-Encoder      │  └───────────────────────┘    │
│   └─────────────────────┘                                 │
│              │                                            │
│   ┌──────────▼──────────┐  ┌───────────────────────┐    │
│   │  PostgreSQL + pgvec │  │   Redis Cache          │    │
│   │  18 pre-agg tables  │  │   1hr TTL              │    │
│   └─────────────────────┘  └───────────────────────┘    │
└───────────────────────────────────────────────────────────┘
    │                              │
    ▼                              ▼
Streamlit Frontend          WebSocket Live Feed
Historical Q&A Chat         Per-Ball Intent (<300ms)
```

---

## ✨ Key Features

| Feature | Detail |
|---|---|
| **5 Specialist AI Agents** | StatsQA (Text-to-SQL), NarrativeQA (RAG), Prediction (ML+LLM), Matchup (H2H), TeamVsTeam |
| **Hybrid RAG** | BGE-M3 dense + BM25 sparse → RRF fusion → Cross-encoder reranking |
| **Win Probability** | XGBoost + Optuna (AUC > 0.72) with SHAP explanations |
| **Intent Classifier** | 20-feature XGBoost → 4-class per-ball intent (~71% acc) |
| **Real-time Pipeline** | WebSocket per-ball updates < 300ms (XGBoost + RAG + LLM parallel) |
| **LLM** | GPT-4o-mini exclusively |
| **RAGAS Evaluation** | CI gate blocks deploy if faithfulness < 0.88 |
| **Full Observability** | LangSmith tracing on every agent run |

---

## 📁 Project Structure

```
ipl-ai-platform/
├── data/
│   ├── audit.py            # ydata-profiling data quality audit
│   ├── ingest.py           # ETL: load, clean, normalise, intent-label
│   └── precompute.py       # PostgreSQL schema + all aggregate tables
├── rag/
│   ├── doc_generator.py    # Jinja2 → GPT-4o-mini → 200+ narrative docs
│   └── retriever.py        # BGE-M3 + BM25 + RRF + cross-encoder
├── ml/
│   ├── train_win_prob.py   # XGBoost Model A: win probability
│   └── train_intent.py     # XGBoost Model B: batsman intent
├── agents/
│   └── router.py           # LangGraph: router + 5 agent nodes
├── api/
│   ├── main.py             # FastAPI: /query SSE, /ws/live, /predict_intent
│   └── schemas.py          # Pydantic v2 schemas
├── frontend/
│   └── app.py              # Streamlit: Q&A chat + live intent dashboard
├── eval/
│   ├── ragas_eval.py       # RAGAS evaluation + CI gate
│   └── golden_qa.json      # 200 ground-truth Q&A pairs
├── scripts/
│   ├── setup.py            # Master bootstrap script
│   ├── simulate_match.py   # 2024 IPL Final WebSocket replay
│   └── init_db.sql         # Docker PostgreSQL init
├── tests/                  # Unit tests (pytest)
├── locust_test.py          # Load testing (200 concurrent users)
├── railway.toml            # Railway deployment config
├── docker-compose.yml      # Full local stack (PG + Qdrant + Redis + API + UI)
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## 🚀 Quickstart (Local Docker)

### Prerequisites
- Docker & Docker Compose
- Python 3.11+
- Kaggle account (for dataset download)
- OpenAI API key

### 1. Clone & Configure

```bash
git clone https://github.com/your-org/ipl-ai-platform.git
cd ipl-ai-platform
cp .env.example .env
# Fill in: OPENAI_API_KEY, DATABASE_URL, KAGGLE_USERNAME, KAGGLE_KEY
```

### 2. Start Infrastructure

```bash
docker-compose up postgres qdrant redis -d
```

### 3. Bootstrap the Platform (one-time)

```bash
pip install -r requirements.txt
python scripts/setup.py         # ~45 min first run
# Options:
#   --skip-download   if Kaggle CSVs already in data/raw/
#   --skip-models     skip ML training
#   --skip-docs       skip RAG doc generation
```

### 4. Start the Application

```bash
# Full stack via Docker
docker-compose up

# Or individually:
uvicorn api.main:app --reload          # http://localhost:8000
streamlit run frontend/app.py          # http://localhost:8501
```

---

## 🌐 API Reference

### `POST /query` — SSE Streaming Chat
```bash
curl -N -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"message": "Top 5 wicket-takers in powerplay 2023", "session_id": "abc"}'
```
**Response:** Server-Sent Events stream
- `event: token` — streaming answer tokens
- `event: metadata` — backend used, confidence, sources, cached flag

### `WS /ws/live` — Real-Time Intent
```javascript
const ws = new WebSocket("ws://localhost:8000/ws/live");
ws.send(JSON.stringify({ match_id: "m001", batter: "V Kohli",
  bowler: "JJ Bumrah", over: 18, ball_num: 2, ... }));
// Returns IntentVerdict JSON within 300ms
```

### `POST /predict_intent` — Single-ball Intent (REST)
```bash
curl -X POST http://localhost:8000/predict_intent \
  -H "Content-Type: application/json" \
  -d '{"match_id":"m001","batter":"V Kohli","bowler":"JJ Bumrah","over":18,"ball_num":2,...}'
```

### `GET /health` — Service Status
```bash
curl http://localhost:8000/health
```

### `GET /metrics` — Latest RAGAS Scores
```bash
curl http://localhost:8000/metrics
```

---

## 🤖 The 5 AI Agents

| Agent | Trigger Keywords | Backend | Latency |
|---|---|---|---|
| **StatsQA** | "top", "average", "how many", "best", "rank" | PostgreSQL (Text-to-SQL) | ~2s |
| **NarrativeQA** | "tell me about", "describe", "history", "who is" | Hybrid RAG | ~3s |
| **Prediction** | "who will win", "predict", "chance", "probability" | XGBoost + LLM | ~3s |
| **Matchup** | "vs", "head to head", "how does X bowl to Y" | SQL + RAG | ~4s |
| **TeamVsTeam** | "CSK vs MI", "comparison", "all-time record" | PostgreSQL | ~2s |

---

## 🧠 ML Models

### Model A — Win Probability (XGBoost)
- **Features:** H2H win%, venue win%, avg 1st-inn score, last-5 form, toss factor, squad strength
- **Target:** Match winner (binary)
- **Metric:** AUC > 0.72 on 2024 holdout
- **Extras:** SHAP-based explanation for every prediction

### Model B — Batsman Intent Classifier (XGBoost)
- **Features:** 20 contextual features (phase, RRR, CRR, pressure index, H2H SR, bowler economy…)
- **Classes:** `aggressive` | `defensive` | `neutral` | `pressure_error`
- **Metric:** ~71% accuracy on 2024 holdout
- **Confidence flag:** triggered when H2H sample < 30 balls

---

## 📊 Database Schema

```sql
matches              -- 1 row per match (season, teams, venue, result)
deliveries           -- 1.2M rows (ball-by-ball with intent label + phase)
player_career_stats  -- pre-agg: runs/SR/avg/wickets/economy per player·season·phase
h2h_records          -- batter vs bowler SR/dots/boundaries per phase
venue_stats          -- avg scores, bat-first win%, RR by phase per venue·season
team_form            -- last-5-match form rating per team·season
squad_strength       -- composite strength index per team·season
```

---

## 🔬 RAG Pipeline

```
Query
  │
  ├─► BGE-M3 Embedding → Qdrant HNSW (INT8) ─────── top-50 dense hits
  │
  ├─► BM25 (rank-bm25) ──────────────────────────── top-50 sparse hits
  │
  └─► RRF Fusion (k=60) ─────────────────────────── top-50 fused
         │
         └─► Cross-Encoder (ms-marco-MiniLM-L6) ─── top-8 final docs
                  │
                  └─► GPT-4o-mini → Answer
```

**Document corpus (200+ docs):**
- 18 season narrative summaries
- 100 player profiles (batting + bowling stats + H2H)
- 30+ venue analyses
- Team franchise histories

---

## 📏 RAGAS Evaluation

```bash
python eval/ragas_eval.py
```

| Metric | Target | Description |
|---|---|---|
| Faithfulness | ≥ 0.88 | Are claims grounded in retrieved context? |
| Answer Relevancy | ≥ 0.80 | Does the answer address the question? |
| Context Precision | ≥ 0.75 | Are retrieved docs relevant? |
| Context Recall | ≥ 0.70 | Are all necessary docs retrieved? |

CI/CD blocks Railway deployment if faithfulness < 0.88.

---

## ⚡ Real-Time Pipeline

```
Cricket API WebSocket
        │
        ▼
    BallEvent JSON
        │
   ┌────┴─────────────────────┐
   │ (parallel, asyncio)       │
   ▼                           ▼
XGBoost Intent             RAG Matchup Context
Inference (~20ms)          from Redis/Qdrant (~50ms)
   │                           │
   └────────────┬──────────────┘
                ▼
        GPT-4o-mini Commentary
        (150ms budget)
                │
                ▼
        IntentVerdict WebSocket Push
        Total < 300ms
```

---

## 🧪 Testing

```bash
# Unit tests
pytest tests/ -v

# Load test (200 concurrent users, 60s)
locust -f locust_test.py --headless -u 200 -r 20 -t 60s \
  --host http://localhost:8000

# 2024 IPL Final simulation
python scripts/simulate_match.py
```

---

## 🚂 Deployment (Railway)

```bash
# Install CLI
npm install -g @railway/cli

# Deploy
railway login
railway link
railway up
```

Environment variables to set in Railway dashboard:
```
DATABASE_URL, OPENAI_API_KEY,
QDRANT_URL, QDRANT_API_KEY, REDIS_URL,
LANGCHAIN_API_KEY, LANGCHAIN_TRACING_V2=true
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **LLM** | GPT-4o-mini |
| **Orchestration** | LangGraph 0.1, LangChain 0.2 |
| **Embeddings** | BGE-M3 (BAAI) via sentence-transformers |
| **Vector DB** | Qdrant (HNSW + INT8 quantization) |
| **Sparse Retrieval** | rank-bm25 |
| **Reranker** | ms-marco-MiniLM-L-6-v2 (CrossEncoder) |
| **ML Models** | XGBoost 2.0 + Optuna + SHAP + sklearn calibration |
| **Database** | PostgreSQL 16 + pgvector |
| **Cache** | Redis 7 |
| **API** | FastAPI 0.111, SSE, WebSockets |
| **Frontend** | Streamlit 1.36 + Plotly |
| **Evaluation** | RAGAS 0.1 |
| **Observability** | LangSmith |
| **CI/CD** | GitHub Actions → Railway |
| **Containerisation** | Docker + Docker Compose |

---

## 📄 License

MIT License — see [LICENSE](LICENSE)
