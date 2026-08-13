# 🚀 BFDL Intelligent Advisor: Enterprise-Grade Financial AI

An enterprise-ready, dual-stream Artificial Intelligence assistant built for Bajaj Finserv Direct Limited (BFDL). This system bridges deterministic structured data lookups with an unstructured multi-modal Retrieval-Augmented Generation (RAG) pipeline to guarantee zero-hallucination financial advisories, automated cross-selling, and deep document extraction.

## 🌟 Executive Summary

Standard RAG pipelines fail in banking due to numerical hallucinations and the inability to parse complex visual financial factsheets. This project solves both via a **Hybrid Routing Architecture**. It isolates sensitive customer banking data (Pandas Core) from generative memory while utilizing a highly resilient Multi-Modal Vision OCR pipeline to extract data from 65-page mutual fund factsheets into a local FAISS vector store.

---

## 🏗️ System Architecture

The application utilizes a Dual-Stream logic flow to strictly isolate deterministic math from generative language tasks.

```text
 ┌──────────────────────┐         ┌─────────────────────────┐
 │  1. FRONTEND / UI    │         │  2. ROUTING & AGENT     │
 │  • Streamlit Web App │ ──────► │  • Agent Core (Orchestrator)│
 │  • Voice (Whisper STT│         │  • Groq LPU (LLaMA-3.3-70B)
 └──────────────────────┘         └────────────┬────────────┘
                                               │
                                       (Hybrid Routing)
                                               │
                        ┌──────────────────────┴──────────────────────┐
                        ▼                                             ▼
         ┌─────────────────────────────┐               ┌─────────────────────────────┐
         │ 3A. STRUCTURED PIPELINE     │               │ 3B. UNSTRUCTURED PIPELINE   │
         │ • Pandas Core Engine        │               │ • FAISS Vector Store        │
         │ • Customer_Data_.csv        │               │ • PyMuPDF & Vision OCR      │
         │ • Deterministic Cross-Sell  │               │ • Factsheet_July-2026.pdf   │
         └──────────────┬──────────────┘               └──────────────┬──────────────┘
                        │                                             │
                        └──────────────────────┬──────────────────────┘
                                               │
                                               ▼
                                ┌─────────────────────────────┐
                                │  4. SAFETY & GUARDRAILS     │
                                │  • Zero-Hallucination Checks│
                                │  • "Manual Human Review"    │
                                └─────────────────────────────┘

```

---

## 🛠️ Tech Stack & Model Configurations

### 1. Large Language Model (LLM) Inference Core

* **Provider/Hardware:** Groq LPUs (Language Processing Units) for ultra-low latency.
* **Model:** `llama-3.3-70b-versatile`
* **Parameters:** `temperature=0.05` to `0.1` (Forces strict factual adherence), `max_tokens=1024`.
* **Prompting Tech:** Persona assignment, XML tag context bounding (`<user_context>`, `<rag_context>`), and hardcoded negative constraints.

### 2. Multi-Modal Vision & RAG Pipeline

* **Vision Model:** `qwen/qwen3.6-27b` via Groq. Evaluates PDF charts, tables, and risk-o-meters, converting them into structured Markdown.
* **Text Extraction:** PyMuPDF (`fitz`) for digital paragraph extraction.
* **Embedding Model:** HuggingFace `all-MiniLM-L6-v2` (384-dimensional dense vectors, 256 max sequence length).
* **Vector Database:** FAISS (`faiss-cpu`), operating on Exact L2 (Euclidean) distance matching. Indexed 389 chunks locally.

### 3. Deterministic Banking Engine

* **Framework:** Pandas & NumPy.
* **Mechanism:** Queries `Customer_Data_.csv` for exact loan numbers, EMIs, and tenures. Evaluates `DPD_30`, `DPD_90`, and `App_score` to programmatically trigger tailored mutual fund cross-sell prompts for low-risk customers.

### 4. Telemetry & User Interface

* **Framework:** Streamlit & `audio-recorder-streamlit`.
* **Speech-to-Text:** Groq `whisper-large-v3` for sub-second voice transcription.
* **Observability:** Custom real-time tracking for millisecond execution latency, token utilization, and dynamic USD cost calculations.

### 5. Automated CI/CD Evaluation

* **Framework:** Promptfoo (`promptfooconfig.yaml`).
* **Test Coverage:** Validates deterministic accuracy, semantic RAG grounding, unauthenticated access blocking, and out-of-domain prompt refusals.

---

## 🚀 Core Engineering Highlights (For Revision)

### 1. Zero-Hallucination Guardrails

To prevent the LLM from guessing financial figures, the prompt engineering mandates strict deterministic grounding. If an unauthenticated user asks for loan details, or if data is missing, the LLM intercepts the generation and defaults to:
`⚠️ Action Required: Requires Manual Human Review - Details not present in official system records.`

### 2. Vision API Circuit Breaker & Key Rotation

Processing 65 pages of dense financial charts frequently hits third-party API rate limits (HTTP 429) or authentication drops (HTTP 401). The `run_ingest.py` script implements a robust **Circuit Breaker & Redundancy Pool**:

* Wraps the Vision API in an automated rotation loop.
* If a key fails, it catches the exception, prints a warning, seamlessly rotates to the next API key in the `.env` pool, and retries the exact chunk.
* If all keys fail, it degrades gracefully, falling back to digital PyMuPDF text parsing to guarantee 100% indexing uptime without crashing the application.

### 3. Rule-Based Cross-Selling

Instead of generic advice, the system acts as an active financial advisor. The backend calculates credit health dynamically. If a customer demonstrates zero historical default (`DPD = NaN`) and a high `App_score`, it injects contextual rules directing the LLM to pitch specific Bajaj AMC Mutual Funds based on the user's active portfolio.

---

## 💻 Installation & Setup

### 1. Clone & Environment Setup

```bash
git clone https://github.com/Gaikwad1508/BFDL_GenAI_Hackathon.git
cd BFDL_GenAI_Hackathon
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\Activate.ps1

```

### 2. Install Dependencies

```bash
pip install -r requirements.txt

```

### 3. Environment Variables (`.env`)

Create a `.env` file in the root directory. Add multiple Groq API keys separated by commas to enable the automated Vision API rotation pool:

```text
GROQ_API_KEY_POOL=gsk_key1_here,gsk_key2_here,gsk_key3_here

```

---

## 🏃‍♂️ Usage Instructions

### Step 1: Run Multi-Modal Data Ingestion

Process the PDF factsheet and build the local FAISS index.

```bash
python run_ingest.py

```

*Note: Watch the terminal to see the API Key rotation logic and dual-stream parsing in real-time.*

### Step 2: Launch the Application

```bash
streamlit run app.py

```

### Step 3: Run Automated Prompt Evaluations

Test the application's guardrails using Promptfoo.

```bash
npx promptfoo eval

```