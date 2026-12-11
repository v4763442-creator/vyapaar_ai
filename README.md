# VyapaarAI — Multilingual Intelligent Commerce Discovery Engine

**Discover Smarter. Shop Across Sellers.**

VyapaarAI is an ONDC-inspired multilingual e-commerce discovery platform built for Indian commerce. It combines **BM25 lexical search**, **multilingual FAISS semantic search** (`paraphrase-multilingual-MiniLM-L12-v2`), **Reciprocal Rank Fusion (RRF)**, **SQLite structured filtering & simulated multi-seller comparison**, and a **grounded Gemini + LangChain RAG shopping assistant** inside a consolidated three-section Streamlit application.

> **Prototype Disclaimer:** VyapaarAI is an academic and portfolio prototype built on historical public Flipkart product catalog data (`flipkart_com-ecommerce_sample.csv`) paired with deterministically simulated multi-seller offers, inventory, and delivery estimates. It is **not** connected to a live ONDC network.

---

## Relevance to ONDC

India's **Open Network for Digital Commerce (ONDC)** unbundles buyer apps, seller apps, and logistics across an open protocol. A core challenge in ONDC-scale discovery is:
1. **Multilingual buyer intent** across English, Hindi, and Hinglish (e.g., *"Bhai 1500 ke andar black running shoes dikhao"*).
2. **Heterogeneous seller catalogs** where unstructured merchant notes must be standardized into structured attributes (brand, category, RAM, storage, color, price).
3. **Cross-seller price, stock, and delivery comparison** for the same underlying product rather than locking buyers into a single merchant.

VyapaarAI models these three capabilities end-to-end in a lightweight, interview-explainable architecture.

---

## Key Features

- **Discover & Shop**
  - Natural language search bar with English, Hindi, and Hinglish example queries.
  - Switchable retrieval modes: **Keyword (BM25)**, **Semantic (FAISS Cosine)**, and **Hybrid (RRF, $k=60$)**.
  - Structured SQLite filtering on budget, category, brand, rating, color, specifications, and simulated stock availability, plus sorting by relevance, price, or rating.
  - Product cards with graceful SVG image fallbacks, side-by-side product comparison (up to 4 items), simulated multi-seller price/delivery comparison, and FAISS embedding-based similar-product recommendations.
  - Integrated conversational AI shopping assistant using LangChain + Google Gemini with multi-turn session memory, read-only tool calling, and deterministic offline fallback.
- **Seller Studio**
  - Converts unstructured seller descriptions (e.g., *"Samsung black phone 8gb ram 128gb storage 15000rs."*) into editable structured catalog attributes using Gemini structured outputs (with regex fallback).
  - Validates and publishes new listings directly into SQLite, simulated seller offers, the live FAISS vector index, and the BM25 index.
- **ML Analytics**
  - Interactive Plotly dashboards backed by actual `commerce.db` distributions and `evaluation.py` benchmark outputs (`Precision@5`, `Recall@5`, `NDCG@10`, average latency, budget satisfaction rate, and per-language breakdown).

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Core Language** | Python 3.13 |
| **Data & EDA** | Pandas, NumPy |
| **Lexical Retrieval** | `rank-bm25` (`BM25Okapi`) |
| **Multilingual Embeddings** | Hugging Face `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dim) |
| **Vector Search** | FAISS (`IndexFlatIP` on L2-normalized embeddings) |
| **Hybrid Ranking** | Reciprocal Rank Fusion ($\text{RRF}(d) = \sum_i \frac{1}{k + r_i(d)}$, $k=60$) |
| **Structured Store** | SQLite (`products`, `sellers`, `seller_offers`) |
| **GenAI & RAG** | LangChain (`langchain-core`, `langchain-google-genai`), Google Gemini Flash, Pydantic |
| **Frontend & Charts** | Streamlit, Plotly |
| **Config** | `python-dotenv` |

---

## System Architecture

```text
                        ┌──────────────────────────────────┐
                        │      Streamlit Frontend (app.py) │
                        │  Discover & Shop | Seller Studio │
                        │          | ML Analytics          │
                        └───────────────┬──────────────────┘
                                        │
            ┌───────────────────────────┴───────────────────────────┐
            ▼                                                       ▼
┌───────────────────────────┐                         ┌───────────────────────────┐
│  AI Assistant Layer       │                         │  Core Search Engine       │
│  (ai_assistant.py)        │                         │  (search_engine.py)       │
│  - Gemini Query Parser    │ ── parsed filters ───▶  │  - SQLite Filter Pre-check│
│  - Grounded RAG Chat      │ ◀─ retrieved context ── │  - BM25Okapi (Lexical)    │
│  - Read-Only Tool Calling │                         │  - FAISS IndexFlatIP (384d│
│  - Seller Studio Parser   │                         │  - Hybrid RRF (k = 60)    │
└───────────────────────────┘                         └─────────────┬─────────────┘
                                                                    │
                                    ┌───────────────────────────────┴───────────────────────────────┐
                                    ▼                                                               ▼
                     ┌──────────────────────────────┐                                ┌──────────────────────────────┐
                     │  SQLite (data/commerce.db)   │                                │  FAISS Vector Store          │
                     │  - products (17,697)         │                                │  - products.index (384-dim)  │
                     │  - sellers (15 simulated)    │                                │  - product_ids.json          │
                     │  - seller_offers (53,236)    │                                └──────────────────────────────┘
                     └──────────────────────────────┘
```

### Project Structure

```text
VYAPAAR_AI/
├── data/
│   ├── cleaned_products.csv
│   ├── commerce.db
│   ├── eda_summary.json
│   ├── evaluation_queries.csv
│   └── evaluation_results.json
├── vector_store/
│   ├── products.index
│   └── product_ids.json
├── flipkart_com-ecommerce_sample.csv
├── preprocessing.py
├── search_engine.py
├── ai_assistant.py
├── evaluation.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Dataset Information & Limitations

- **Source:** Flipkart Products Dataset (`flipkart_com-ecommerce_sample.csv`, 20,000 raw records).
- **Preprocessing Results (`data/eda_summary.json`):**
  - Cleaned & deduplicated records: **17,697 products** (2,303 duplicate or invalid-price rows removed).
  - Normalized brands: **3,405** unique brands; **263** main categories.
  - Price range: ₹35 to ₹571,230 (median **₹550**, mean **₹2,124.67**).
  - Products with numeric ratings: **1,730** (many historical rows carry `"No rating available"`).
  - Valid image URLs extracted: **17,694** (note: several historical 2016 Flipkart CDN URLs may fail to load in browsers, so the UI applies an inline SVG fallback).
- **Known Dataset Quirks:**
  - Some apparel rows in the raw dataset place attributes like `"Regular"`, `"Slim"`, or color names in the `brand` field.
  - The `"Mobiles & Accessories"` category in this historical sample is dominated by cases, cables, and screen guards rather than actual smartphones—our RAG assistant explicitly reports this rather than hallucinating phones.
- **Simulated Multi-Seller Ecosystem:**
  - Generated deterministically with `RANDOM_SEED = 42`: **15 simulated sellers** and **53,236 seller offers** (2–4 offers per product with -8% to +12% price variance, ~88% stock availability, and 1–7 day delivery estimates).

---

## Search & RAG Design

1. **Semantic Search:** Encodes product metadata (`product_name`, `brand`, `category_path`, `color`, `specs_text`, `description`) and incoming queries into 384-dimensional L2-normalized vectors using `paraphrase-multilingual-MiniLM-L12-v2`. Because vectors are unit-normalized ($\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$), FAISS `IndexFlatIP` inner product computes exact cosine similarity:
   $$\cos(\theta) = \mathbf{u} \cdot \mathbf{v}$$
   Cosine similarity is displayed directly as a similarity score rather than as a calibrated probability or confidence percentage.
2. **Hybrid Search & RRF:** Combines ranked candidate lists from BM25 and FAISS using Reciprocal Rank Fusion:
   $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{BM25}}(d)} + \frac{1}{k + \text{rank}_{\text{FAISS}}(d)}, \quad k = 60$$
   Structured SQLite filters (budget, brand, category, color, rating, stock) are enforced via eligible-ID pre-filtering and `faiss.IDSelectorBatch` so strict constraints are respected without dropping valid matches.
3. **RAG Workflow:**
   `User Query → Gemini Structured Query Parsing (with heuristic fallback) → Hybrid Retrieval + SQLite Filtering → Grounded Product Context → Gemini (with optional read-only tool calling) → Grounded Recommendation`.
   Retrieved product descriptions are wrapped inside `<CATALOG_DATA>` tags and treated strictly as passive data rather than instructions.

---

## Setup & Execution (Windows 11 / PowerShell)

```powershell
# 1. Create and activate virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment (.env)
Copy-Item .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your_key>

# 4. Run one-time preprocessing (cleaning, SQLite DB, 384-d FAISS embeddings)
python preprocessing.py

# 5. Run retrieval evaluation benchmark (generates data/evaluation_results.json)
python evaluation.py

# 6. Launch Streamlit application
streamlit run app.py
```

*Note: Preprocessing is only required during initial setup or when rebuilding the catalog from scratch. The search engine runs independently even if `GOOGLE_API_KEY` is omitted or Gemini is unavailable.*

---

## Actual Evaluation Results

Evaluated fairly across the **17,697-product corpus** on **36 curated queries** (14 English, 11 Hinglish, 11 Hindi) using raw multilingual queries without LLM query translation (`data/evaluation_results.json`).

> **Benchmark Labeling Note:** Relevance judgments in [evaluation_queries.csv](file:///D:/VYAPAAR_AI/data/evaluation_queries.csv) are **provisional rule-verified SQLite pool labels** constructed from explicit category, keyword, and budget criteria against `commerce.db` (not multi-annotator human relevance labels).

### Overall Comparison

| Method | Precision@5 | Recall@5 | NDCG@10 | Avg Latency (ms) | Budget Satisfaction Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Keyword (BM25)** | 0.2444 | 0.1038 | 0.2715 | 111.65 | 0.8769 |
| **Semantic (FAISS)** | 0.1444 | 0.0720 | 0.1900 | 83.68 | 0.9538 |
| **Hybrid (RRF, k=60)** | **0.2556** | **0.1071** | **0.2894** | 145.08 | 0.9385 |

### Multilingual Breakdown (Raw Queries without LLM Normalization)

| Language | Queries | Keyword P@5 / NDCG@10 | Semantic P@5 / NDCG@10 | Hybrid P@5 / NDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| **English** | 14 | 0.4571 / 0.4872 | 0.2857 / 0.3413 | 0.4286 / 0.4688 |
| **Hinglish** | 11 | 0.2182 / 0.2684 | 0.0545 / 0.0892 | **0.2364 / 0.2781** |
| **Hindi** | 11 | 0.0000 / 0.0000 | **0.0545 / 0.0983** | 0.0545 / 0.0724 |

**Key Takeaways:**
- **Hybrid RRF achieved the highest overall Precision@5 (0.2556), Recall@5 (0.1071), and NDCG@10 (0.2894)** while staying around **145 ms** average CPU latency.
- On **English**, BM25 is strongest on exact product terms, while Hybrid balances lexical precision with semantic recall.
- On **Hinglish**, Hybrid RRF outperformed both standalone BM25 and standalone Semantic search (`0.2781` vs `0.2684` / `0.0892` NDCG@10).
- On **raw Devanagari Hindi**, BM25 scores `0.0000` (zero lexical overlap with English catalog text), whereas multilingual MiniLM embeddings enable cross-lingual retrieval (`0.0983` NDCG@10)—and highlight why pairing semantic search with Gemini/heuristic query normalization is vital in production.

---

## Known Limitations & Future Improvements

- **Simulated Sellers & Historical Catalog:** Seller offers, stock counts, and delivery days are simulated (`RANDOM_SEED = 42`), and historical 2016 Flipkart image URLs may return 404s.
- **Raw Hinglish/Hindi Semantic Ceiling:** General-purpose multilingual MiniLM handles cross-lingual concepts better than BM25, but fine-tuning or adding a cross-encoder reranker on Indian e-commerce pairs would significantly lift Hindi/Hinglish NDCG.
- **Scale:** `IndexFlatIP` performs exact search over 17,697 products in <15 ms; scaling to millions of SKUs requires `IndexIVFPQ` or HNSW + sharded metadata filtering.
- **Human Relevance Evaluation:** Replacing provisional SQLite pool labels with multi-annotator human relevance judgments (or Amazon ESCI independent benchmarking) would strengthen offline validation.

---

## Resume Bullet Points

- Built **VyapaarAI**, an ONDC-inspired multilingual e-commerce discovery engine over **17,697 cleaned Flipkart products** and **53,236 simulated multi-seller offers** in SQLite, combining **BM25**, **384-dim `paraphrase-multilingual-MiniLM-L12-v2` FAISS** search, and **Reciprocal Rank Fusion ($k=60$)**.
- Evaluated retrieval across a **36-query English/Hindi/Hinglish benchmark**, demonstrating that **Hybrid RRF** outperforms standalone BM25 and FAISS overall (**0.2556 Precision@5**, **0.2894 NDCG@10**, **145.1 ms** avg CPU latency) and lifts Hinglish **NDCG@10** to **0.2781** while preserving **93.9%** budget satisfaction.
- Engineered a grounded **LangChain + Gemini Flash** shopping assistant with Pydantic structured query parsing, multi-turn conversational context, read-only tool calling (seller comparison, inventory, similar items), and an AI **Seller Studio** for live catalog standardization and incremental FAISS/BM25 indexing.

---

## Interview Preparation Q&A

1. **How do embeddings work?**
   A pretrained transformer (`paraphrase-multilingual-MiniLM-L12-v2`) tokenizes text into subwords, passes them through 12 transformer layers, and mean-pools token representations into a fixed **384-dimensional dense vector**. Semantically related phrases (even across Hindi and English) map close together in vector space.
2. **How does cosine similarity work (and why normalize before FAISS)?**
   Cosine similarity measures the angle between two vectors: $\frac{\mathbf{u}\cdot\mathbf{v}}{\|\mathbf{u}\|_2\|\mathbf{v}\|_2}$. By L2-normalizing all product and query vectors upfront, $\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$, so inner product (`IndexFlatIP`) equals exact cosine similarity without extra division at query time.
3. **Why is FAISS used?**
   FAISS implements cache-friendly SIMD C++ vector search and supports filtered retrieval (`IDSelectorBatch`), searching 17,697 384-d vectors in milliseconds on CPU while scaling seamlessly to approximate indexes (`IVF`, `HNSW`) at larger catalog sizes.
4. **BM25 vs. Semantic Search?**
   **BM25** excels at exact lexical tokens, SKUs, brand names, and model numbers (e.g., `"8gb"`, `"Sicons"`), but fails on synonyms or cross-script queries (`0.0000` on Devanagari Hindi). **Semantic search** captures intent and cross-lingual meaning, but can dilute exact rare keyword matches.
5. **How do Hybrid Search and RRF work?**
   Instead of normalizing incompatible BM25 (unbounded) and Cosine (`[-1, 1]`) raw scores, **Reciprocal Rank Fusion** merges only document ranks: $\sum \frac{1}{60 + \text{rank}}$. Documents ranked well by either retriever stay near the top, and items strong in both get boosted smoothly without hyperparameter tuning.
6. **How do LangChain and RAG work here?**
   Instead of trusting LLM parametric memory (which causes price/spec hallucinations), the pipeline parses the user query into structured constraints, retrieves grounded records from Hybrid Search + SQLite, injects them into `<CATALOG_DATA>`, and constrains Gemini to cite only retrieved fields or explicitly report missing attributes.
7. **How does tool calling work?**
   Read-only `@tool` functions (`search_products_tool`, `compare_seller_prices_tool`, `get_product_details_tool`, `check_inventory_tool`, `find_similar_products_tool`) are bound via `llm.bind_tools()`. When Gemini emits structured `tool_calls`, Python executes the deterministic lookup and passes `ToolMessage` results back before final synthesis.
8. **How does the system support multilingual search?**
   Two complementary layers: (a) a multilingual Sentence Transformer trained on 50+ languages for cross-lingual semantic retrieval, and (b) Gemini structured query parsing (with Hinglish/Hindi regex fallback) to extract budgets, colors, and normalized English search terms.
9. **How would this scale to millions of products?**
   Replace exact `IndexFlatIP` with **HNSW** or **IVF-PQ** for sub-linear ANN search (quantized memory), move catalog/offers from SQLite to **PostgreSQL** (or partitioned read replicas) with inverted indexes on price/category/stock, batch-compute embeddings on GPU via an async ingestion queue, and add a lightweight **cross-encoder reranker** on the top-50 hybrid candidates.
