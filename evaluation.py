"""
VyapaarAI Search Evaluation & Benchmark (evaluation.py)
-------------------------------------------------------
Evaluates Keyword (BM25), Semantic (FAISS multilingual), and Hybrid (RRF)
retrieval fairly over the same Flipkart product corpus and a 36-query
English / Hindi / Hinglish benchmark.

Note on relevance labels:
  Relevance judgments in `data/evaluation_queries.csv` are provisional,
  rule-verified SQLite pool labels built from explicit category, keyword,
  brand/color, and budget criteria against `data/commerce.db` (not
  multi-annotator human labels).

Run:
    python evaluation.py
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(BASE_DIR / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from search_engine import SearchFilters, VyapaarSearchEngine

DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "commerce.db"
EVAL_QUERIES_PATH = DATA_DIR / "evaluation_queries.csv"
EVAL_RESULTS_PATH = DATA_DIR / "evaluation_results.json"


# 36 curated queries across English (14), Hinglish (11), and Hindi (11)
# Each spec defines ground-truth SQLite matching rules for provisional relevance labels.
BENCHMARK_SPECS: list[dict[str, Any]] = [
    # --- English (14) ---
    {
        "query_id": "Q01",
        "query": "Running shoes under 1500",
        "language": "English",
        "category_type": "Footwear",
        "must_terms": ["shoe"],
        "boost_terms": ["running", "sports", "jogging"],
        "max_price": 1500.0,
    },
    {
        "query_id": "Q02",
        "query": "Best smartphone under 20000",
        "language": "English",
        "category_type": "Mobiles",
        "must_terms": ["phone"],
        "boost_terms": ["smartphone", "mobile", "android", "4g"],
        "max_price": 20000.0,
    },
    {
        "query_id": "Q03",
        "query": "Comfortable shoes for daily walking",
        "language": "English",
        "category_type": "Footwear",
        "must_terms": ["shoe"],
        "boost_terms": ["walking", "casual", "comfort", "sneaker"],
        "max_price": None,
    },
    {
        "query_id": "Q04",
        "query": "Black formal shirt for men",
        "language": "English",
        "category_type": "Clothing",
        "must_terms": ["shirt", "black"],
        "boost_terms": ["formal", "men"],
        "max_price": None,
    },
    {
        "query_id": "Q05",
        "query": "Cotton casual shirt under 1000",
        "language": "English",
        "category_type": "Clothing",
        "must_terms": ["shirt", "cotton"],
        "boost_terms": ["casual", "slim"],
        "max_price": 1000.0,
    },
    {
        "query_id": "Q06",
        "query": "Wireless bluetooth headphones",
        "language": "English",
        "category_type": "Audio",
        "must_terms": ["headphone"],
        "boost_terms": ["bluetooth", "wireless", "headset"],
        "max_price": None,
    },
    {
        "query_id": "Q07",
        "query": "Waterproof laptop backpack",
        "language": "English",
        "category_type": "Bags",
        "must_terms": ["backpack"],
        "boost_terms": ["laptop", "waterproof", "bag"],
        "max_price": None,
    },
    {
        "query_id": "Q08",
        "query": "Analog wrist watch for women under 2000",
        "language": "English",
        "category_type": "Watches",
        "must_terms": ["watch", "women"],
        "boost_terms": ["analog", "wrist"],
        "max_price": 2000.0,
    },
    {
        "query_id": "Q09",
        "query": "Leather belt for men",
        "language": "English",
        "category_type": "Accessories",
        "must_terms": ["belt", "leather"],
        "boost_terms": ["men", "formal"],
        "max_price": None,
    },
    {
        "query_id": "Q10",
        "query": "Cotton double bedsheet",
        "language": "English",
        "category_type": "Home",
        "must_terms": ["bedsheet", "cotton"],
        "boost_terms": ["double", "pillow"],
        "max_price": None,
    },
    {
        "query_id": "Q11",
        "query": "Sicons All Purpose Arnica Dog Shampoo 500 ml",
        "language": "English",
        "category_type": "Pet Supplies",
        "must_terms": ["shampoo", "dog"],
        "boost_terms": ["sicons", "arnica", "500"],
        "max_price": None,
    },
    {
        "query_id": "Q12",
        "query": "Double sofa bed furniture",
        "language": "English",
        "category_type": "Furniture",
        "must_terms": ["sofa", "bed"],
        "boost_terms": ["double", "living"],
        "max_price": None,
    },
    {
        "query_id": "Q13",
        "query": "Non stick frying pan cookware",
        "language": "English",
        "category_type": "Kitchen",
        "must_terms": ["pan"],
        "boost_terms": ["non-stick", "cookware", "fry"],
        "max_price": None,
    },
    {
        "query_id": "Q14",
        "query": "Women ethnic silk saree under 2500",
        "language": "English",
        "category_type": "Clothing",
        "must_terms": ["saree"],
        "boost_terms": ["silk", "women", "ethnic"],
        "max_price": 2500.0,
    },
    # --- Hinglish (11) ---
    {
        "query_id": "Q15",
        "query": "Bhai 1500 ke andar black running shoes dikhao",
        "language": "Hinglish",
        "category_type": "Footwear",
        "must_terms": ["shoe", "black"],
        "boost_terms": ["running", "sports"],
        "max_price": 1500.0,
    },
    {
        "query_id": "Q16",
        "query": "Black formal shirt dikhao",
        "language": "Hinglish",
        "category_type": "Clothing",
        "must_terms": ["shirt", "black"],
        "boost_terms": ["formal", "men"],
        "max_price": None,
    },
    {
        "query_id": "Q17",
        "query": "Mujhe coding ke liye laptop chahiye",
        "language": "Hinglish",
        "category_type": "Computers",
        "must_terms": ["laptop"],
        "boost_terms": ["intel", "ram", "notebook", "windows"],
        "max_price": None,
    },
    {
        "query_id": "Q18",
        "query": "20000 ke andar best smartphone dikhao",
        "language": "Hinglish",
        "category_type": "Mobiles",
        "must_terms": ["phone"],
        "boost_terms": ["smartphone", "mobile", "android"],
        "max_price": 20000.0,
    },
    {
        "query_id": "Q19",
        "query": "Daily walking ke liye comfortable shoes chahiye",
        "language": "Hinglish",
        "category_type": "Footwear",
        "must_terms": ["shoe"],
        "boost_terms": ["walking", "casual", "comfort"],
        "max_price": None,
    },
    {
        "query_id": "Q20",
        "query": "1000 se kam mein men t-shirt dikhao",
        "language": "Hinglish",
        "category_type": "Clothing",
        "must_terms": ["t-shirt", "men"],
        "boost_terms": ["cotton", "casual"],
        "max_price": 1000.0,
    },
    {
        "query_id": "Q21",
        "query": "Office ke liye leather bag dikhao",
        "language": "Hinglish",
        "category_type": "Bags",
        "must_terms": ["bag", "leather"],
        "boost_terms": ["office", "laptop", "messenger"],
        "max_price": None,
    },
    {
        "query_id": "Q22",
        "query": "Sasta aur accha bluetooth speaker chahiye",
        "language": "Hinglish",
        "category_type": "Audio",
        "must_terms": ["speaker", "bluetooth"],
        "boost_terms": ["wireless", "portable"],
        "max_price": 2500.0,
    },
    {
        "query_id": "Q23",
        "query": "Wedding ke liye women saree dikhao",
        "language": "Hinglish",
        "category_type": "Clothing",
        "must_terms": ["saree"],
        "boost_terms": ["wedding", "silk", "women"],
        "max_price": None,
    },
    {
        "query_id": "Q24",
        "query": "Ghar ke liye sofa bed dikhao",
        "language": "Hinglish",
        "category_type": "Furniture",
        "must_terms": ["sofa", "bed"],
        "boost_terms": ["living", "double"],
        "max_price": None,
    },
    {
        "query_id": "Q25",
        "query": "3000 ke andar analog watch dikhao",
        "language": "Hinglish",
        "category_type": "Watches",
        "must_terms": ["watch", "analog"],
        "boost_terms": ["men", "women", "wrist"],
        "max_price": 3000.0,
    },
    # --- Hindi (11) ---
    {
        "query_id": "Q26",
        "query": "कम कीमत में अच्छे जूते दिखाओ",
        "language": "Hindi",
        "category_type": "Footwear",
        "must_terms": ["shoe"],
        "boost_terms": ["casual", "running", "sports"],
        "max_price": 1500.0,
    },
    {
        "query_id": "Q27",
        "query": "लड़कों के लिए काली फॉर्मल शर्ट",
        "language": "Hindi",
        "category_type": "Clothing",
        "must_terms": ["shirt", "black"],
        "boost_terms": ["formal", "men"],
        "max_price": None,
    },
    {
        "query_id": "Q28",
        "query": "20000 से कम में स्मार्टफोन",
        "language": "Hindi",
        "category_type": "Mobiles",
        "must_terms": ["phone"],
        "boost_terms": ["smartphone", "mobile", "android"],
        "max_price": 20000.0,
    },
    {
        "query_id": "Q29",
        "query": "चलने के लिए आरामदायक जूते",
        "language": "Hindi",
        "category_type": "Footwear",
        "must_terms": ["shoe"],
        "boost_terms": ["walking", "casual", "comfort"],
        "max_price": None,
    },
    {
        "query_id": "Q30",
        "query": "कोडिंग के लिए लैपटॉप",
        "language": "Hindi",
        "category_type": "Computers",
        "must_terms": ["laptop"],
        "boost_terms": ["intel", "ram", "notebook"],
        "max_price": None,
    },
    {
        "query_id": "Q31",
        "query": "महिलाओं के लिए घड़ी दिखाओ",
        "language": "Hindi",
        "category_type": "Watches",
        "must_terms": ["watch", "women"],
        "boost_terms": ["analog", "wrist"],
        "max_price": None,
    },
    {
        "query_id": "Q32",
        "query": "सस्ता कॉटन टी-शर्ट 1000 से कम",
        "language": "Hindi",
        "category_type": "Clothing",
        "must_terms": ["t-shirt", "cotton"],
        "boost_terms": ["men", "casual"],
        "max_price": 1000.0,
    },
    {
        "query_id": "Q33",
        "query": "ब्लूटूथ हेडफोन दिखाओ",
        "language": "Hindi",
        "category_type": "Audio",
        "must_terms": ["headphone"],
        "boost_terms": ["bluetooth", "wireless"],
        "max_price": None,
    },
    {
        "query_id": "Q34",
        "query": "लैपटॉप बैग अच्छा सा",
        "language": "Hindi",
        "category_type": "Bags",
        "must_terms": ["bag", "laptop"],
        "boost_terms": ["backpack", "waterproof"],
        "max_price": None,
    },
    {
        "query_id": "Q35",
        "query": "रसोई के लिए नॉन स्टिक पैन",
        "language": "Hindi",
        "category_type": "Kitchen",
        "must_terms": ["pan"],
        "boost_terms": ["non-stick", "cookware", "kitchen"],
        "max_price": None,
    },
    {
        "query_id": "Q36",
        "query": "घर के लिए सोफा बेड",
        "language": "Hindi",
        "category_type": "Furniture",
        "must_terms": ["sofa", "bed"],
        "boost_terms": ["living", "double"],
        "max_price": None,
    },
]


def _extract_budget_from_query(query: str) -> Optional[float]:
    """Extract numeric budget constraint from English, Hinglish, or Hindi query text."""
    lower = query.lower()
    patterns = [
        r"(?:under|below|less than|upto|up to|max|within)\s*(?:rs\.?|inr|₹)?\s*(\d+(?:,\d+)*)",
        r"(\d+(?:,\d+)*)\s*(?:ke andar|se kam|से कम|के अंदर|tak|rs\.?|inr)",
    ]
    for pat in patterns:
        m = re.search(pat, lower)
        if m:
            return float(m.group(1).replace(",", ""))
    if "कम कीमत" in query or "sasta" in lower:
        # Implicit low-price preference in Hindi/Hinglish budget queries
        return None
    return None


def build_evaluation_benchmark(
    db_path: Path = DB_PATH,
    out_csv: Path = EVAL_QUERIES_PATH,
    max_rel_per_query: int = 25,
) -> pd.DataFrame:
    """
    Build provisional rule-verified relevance labels from `commerce.db`
    and persist to `data/evaluation_queries.csv`.
    """
    with sqlite3.connect(str(db_path)) as conn:
        df_cat = pd.read_sql_query(
            "SELECT product_id, product_name, brand, main_category, category_path, "
            "discounted_price, color, specs_text, description FROM products WHERE is_custom = 0",
            conn,
        )

    df_cat["search_blob"] = (
        df_cat["product_name"].fillna("")
        + " "
        + df_cat["brand"].fillna("")
        + " "
        + df_cat["category_path"].fillna("")
        + " "
        + df_cat["color"].fillna("")
        + " "
        + df_cat["specs_text"].fillna("")
        + " "
        + df_cat["description"].fillna("").str[:400]
    ).str.lower()

    rows: list[dict[str, Any]] = []
    for spec in BENCHMARK_SPECS:
        mask = pd.Series(True, index=df_cat.index)
        for term in spec["must_terms"]:
            mask &= df_cat["search_blob"].str.contains(re.escape(term.lower()), regex=True, na=False)
        if spec["max_price"] is not None:
            mask &= df_cat["discounted_price"] <= float(spec["max_price"])

        matched = df_cat[mask].copy()
        if matched.empty:
            continue

        # Score by how many boost terms appear in name/category/blob
        boost_hits = np.zeros(len(matched), dtype=int)
        for bterm in spec["boost_terms"]:
            boost_hits += (
                matched["search_blob"]
                .str.contains(re.escape(bterm.lower()), regex=True, na=False)
                .astype(int)
                .to_numpy()
            )
        matched["boost_hits"] = boost_hits
        matched = matched.sort_values(
            by=["boost_hits", "discounted_price"], ascending=[False, True]
        ).head(max_rel_per_query)

        rel_ids = matched["product_id"].astype(str).tolist()
        rows.append(
            {
                "query_id": spec["query_id"],
                "query": spec["query"],
                "language": spec["language"],
                "category_type": spec["category_type"],
                "max_price": spec["max_price"] if spec["max_price"] is not None else "",
                "relevant_product_ids": "|".join(rel_ids),
                "num_relevant": len(rel_ids),
                "label_source": "provisional_sqlite_rule_pool",
            }
        )

    eval_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(out_csv, index=False, encoding="utf-8")
    return eval_df


def precision_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for pid in top if pid in relevant) / float(k)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    top = retrieved[:k]
    return sum(1 for pid in top if pid in relevant) / float(len(relevant))


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int = 10) -> float:
    if not relevant or not retrieved:
        return 0.0
    dcg = 0.0
    for idx, pid in enumerate(retrieved[:k], start=1):
        if pid in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_retrieval_methods(
    engine: VyapaarSearchEngine,
    eval_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Run Keyword (BM25), Semantic (FAISS), and Hybrid (RRF) on the exact same
    query benchmark and product corpus.
    """
    methods = ["keyword", "semantic", "hybrid"]
    per_query_records: list[dict[str, Any]] = []

    for row in eval_df.itertuples(index=False):
        q = str(row.query)
        lang = str(row.language)
        rel_set = {pid for pid in str(row.relevant_product_ids).split("|") if pid}
        target_budget = (
            float(row.max_price)
            if row.max_price != "" and pd.notna(row.max_price)
            else None
        )
        extracted_budget = _extract_budget_from_query(q)
        filters = SearchFilters(max_price=extracted_budget)

        for method in methods:
            resp = engine.search(
                query=q,
                mode=method,
                top_k=10,
                filters=filters,
                include_offers=False,
            )
            ret_ids = [str(item["product_id"]) for item in resp.results]
            p5 = precision_at_k(ret_ids, rel_set, k=5)
            r5 = recall_at_k(ret_ids, rel_set, k=5)
            ndcg10 = ndcg_at_k(ret_ids, rel_set, k=10)

            budget_sat = None
            if target_budget is not None:
                top5 = resp.results[:5]
                if top5:
                    within = sum(
                        1
                        for item in top5
                        if float(item.get("discounted_price") or 1e12) <= target_budget
                    )
                    budget_sat = within / float(len(top5))
                else:
                    budget_sat = 0.0

            per_query_records.append(
                {
                    "query_id": row.query_id,
                    "language": lang,
                    "method": method,
                    "precision_at_5": p5,
                    "recall_at_5": r5,
                    "ndcg_at_10": ndcg10,
                    "latency_ms": resp.latency_ms,
                    "budget_satisfaction": budget_sat,
                }
            )

    rec_df = pd.DataFrame(per_query_records)

    method_summaries: list[dict[str, Any]] = []
    for method in methods:
        sub = rec_df[rec_df["method"] == method]
        bud_sub = sub["budget_satisfaction"].dropna()
        method_summaries.append(
            {
                "method": method,
                "precision_at_5": round(float(sub["precision_at_5"].mean()), 4),
                "recall_at_5": round(float(sub["recall_at_5"].mean()), 4),
                "ndcg_at_10": round(float(sub["ndcg_at_10"].mean()), 4),
                "avg_latency_ms": round(float(sub["latency_ms"].mean()), 2),
                "budget_satisfaction_rate": round(float(bud_sub.mean()), 4)
                if len(bud_sub) > 0
                else 1.0,
            }
        )

    by_lang: list[dict[str, Any]] = []
    for lang in ["English", "Hinglish", "Hindi"]:
        for method in methods:
            sub = rec_df[(rec_df["language"] == lang) & (rec_df["method"] == method)]
            if sub.empty:
                continue
            by_lang.append(
                {
                    "language": lang,
                    "method": method,
                    "queries": int(len(sub)),
                    "precision_at_5": round(float(sub["precision_at_5"].mean()), 4),
                    "recall_at_5": round(float(sub["recall_at_5"].mean()), 4),
                    "ndcg_at_10": round(float(sub["ndcg_at_10"].mean()), 4),
                    "avg_latency_ms": round(float(sub["latency_ms"].mean()), 2),
                }
            )

    return {
        "metadata": {
            "num_queries": int(len(eval_df)),
            "corpus_size": int(len(engine.product_ids)),
            "rrf_k": int(engine.rrf_k),
            "embedding_model": engine.model_name,
            "labeling_note": (
                "Provisional SQLite rule-verified pool judgments (not multi-annotator human labels). "
                "Evaluated fairly across identical corpus and raw multilingual queries."
            ),
        },
        "methods": method_summaries,
        "by_language": by_lang,
    }


def main() -> None:
    eval_df = build_evaluation_benchmark(DB_PATH, EVAL_QUERIES_PATH)
    print(f"Built evaluation benchmark ({len(eval_df)} queries) at {EVAL_QUERIES_PATH}")

    engine = VyapaarSearchEngine(load_model=True)
    # Warm up encoder once so cold-start load isn't counted in first query latency
    engine.search("shoes", mode="hybrid", top_k=5, include_offers=False)

    results = evaluate_retrieval_methods(engine, eval_df)
    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved evaluation results to {EVAL_RESULTS_PATH}\n")

    print("=== Retrieval Benchmark Summary ===")
    print(pd.DataFrame(results["methods"]).to_string(index=False))
    print("\n=== Multilingual Breakdown (NDCG@10 & Precision@5) ===")
    print(pd.DataFrame(results["by_language"]).to_string(index=False))


if __name__ == "__main__":
    main()
