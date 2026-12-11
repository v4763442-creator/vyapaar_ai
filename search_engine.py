"""
VyapaarAI Core Search Engine (search_engine.py)
----------------------------------------------
Implements BM25 keyword search, FAISS multilingual semantic search,
Reciprocal Rank Fusion (RRF) hybrid search, SQLite structured filtering,
seller offer comparison, similar-product recommendations, and live
catalog index updates. Works completely independently of Gemini.
"""

from __future__ import annotations

import json
import os
import random
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(BASE_DIR / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA_DIR = BASE_DIR / "data"
VECTOR_DIR = BASE_DIR / "vector_store"
DB_PATH = DATA_DIR / "commerce.db"
CLEANED_CSV_PATH = DATA_DIR / "cleaned_products.csv"
FAISS_INDEX_PATH = VECTOR_DIR / "products.index"
PRODUCT_IDS_PATH = VECTOR_DIR / "product_ids.json"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def tokenize_text(text: str) -> list[str]:
    """
    Tokenize text for BM25 while preserving model numbers, alphanumeric
    identifiers (e.g., 8gb, 128gb, i5, usb3.0), and multilingual words.
    """
    if not text:
        return []
    text_lower = text.lower()
    raw_tokens = re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", text_lower)
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(part for part in tok.split("-") if part)
    return tokens


@dataclass
class SearchFilters:
    """Structured filters applied alongside retrieval."""

    min_price: Optional[float] = None
    max_price: Optional[float] = None
    brand: Optional[str] = None
    category: Optional[str] = None
    min_rating: Optional[float] = None
    in_stock_only: bool = False
    spec_query: Optional[str] = None
    color: Optional[str] = None


@dataclass
class SearchResponse:
    """Container for search results and execution metadata."""

    results: list[dict[str, Any]] = field(default_factory=list)
    total_candidates_matched: int = 0
    mode: str = "hybrid"
    latency_ms: float = 0.0
    query: str = ""
    filters_applied: dict[str, Any] = field(default_factory=dict)


class VyapaarSearchEngine:
    """
    Unified hybrid search and seller-comparison engine backed by:
    - SQLite (`commerce.db`) for products, sellers, and simulated offers
    - BM25Okapi for lexical/identifier matching
    - FAISS IndexFlatIP + SentenceTransformer for multilingual cosine search
    - Reciprocal Rank Fusion (RRF) with configurable constant k (default 60)
    """

    def __init__(
        self,
        db_path: Path = DB_PATH,
        faiss_path: Path = FAISS_INDEX_PATH,
        ids_path: Path = PRODUCT_IDS_PATH,
        model_name: str = MODEL_NAME,
        rrf_k: int = 60,
        load_model: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.faiss_path = Path(faiss_path)
        self.ids_path = Path(ids_path)
        self.model_name = model_name
        self.rrf_k = rrf_k

        if not self.db_path.exists():
            raise FileNotFoundError(
                f"SQLite database not found at {self.db_path}. Run `python preprocessing.py` first."
            )
        if not self.faiss_path.exists() or not self.ids_path.exists():
            raise FileNotFoundError(
                f"Vector store missing in {self.faiss_path.parent}. Run `python preprocessing.py` first."
            )

        self.index: faiss.Index = faiss.read_index(str(self.faiss_path))
        with open(self.ids_path, "r", encoding="utf-8") as f:
            self.product_ids: list[str] = json.load(f)
        self.id_to_idx: dict[str, int] = {
            pid: idx for idx, pid in enumerate(self.product_ids)
        }

        self._model: Optional[SentenceTransformer] = None
        if load_model:
            self._ensure_model()

        self.products_df = self._load_products_from_db()
        self.product_map: dict[str, dict[str, Any]] = {}
        self.bm25: Optional[BM25Okapi] = None
        self.bm25_corpus: list[list[str]] = []
        self._rebuild_in_memory_structures()

    def _ensure_model(self) -> SentenceTransformer:
        if self._model is None:
            cache_dir = BASE_DIR / ".hf_cache" / "hub" / f"models--{self.model_name.replace('/', '--')}"
            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                    local_files_only=cache_dir.exists(),
                )
            except Exception:
                self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _load_products_from_db(self) -> pd.DataFrame:
        with self._get_conn() as conn:
            query = """
            SELECT
                p.*,
                COALESCE(MIN(CASE WHEN o.in_stock = 1 THEN o.seller_price END), p.discounted_price) AS best_offer_price,
                COALESCE(MAX(o.stock_qty), 0) AS max_stock_qty,
                COUNT(o.offer_id) AS offer_count,
                SUM(CASE WHEN o.in_stock = 1 THEN 1 ELSE 0 END) AS in_stock_offers
            FROM products p
            LEFT JOIN seller_offers o ON p.product_id = o.product_id
            GROUP BY p.product_id
            """
            df = pd.read_sql_query(query, conn)
        return df

    def _rebuild_in_memory_structures(self) -> None:
        """Align product metadata and BM25 corpus strictly with `self.product_ids`."""
        records = self.products_df.to_dict(orient="records")
        raw_map = {str(r["product_id"]): r for r in records}

        self.product_map = {}
        self.bm25_corpus = []
        for pid in self.product_ids:
            row = raw_map.get(str(pid))
            if row is None:
                self.bm25_corpus.append([])
                continue
            self.product_map[str(pid)] = row
            bm25_text = " ".join(
                str(row.get(col) or "")
                for col in ("product_name", "brand", "category_path", "color", "specs_text", "description")
            )
            self.bm25_corpus.append(tokenize_text(bm25_text))

        self.bm25 = BM25Okapi(self.bm25_corpus)

    # ------------------------------------------------------------------
    # Metadata & SQLite filtering helpers
    # ------------------------------------------------------------------
    def get_filter_options(self) -> dict[str, Any]:
        """Return distinct categories, top brands, and price bounds for UI controls."""
        with self._get_conn() as conn:
            cats = [
                r[0]
                for r in conn.execute(
                    "SELECT main_category, COUNT(*) c FROM products "
                    "WHERE main_category IS NOT NULL AND main_category != '' "
                    "GROUP BY main_category ORDER BY c DESC"
                ).fetchall()
            ]
            brands = [
                r[0]
                for r in conn.execute(
                    "SELECT brand, COUNT(*) c FROM products "
                    "WHERE brand IS NOT NULL AND brand != '' AND brand != 'Unbranded' "
                    "GROUP BY brand ORDER BY c DESC LIMIT 150"
                ).fetchall()
            ]
            bounds = conn.execute(
                "SELECT MIN(discounted_price), MAX(discounted_price) FROM products WHERE discounted_price > 0"
            ).fetchone()
        return {
            "categories": cats,
            "brands": brands,
            "min_price": float(bounds[0] or 0.0),
            "max_price": float(bounds[1] or 100000.0),
        }

    def _query_eligible_ids(self, filters: SearchFilters) -> Optional[set[str]]:
        """
        Return set of `product_id` matching structured SQLite filters, or None if no
        filters are active.
        """
        has_any = any(
            [
                filters.min_price is not None and filters.min_price > 0,
                filters.max_price is not None and filters.max_price > 0,
                bool(filters.brand and filters.brand != "All"),
                bool(filters.category and filters.category != "All"),
                filters.min_rating is not None and filters.min_rating > 0,
                filters.in_stock_only,
                bool(filters.spec_query),
                bool(filters.color),
            ]
        )
        if not has_any:
            return None

        clauses: list[str] = []
        params: list[Any] = []

        if filters.min_price is not None and filters.min_price > 0:
            clauses.append("p.discounted_price >= ?")
            params.append(float(filters.min_price))
        if filters.max_price is not None and filters.max_price > 0:
            clauses.append("p.discounted_price > 0 AND p.discounted_price <= ?")
            params.append(float(filters.max_price))
        if filters.brand and filters.brand != "All":
            clauses.append("LOWER(p.brand) LIKE ?")
            params.append(f"%{filters.brand.strip().lower()}%")
        if filters.category and filters.category != "All":
            cat_term = filters.category.strip().lower()
            clauses.append("(LOWER(p.main_category) LIKE ? OR LOWER(p.category_path) LIKE ?)")
            params.extend([f"%{cat_term}%", f"%{cat_term}%"])
        if filters.min_rating is not None and filters.min_rating > 0:
            clauses.append("p.rating IS NOT NULL AND p.rating >= ?")
            params.append(float(filters.min_rating))
        if filters.color:
            col_term = filters.color.strip().lower()
            clauses.append(
                "(LOWER(p.color) LIKE ? OR LOWER(p.product_name) LIKE ? OR LOWER(p.specs_text) LIKE ?)"
            )
            params.extend([f"%{col_term}%", f"%{col_term}%", f"%{col_term}%"])
        if filters.spec_query:
            for token in tokenize_text(filters.spec_query):
                clauses.append(
                    "(LOWER(p.specs_text) LIKE ? OR LOWER(p.description) LIKE ? OR LOWER(p.product_name) LIKE ?)"
                )
                params.extend([f"%{token}%", f"%{token}%", f"%{token}%"])

        where_sql = " AND ".join(clauses) if clauses else "1=1"
        if filters.in_stock_only:
            sql = f"""
                SELECT DISTINCT p.product_id
                FROM products p
                JOIN seller_offers o ON p.product_id = o.product_id
                WHERE {where_sql} AND o.in_stock = 1
            """
        else:
            sql = f"SELECT p.product_id FROM products p WHERE {where_sql}"

        with self._get_conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return {str(r[0]) for r in rows}

    # ------------------------------------------------------------------
    # Retrieval methods
    # ------------------------------------------------------------------
    def _encode_query(self, query: str) -> np.ndarray:
        model = self._ensure_model()
        vec = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        return vec

    def _bm25_rank(
        self,
        query: str,
        eligible_ids: Optional[set[str]],
        candidate_limit: int = 500,
    ) -> list[tuple[int, float]]:
        """Return [(doc_idx, bm25_score)] sorted descending."""
        if self.bm25 is None:
            return []
        q_tokens = tokenize_text(query)
        if not q_tokens:
            return []

        scores = self.bm25.get_scores(q_tokens)
        if eligible_ids is not None:
            eligible_indices = [
                self.id_to_idx[pid] for pid in eligible_ids if pid in self.id_to_idx
            ]
            if not eligible_indices:
                return []
            sub_scores = scores[eligible_indices]
            order = np.argsort(-sub_scores)[:candidate_limit]
            return [
                (int(eligible_indices[i]), float(sub_scores[i]))
                for i in order
                if sub_scores[i] > 0
            ]

        k = min(candidate_limit, len(scores))
        if k == 0:
            return []
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(int(i), float(scores[i])) for i in top_idx if scores[i] > 0]

    def _semantic_rank(
        self,
        query: str,
        eligible_ids: Optional[set[str]],
        candidate_limit: int = 500,
    ) -> list[tuple[int, float]]:
        """
        Return [(doc_idx, cosine_similarity)] sorted descending.
        Uses FAISS IndexFlatIP on L2-normalized vectors. When filters narrow
        candidates, uses FAISS IDSelectorBatch (or large-pool filtering) so
        eligible products are never excluded.
        """
        if not query.strip():
            return []
        q_vec = self._encode_query(query)

        if eligible_ids is not None:
            eligible_indices = np.array(
                [self.id_to_idx[pid] for pid in eligible_ids if pid in self.id_to_idx],
                dtype=np.int64,
            )
            if len(eligible_indices) == 0:
                return []
            k = min(candidate_limit, len(eligible_indices))
            try:
                sel = faiss.IDSelectorBatch(eligible_indices)
                params = faiss.SearchParameters(sel=sel)
                sims, idxs = self.index.search(q_vec, k, params=params)
                return [
                    (int(i), float(s))
                    for i, s in zip(idxs[0], sims[0])
                    if i >= 0
                ]
            except Exception:
                pool = min(max(candidate_limit * 6, 3000), len(self.product_ids))
                sims, idxs = self.index.search(q_vec, pool)
                out = [
                    (int(i), float(s))
                    for i, s in zip(idxs[0], sims[0])
                    if i >= 0 and self.product_ids[i] in eligible_ids
                ]
                return out[:k]

        k = min(candidate_limit, len(self.product_ids))
        sims, idxs = self.index.search(q_vec, k)
        return [(int(i), float(s)) for i, s in zip(idxs[0], sims[0]) if i >= 0]

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 12,
        filters: Optional[SearchFilters] = None,
        sort_by: str = "relevance",
        rrf_k: Optional[int] = None,
        include_offers: bool = True,
    ) -> SearchResponse:
        """
        Execute keyword (BM25), semantic (FAISS), or hybrid (RRF) search with
        mandatory SQLite filtering and sorting.
        """
        t0 = time.perf_counter()
        filters = filters or SearchFilters()
        mode_norm = mode.lower().strip()
        if mode_norm not in {"keyword", "semantic", "hybrid"}:
            mode_norm = "hybrid"
        k_rrf = rrf_k if rrf_k is not None else self.rrf_k

        eligible_ids = self._query_eligible_ids(filters)
        if eligible_ids is not None and len(eligible_ids) == 0:
            return SearchResponse(
                results=[],
                total_candidates_matched=0,
                mode=mode_norm,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                query=query,
            )

        candidate_limit = max(top_k * 15, 250)

        if not query.strip():
            pool_ids = (
                list(eligible_ids)
                if eligible_ids is not None
                else self.product_ids[:candidate_limit]
            )
            scored_items = [
                (self.id_to_idx[pid], 0.0, 0.0, 0.0)
                for pid in pool_ids
                if pid in self.id_to_idx
            ]
        elif mode_norm == "keyword":
            bm25_hits = self._bm25_rank(query, eligible_ids, candidate_limit)
            scored_items = [(idx, score, score, 0.0) for idx, score in bm25_hits]
        elif mode_norm == "semantic":
            sem_hits = self._semantic_rank(query, eligible_ids, candidate_limit)
            scored_items = [(idx, sim, 0.0, sim) for idx, sim in sem_hits]
        else:
            bm25_hits = self._bm25_rank(query, eligible_ids, candidate_limit)
            sem_hits = self._semantic_rank(query, eligible_ids, candidate_limit)

            bm25_scores = {idx: sc for idx, sc in bm25_hits}
            sem_scores = {idx: sc for idx, sc in sem_hits}
            rrf_scores: dict[int, float] = {}

            for rank, (idx, _) in enumerate(bm25_hits, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
            for rank, (idx, _) in enumerate(sem_hits, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)

            sorted_idxs = sorted(
                rrf_scores.keys(),
                key=lambda idx: (rrf_scores[idx], sem_scores.get(idx, 0.0)),
                reverse=True,
            )
            scored_items = [
                (
                    idx,
                    rrf_scores[idx],
                    bm25_scores.get(idx, 0.0),
                    sem_scores.get(idx, 0.0),
                )
                for idx in sorted_idxs
            ]

        total_matched = len(scored_items)
        results: list[dict[str, Any]] = []
        for idx, primary_score, bm25_sc, sem_sc in scored_items:
            pid = self.product_ids[idx]
            item = dict(self.product_map.get(pid, {}))
            if not item:
                continue
            item["score"] = round(float(primary_score), 6)
            item["bm25_score"] = round(float(bm25_sc), 4)
            item["cosine_similarity"] = round(float(sem_sc), 4)
            results.append(item)

        if sort_by == "price_asc":
            results.sort(
                key=lambda x: (
                    x.get("discounted_price") if x.get("discounted_price", 0) > 0 else 1e12,
                    -x["score"],
                )
            )
        elif sort_by == "price_desc":
            results.sort(key=lambda x: (-(x.get("discounted_price") or 0.0), -x["score"]))
        elif sort_by == "rating_desc":
            results.sort(
                key=lambda x: (
                    -(x.get("rating") if pd.notna(x.get("rating")) else -1.0),
                    -x["score"],
                )
            )

        results = results[:top_k]
        if include_offers:
            for item in results:
                item["offers"] = self.get_seller_offers(item["product_id"])

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return SearchResponse(
            results=results,
            total_candidates_matched=total_matched,
            mode=mode_norm,
            latency_ms=latency_ms,
            query=query,
            filters_applied={
                k: v for k, v in filters.__dict__.items() if v not in (None, False, "", "All")
            },
        )

    # ------------------------------------------------------------------
    # Product detail, seller comparison & recommendations
    # ------------------------------------------------------------------
    def get_product_details(self, product_id: str) -> Optional[dict[str, Any]]:
        """Return full product metadata and all seller offers for a product."""
        item = self.product_map.get(product_id)
        if not item:
            return None
        out = dict(item)
        out["offers"] = self.get_seller_offers(product_id)
        return out

    def get_seller_offers(self, product_id: str) -> list[dict[str, Any]]:
        """Retrieve simulated seller offers sorted by lowest in-stock price."""
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT
                    o.offer_id,
                    o.seller_id,
                    s.seller_name,
                    s.city,
                    s.on_time_rate,
                    o.seller_rating,
                    o.product_id,
                    o.seller_price,
                    o.stock_qty,
                    o.in_stock,
                    o.delivery_days,
                    o.is_simulated
                FROM seller_offers o
                JOIN sellers s ON o.seller_id = s.seller_id
                WHERE o.product_id = ?
                ORDER BY o.in_stock DESC, o.seller_price ASC, o.seller_rating DESC
                """,
                (product_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def find_similar_products(
        self, product_id: str, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Find semantically similar products via FAISS vector similarity."""
        idx = self.id_to_idx.get(product_id)
        if idx is None:
            return []
        vec = self.index.reconstruct(idx).reshape(1, -1).astype("float32")
        sims, idxs = self.index.search(vec, top_k + 1)
        similar: list[dict[str, Any]] = []
        for i, s in zip(idxs[0], sims[0]):
            if i < 0 or i == idx:
                continue
            pid = self.product_ids[i]
            row = dict(self.product_map.get(pid, {}))
            if row:
                row["cosine_similarity"] = round(float(s), 4)
                similar.append(row)
            if len(similar) >= top_k:
                break
        return similar

    # ------------------------------------------------------------------
    # Seller Studio: Live catalog insertion
    # ------------------------------------------------------------------
    def add_product_to_catalog(self, product_data: dict[str, Any]) -> dict[str, Any]:
        """
        Validate and insert a seller-submitted product into SQLite, simulated
        seller offers, FAISS vector store, and the live BM25 index.
        """
        name = str(product_data.get("product_name", "")).strip()
        if not name:
            raise ValueError("product_name is required.")

        price = float(product_data.get("price") or 0.0)
        if price <= 0:
            raise ValueError("price must be greater than 0.")

        brand = str(product_data.get("brand") or "Unbranded").strip() or "Unbranded"
        category = str(product_data.get("category") or "General").strip() or "General"
        color = str(product_data.get("color") or "").strip()
        description = str(product_data.get("description") or "").strip()
        specs_dict = dict(product_data.get("specs") or {})
        for extra_key in ("ram", "storage", "size", "material"):
            val = product_data.get(extra_key)
            if val:
                specs_dict[extra_key.upper()] = str(val)
        specs_text = "; ".join(f"{k}: {v}" for k, v in specs_dict.items() if v)

        product_id = f"ondc_seller_{int(time.time() * 1000)}_{random.randint(100, 999)}"
        category_path = f"{category} >> {name}"
        combined_text = " | ".join(
            p
            for p in [
                f"Product: {name}",
                f"Brand: {brand}" if brand != "Unbranded" else "",
                f"Category: {category_path}",
                f"Color: {color}" if color else "",
                f"Specifications: {specs_text}" if specs_text else "",
                f"Description: {description}" if description else "",
            ]
            if p
        )

        image_url = str(product_data.get("image_url") or "").strip()
        stock_qty = int(product_data.get("stock_qty") or 12)
        retail_price = round(price * 1.1, 2)
        discount_pct = round(((retail_price - price) / retail_price) * 100.0, 1)

        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO products (
                    product_id, pid, product_name, brand, main_category, sub_category,
                    category_path, retail_price, discounted_price, discount_pct,
                    rating, color, specs_text, specs_json, description,
                    image_url, product_url, combined_text, is_custom
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    product_id,
                    product_id.upper(),
                    name,
                    brand,
                    category,
                    category,
                    category_path,
                    retail_price,
                    price,
                    discount_pct,
                    None,
                    color,
                    specs_text,
                    json.dumps(specs_dict, ensure_ascii=False),
                    description or combined_text,
                    image_url,
                    "",
                    combined_text,
                ),
            )

            sellers = conn.execute(
                "SELECT seller_id, base_rating FROM sellers LIMIT 3"
            ).fetchall()
            if not sellers:
                conn.execute(
                    "INSERT OR IGNORE INTO sellers VALUES (?, ?, ?, ?, ?, 1)",
                    ("SLR_STUDIO", "ONDC Seller Studio Partner", "Bengaluru", 4.5, 0.96),
                )
                sellers = [("SLR_STUDIO", 4.5)]

            for idx_s, (sid, base_r) in enumerate(sellers):
                offer_price = round(price * (1.0 + 0.03 * idx_s), 0)
                qty = max(1, stock_qty - idx_s * 2)
                conn.execute(
                    """
                    INSERT INTO seller_offers (
                        product_id, seller_id, seller_price, stock_qty, in_stock,
                        seller_rating, delivery_days, is_simulated
                    ) VALUES (?, ?, ?, ?, 1, ?, ?, 1)
                    """,
                    (product_id, sid, offer_price, qty, float(base_r), 2 + idx_s),
                )
            conn.commit()

        # Encode & append to FAISS + product_ids + BM25
        model = self._ensure_model()
        vec = model.encode(
            [combined_text], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        self.index.add(vec)
        self.product_ids.append(product_id)
        self.id_to_idx[product_id] = len(self.product_ids) - 1

        faiss.write_index(self.index, str(self.faiss_path))
        with open(self.ids_path, "w", encoding="utf-8") as f:
            json.dump(self.product_ids, f)

        self.products_df = self._load_products_from_db()
        self._rebuild_in_memory_structures()
        return self.get_product_details(product_id) or {
            "product_id": product_id,
            "product_name": name,
        }
