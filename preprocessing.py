"""
VyapaarAI — Data Preprocessing, Simulated Multi-Seller Ecosystem, SQLite DB, and FAISS Embeddings.

Run once during initial setup or when rebuilding the catalog:
    python preprocessing.py
"""

from __future__ import annotations

import ast
import gc
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Keep Hugging Face model cache inside the project directory on D: (avoids C: disk limits)
BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(BASE_DIR / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

DATA_DIR = BASE_DIR / "data"
VECTOR_DIR = BASE_DIR / "vector_store"
CLEANED_CSV_PATH = DATA_DIR / "cleaned_products.csv"
DB_PATH = DATA_DIR / "commerce.db"
EDA_SUMMARY_PATH = DATA_DIR / "eda_summary.json"
FAISS_INDEX_PATH = VECTOR_DIR / "products.index"
PRODUCT_IDS_PATH = VECTOR_DIR / "product_ids.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384
RANDOM_SEED = 42

ACRONYM_BRANDS = {
    "hp", "lg", "jbl", "mi", "wd", "htc", "bmw", "usb", "led", "tv",
    "asus", "msi", "tcl", "apc", "amd", "ibm", "aoc", "dji", "gopro",
}

SIMULATED_SELLERS = [
    ("SEL_001", "BharatMart Retail", "New Delhi", 4.6, 0.96),
    ("SEL_002", "Dilli Digital Hub", "Delhi NCR", 4.5, 0.94),
    ("SEL_003", "Namma Electronics & More", "Bengaluru", 4.7, 0.97),
    ("SEL_004", "Mumbai Fashion Co.", "Mumbai", 4.4, 0.92),
    ("SEL_005", "Kaveri Footwear & Sports", "Chennai", 4.5, 0.95),
    ("SEL_006", "Jaipur Home Craft", "Jaipur", 4.3, 0.91),
    ("SEL_007", "Deccan Value Store", "Hyderabad", 4.6, 0.95),
    ("SEL_008", "Bengaluru Tech Bazaar", "Bengaluru", 4.8, 0.98),
    ("SEL_009", "Surat Style Point", "Surat", 4.2, 0.90),
    ("SEL_010", "Pune Fitness & Gear", "Pune", 4.5, 0.94),
    ("SEL_011", "Kochi Lifestyle Mart", "Kochi", 4.4, 0.93),
    ("SEL_012", "Ahmedabad Daily Needs", "Ahmedabad", 4.3, 0.91),
    ("SEL_013", "Chandigarh Smart Shop", "Chandigarh", 4.6, 0.95),
    ("SEL_014", "Kolkata Heritage Emporium", "Kolkata", 4.4, 0.92),
    ("SEL_015", "Indore Mega Deals", "Indore", 4.1, 0.89),
]


def locate_raw_dataset() -> Path:
    """Locate the existing Flipkart CSV dataset without re-downloading it."""
    candidates = [
        DATA_DIR / "flipkart_com-ecommerce_sample.csv",
        BASE_DIR / "flipkart_com-ecommerce_sample.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find flipkart_com-ecommerce_sample.csv in data/ or workspace root."
    )


def clean_text(value: Any) -> str:
    """Strip HTML tags, normalize whitespace, and return clean text."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\xa0", " ").replace("•", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_category_tree(raw_tree: Any) -> tuple[str, str, str]:
    """Extract (main_category, sub_category, category_path) from Flipkart category tree."""
    if not raw_tree or (isinstance(raw_tree, float) and np.isnan(raw_tree)):
        return "General", "General", "General"
    raw_str = str(raw_tree).strip()
    try:
        parsed = ast.literal_eval(raw_str)
        if isinstance(parsed, list) and parsed:
            raw_str = str(parsed[0])
    except (ValueError, SyntaxError):
        raw_str = raw_str.strip('[]"')

    parts = [clean_text(p) for p in raw_str.split(">>") if clean_text(p)]
    if not parts:
        return "General", "General", "General"

    main_cat = parts[0]
    sub_cat = parts[1] if len(parts) > 1 else main_cat
    # Keep top 3 meaningful hierarchy levels (last entry often duplicates product_name)
    hierarchy = parts[:3] if len(parts) >= 3 else parts
    category_path = " > ".join(hierarchy)
    return main_cat, sub_cat, category_path


def parse_specifications(raw_specs: Any) -> tuple[str, dict[str, str]]:
    """Safely parse Ruby-hash-style Flipkart product_specifications into readable text and dict."""
    if not raw_specs or (isinstance(raw_specs, float) and np.isnan(raw_specs)):
        return "", {}
    raw_str = str(raw_specs)
    pairs = re.findall(
        r'"key"\s*=>\s*"([^"]*)"\s*,\s*"value"\s*=>\s*"([^"]*)"',
        raw_str,
    )
    if not pairs:
        # Fallback for JSON-formatted specs
        try:
            obj = json.loads(raw_str)
            if isinstance(obj, dict):
                items = obj.get("product_specification", [])
                if isinstance(items, list):
                    pairs = [
                        (str(i.get("key", "")), str(i.get("value", "")))
                        for i in items
                        if isinstance(i, dict)
                    ]
                else:
                    pairs = [(str(k), str(v)) for k, v in obj.items()]
        except (json.JSONDecodeError, TypeError):
            pass

    specs_dict: dict[str, str] = {}
    spec_parts: list[str] = []
    for k, v in pairs:
        k_clean = clean_text(k)
        v_clean = clean_text(v)
        if k_clean and v_clean and k_clean not in specs_dict:
            specs_dict[k_clean] = v_clean
            spec_parts.append(f"{k_clean}: {v_clean}")

    return " | ".join(spec_parts[:18]), specs_dict


def parse_image_url(raw_images: Any) -> str:
    """Extract the first valid HTTP/HTTPS image URL from the Flipkart image list."""
    if not raw_images or (isinstance(raw_images, float) and np.isnan(raw_images)):
        return ""
    raw_str = str(raw_images).strip()
    urls: list[str] = []
    try:
        parsed = ast.literal_eval(raw_str)
        if isinstance(parsed, list):
            urls = [str(u).strip() for u in parsed]
    except (ValueError, SyntaxError):
        urls = re.findall(r'https?://[^\s"\'\],]+', raw_str)

    for url in urls:
        if url.startswith(("http://", "https://")):
            return url
    return ""


def parse_rating(raw_rating: Any) -> float | None:
    """Convert Flipkart rating string to float in [0, 5], or None when unavailable."""
    if raw_rating is None or (isinstance(raw_rating, float) and np.isnan(raw_rating)):
        return None
    s = str(raw_rating).strip()
    if not s or "no rating" in s.lower():
        return None
    try:
        val = float(s)
        if 0.0 <= val <= 5.0:
            return round(val, 2)
    except ValueError:
        pass
    return None


def normalize_brand(raw_brand: Any, specs_dict: dict[str, str]) -> str:
    """Normalize brand casing while preserving acronyms, falling back to specs or Unbranded."""
    candidate = clean_text(raw_brand)
    if not candidate or candidate.lower() in {"nan", "none", "null", "na", "n/a"}:
        candidate = clean_text(specs_dict.get("Brand", ""))
    if not candidate:
        return "Unbranded"

    words = candidate.split()
    normalized = []
    for w in words:
        if w.lower() in ACRONYM_BRANDS or (len(w) <= 3 and w.isupper()):
            normalized.append(w.upper())
        elif w.islower() or w.isupper():
            normalized.append(w.capitalize())
        else:
            normalized.append(w)
    return " ".join(normalized)


def extract_color(product_name: str, specs_dict: dict[str, str], description: str) -> str:
    """Extract product color from specifications or text if available."""
    for key in ("Color", "Colour", "Finish Color", "Dial Color", "Strap Color"):
        if key in specs_dict and specs_dict[key]:
            return specs_dict[key].split(",")[0].strip()[:40]

    known_colors = [
        "Black", "White", "Blue", "Red", "Green", "Yellow", "Pink", "Grey", "Gray",
        "Brown", "Beige", "Navy", "Maroon", "Purple", "Orange", "Silver", "Gold",
    ]
    haystack = f"{product_name} {description[:200]}".lower()
    for color in known_colors:
        if re.search(rf"\b{color.lower()}\b", haystack):
            return "Grey" if color == "Gray" else color
    return ""


def build_combined_text(
    product_name: str,
    brand: str,
    category_path: str,
    color: str,
    specs_text: str,
    description: str,
) -> str:
    """Create rich product representation for multilingual embeddings and BM25 indexing."""
    parts = [
        f"Product: {product_name}",
        f"Brand: {brand}" if brand and brand != "Unbranded" else "",
        f"Category: {category_path}",
        f"Color: {color}" if color else "",
        f"Specifications: {specs_text[:500]}" if specs_text else "",
        f"Description: {description[:550]}" if description else "",
    ]
    return " | ".join(p for p in parts if p)


def preprocess_dataset(raw_csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, clean, deduplicate, enrich, and summarize the Flipkart dataset."""
    chunks = list(pd.read_csv(raw_csv_path, chunksize=2000, low_memory=False))
    df_raw = pd.concat(chunks, ignore_index=True)
    raw_count = len(df_raw)

    # Deduplicate by uniq_id first, then exact product duplicates
    df = df_raw.drop_duplicates(subset=["uniq_id"], keep="first").copy()
    df["product_name"] = df["product_name"].apply(clean_text)
    df["description"] = df["description"].apply(clean_text)
    df = df[df["product_name"].str.len() > 0].copy()

    # Numeric price parsing with fallback extraction from description
    df["retail_price"] = pd.to_numeric(df["retail_price"], errors="coerce")
    df["discounted_price"] = pd.to_numeric(df["discounted_price"], errors="coerce")

    def _fallback_price(row: pd.Series) -> float:
        for col in ("discounted_price", "retail_price"):
            if pd.notna(row[col]) and row[col] > 0:
                return float(row[col])
        m = re.search(r"Rs\.?\s*([\d,]+)", str(row["description"]))
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                pass
        return np.nan

    df["discounted_price"] = df.apply(_fallback_price, axis=1)
    df["retail_price"] = df["retail_price"].fillna(df["discounted_price"])
    df = df.dropna(subset=["discounted_price", "retail_price"]).copy()
    df = df[df["discounted_price"] > 0].copy()

    # Ensure retail_price >= discounted_price
    df["retail_price"] = np.maximum(df["retail_price"], df["discounted_price"])
    df["discount_pct"] = np.round(
        ((df["retail_price"] - df["discounted_price"]) / df["retail_price"]) * 100.0,
        1,
    )

    # Ratings
    df["rating"] = df["product_rating"].apply(parse_rating)
    df["overall_rating_num"] = df["overall_rating"].apply(parse_rating)
    df["rating"] = df["rating"].fillna(df["overall_rating_num"])

    # Category hierarchy
    cat_parsed = df["product_category_tree"].apply(parse_category_tree)
    df["main_category"] = [c[0] for c in cat_parsed]
    df["sub_category"] = [c[1] for c in cat_parsed]
    df["category_path"] = [c[2] for c in cat_parsed]

    # Specifications & attributes
    spec_parsed = df["product_specifications"].apply(parse_specifications)
    df["specs_text"] = [s[0] for s in spec_parsed]
    specs_dicts = [s[1] for s in spec_parsed]
    df["specs_json"] = [json.dumps(d, ensure_ascii=False) for d in specs_dicts]

    # Brand normalization
    df["brand_clean"] = [
        normalize_brand(b, s_dict) for b, s_dict in zip(df["brand"], specs_dicts)
    ]

    # Color extraction
    df["color"] = [
        extract_color(name, s_dict, desc)
        for name, s_dict, desc in zip(df["product_name"], specs_dicts, df["description"])
    ]

    # Image URL & product URL
    df["image_url"] = df["image"].apply(parse_image_url)
    df["product_url"] = df["product_url"].fillna("").astype(str).str.strip()

    # Remove exact duplicate catalog entries after normalization
    df = df.drop_duplicates(
        subset=["product_name", "brand_clean", "discounted_price", "description"],
        keep="first",
    ).reset_index(drop=True)

    # Combined text for embeddings & BM25
    df["combined_text"] = [
        build_combined_text(name, brand, cat_path, color, specs, desc)
        for name, brand, cat_path, color, specs, desc in zip(
            df["product_name"],
            df["brand_clean"],
            df["category_path"],
            df["color"],
            df["specs_text"],
            df["description"],
        )
    ]

    cleaned_df = pd.DataFrame(
        {
            "product_id": df["uniq_id"].astype(str),
            "pid": df["pid"].fillna("").astype(str),
            "product_name": df["product_name"],
            "brand": df["brand_clean"],
            "main_category": df["main_category"],
            "sub_category": df["sub_category"],
            "category_path": df["category_path"],
            "retail_price": df["retail_price"].round(2),
            "discounted_price": df["discounted_price"].round(2),
            "discount_pct": df["discount_pct"],
            "rating": df["rating"],
            "color": df["color"],
            "specs_text": df["specs_text"],
            "specs_json": df["specs_json"],
            "description": df["description"],
            "image_url": df["image_url"],
            "product_url": df["product_url"],
            "combined_text": df["combined_text"],
            "is_custom": 0,
        }
    )

    eda_summary = {
        "raw_row_count": int(raw_count),
        "cleaned_row_count": int(len(cleaned_df)),
        "duplicates_or_invalid_removed": int(raw_count - len(cleaned_df)),
        "unique_brands": int(cleaned_df["brand"].nunique()),
        "unique_main_categories": int(cleaned_df["main_category"].nunique()),
        "rated_products_count": int(cleaned_df["rating"].notna().sum()),
        "valid_image_urls_count": int((cleaned_df["image_url"] != "").sum()),
        "price_min": float(cleaned_df["discounted_price"].min()),
        "price_median": float(cleaned_df["discounted_price"].median()),
        "price_mean": float(round(cleaned_df["discounted_price"].mean(), 2)),
        "price_max": float(cleaned_df["discounted_price"].max()),
        "top_categories": cleaned_df["main_category"].value_counts().head(12).to_dict(),
        "top_brands": (
            cleaned_df[cleaned_df["brand"] != "Unbranded"]["brand"]
            .value_counts()
            .head(12)
            .to_dict()
        ),
    }
    return cleaned_df, eda_summary


def initialize_sqlite_db(cleaned_df: pd.DataFrame, db_path: Path = DB_PATH) -> dict[str, int]:
    """Create SQLite schema (products, sellers, seller_offers) and populate simulated ONDC-style offers."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = ON;")

    cur.executescript(
        """
        CREATE TABLE products (
            product_id TEXT PRIMARY KEY,
            pid TEXT,
            product_name TEXT NOT NULL,
            brand TEXT NOT NULL,
            main_category TEXT NOT NULL,
            sub_category TEXT,
            category_path TEXT,
            retail_price REAL NOT NULL,
            discounted_price REAL NOT NULL,
            discount_pct REAL DEFAULT 0.0,
            rating REAL,
            color TEXT,
            specs_text TEXT,
            specs_json TEXT,
            description TEXT,
            image_url TEXT,
            product_url TEXT,
            combined_text TEXT NOT NULL,
            is_custom INTEGER DEFAULT 0
        );

        CREATE TABLE sellers (
            seller_id TEXT PRIMARY KEY,
            seller_name TEXT NOT NULL,
            city TEXT NOT NULL,
            base_rating REAL NOT NULL,
            on_time_rate REAL NOT NULL,
            is_simulated INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE seller_offers (
            offer_id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id TEXT NOT NULL,
            seller_id TEXT NOT NULL,
            seller_price REAL NOT NULL,
            stock_qty INTEGER NOT NULL,
            in_stock INTEGER NOT NULL,
            seller_rating REAL NOT NULL,
            delivery_days INTEGER NOT NULL,
            is_simulated INTEGER NOT NULL DEFAULT 1,
            FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE,
            FOREIGN KEY (seller_id) REFERENCES sellers(seller_id) ON DELETE CASCADE
        );

        CREATE INDEX idx_products_category ON products(main_category);
        CREATE INDEX idx_products_brand ON products(brand);
        CREATE INDEX idx_products_price ON products(discounted_price);
        CREATE INDEX idx_offers_product ON seller_offers(product_id);
        CREATE INDEX idx_offers_price ON seller_offers(seller_price);
        CREATE INDEX idx_offers_stock ON seller_offers(in_stock);
        """
    )

    # Insert products
    product_rows = [
        (
            r.product_id,
            r.pid,
            r.product_name,
            r.brand,
            r.main_category,
            r.sub_category,
            r.category_path,
            float(r.retail_price),
            float(r.discounted_price),
            float(r.discount_pct),
            None if pd.isna(r.rating) else float(r.rating),
            r.color,
            r.specs_text,
            r.specs_json,
            r.description,
            r.image_url,
            r.product_url,
            r.combined_text,
            int(r.is_custom),
        )
        for r in cleaned_df.itertuples(index=False)
    ]
    cur.executemany(
        """
        INSERT INTO products (
            product_id, pid, product_name, brand, main_category, sub_category,
            category_path, retail_price, discounted_price, discount_pct, rating,
            color, specs_text, specs_json, description, image_url, product_url,
            combined_text, is_custom
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        product_rows,
    )

    # Insert simulated sellers
    cur.executemany(
        """
        INSERT INTO sellers (seller_id, seller_name, city, base_rating, on_time_rate, is_simulated)
        VALUES (?, ?, ?, ?, ?, 1)
        """,
        SIMULATED_SELLERS,
    )

    # Reproducible simulated multi-seller offers (2-4 sellers per product)
    rng = np.random.default_rng(RANDOM_SEED)
    n_sellers = len(SIMULATED_SELLERS)
    offer_rows: list[tuple[Any, ...]] = []

    for r in cleaned_df.itertuples(index=False):
        base_price = float(r.discounted_price)
        num_offers = int(rng.integers(2, 5))
        seller_indices = rng.choice(n_sellers, size=num_offers, replace=False)

        for idx in seller_indices:
            seller_id, _, _, base_rating, _ = SIMULATED_SELLERS[int(idx)]
            # Realistic price variation: -8% to +12% around historical discounted_price
            multiplier = float(rng.uniform(0.92, 1.12))
            seller_price = max(10.0, round(base_price * multiplier, 0))
            # ~88% probability of being in stock
            in_stock = 1 if rng.random() < 0.88 else 0
            stock_qty = int(rng.integers(2, 45)) if in_stock else 0
            rating_jitter = float(rng.uniform(-0.15, 0.15))
            offer_rating = round(float(np.clip(base_rating + rating_jitter, 3.5, 5.0)), 1)
            delivery_days = int(rng.integers(1, 8))

            offer_rows.append(
                (
                    r.product_id,
                    seller_id,
                    seller_price,
                    stock_qty,
                    in_stock,
                    offer_rating,
                    delivery_days,
                    1,
                )
            )

    cur.executemany(
        """
        INSERT INTO seller_offers (
            product_id, seller_id, seller_price, stock_qty, in_stock,
            seller_rating, delivery_days, is_simulated
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        offer_rows,
    )

    conn.commit()
    conn.close()
    return {
        "products_inserted": len(product_rows),
        "sellers_inserted": len(SIMULATED_SELLERS),
        "offers_inserted": len(offer_rows),
    }


def _encode_chunk_worker(
    texts_file: Path,
    chunks_dir: Path,
    start_chunk: int,
    end_chunk: int,
    chunk_sz: int = 1000,
    batch_size: int = 16,
) -> None:
    """Encode a slice of 1,000-item chunks in an isolated process so C++/MKL pools are freed cleanly."""
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False

    with open(texts_file, "r", encoding="utf-8") as f:
        texts = json.load(f)

    model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    model.max_seq_length = 128

    for chunk_idx in range(start_chunk, end_chunk):
        chunk_path = chunks_dir / f"emb_{chunk_idx:03d}.npy"
        if chunk_path.exists():
            continue
        start = chunk_idx * chunk_sz
        chunk_texts = texts[start : start + chunk_sz]
        if not chunk_texts:
            continue
        emb = model.encode(
            chunk_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        np.save(chunk_path, emb)
        del emb
        gc.collect()
        print(f"  Encoded {min(start + chunk_sz, len(texts))}/{len(texts)} vectors")


def generate_and_persist_embeddings(
    product_ids: list[str],
    texts: list[str],
    index_path: Path = FAISS_INDEX_PATH,
    ids_path: Path = PRODUCT_IDS_PATH,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Generate 384-d normalized multilingual embeddings and persist FAISS IndexFlatIP."""
    import subprocess
    import sys
    import faiss

    index_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_dir = index_path.parent / "_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    chunk_sz = 1000
    num_chunks = (len(texts) + chunk_sz - 1) // chunk_sz
    chunk_files = [chunks_dir / f"emb_{i:03d}.npy" for i in range(num_chunks)]

    missing_chunks = [i for i, p in enumerate(chunk_files) if not p.exists()]
    if missing_chunks:
        texts_file = chunks_dir / "_texts.json"
        with open(texts_file, "w", encoding="utf-8") as f:
            json.dump(texts, f, ensure_ascii=False)

        print(
            f"Encoding {len(texts)} products with {EMBEDDING_MODEL_NAME} "
            f"({len(missing_chunks)}/{num_chunks} chunks remaining)..."
        )
        # Process 3 chunks (3,000 products) per clean worker process to prevent Windows commit exhaustion
        group_size = 3
        for idx in range(0, len(missing_chunks), group_size):
            batch_indices = missing_chunks[idx : idx + group_size]
            c_start = batch_indices[0]
            c_end = batch_indices[-1] + 1
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--encode-worker",
                str(texts_file),
                str(chunks_dir),
                str(c_start),
                str(c_end),
                str(chunk_sz),
                str(batch_size),
            ]
            subprocess.run(cmd, check=True)

        texts_file.unlink(missing_ok=True)

    # Inner product on L2-normalized vectors equals exact cosine similarity
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    for chunk_path in chunk_files:
        emb = np.load(chunk_path)
        index.add(emb)
        del emb

    faiss.write_index(index, str(index_path))
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(product_ids, f)

    # Clean up temporary chunk files
    for chunk_path in chunk_files:
        chunk_path.unlink(missing_ok=True)
    try:
        chunks_dir.rmdir()
    except OSError:
        pass

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "num_vectors": int(index.ntotal),
        "embedding_dim": EMBEDDING_DIM,
        "elapsed_seconds": elapsed,
        "index_path": str(index_path),
    }


def main() -> None:
    """Run full preprocessing, SQLite initialization, and embedding generation pipeline."""
    import sys

    if len(sys.argv) >= 8 and sys.argv[1] == "--encode-worker":
        _encode_chunk_worker(
            texts_file=Path(sys.argv[2]),
            chunks_dir=Path(sys.argv[3]),
            start_chunk=int(sys.argv[4]),
            end_chunk=int(sys.argv[5]),
            chunk_sz=int(sys.argv[6]),
            batch_size=int(sys.argv[7]),
        )
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = locate_raw_dataset()
    print(f"Using dataset: {raw_path}")

    cleaned_df, eda_summary = preprocess_dataset(raw_path)
    cleaned_df.to_csv(CLEANED_CSV_PATH, index=False, encoding="utf-8")
    print(f"Saved cleaned catalog ({len(cleaned_df)} products) to {CLEANED_CSV_PATH}")

    db_stats = initialize_sqlite_db(cleaned_df, DB_PATH)
    print(f"Initialized SQLite DB at {DB_PATH}: {db_stats}")

    texts = cleaned_df["combined_text"].tolist()
    product_ids = cleaned_df["product_id"].astype(str).tolist()
    del cleaned_df
    gc.collect()

    embed_stats = generate_and_persist_embeddings(product_ids, texts)
    print(f"Saved FAISS index: {embed_stats}")

    eda_summary["db_stats"] = db_stats
    eda_summary["embedding_stats"] = embed_stats
    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)
    print(f"Saved EDA summary to {EDA_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
