"""
VyapaarAI — Multilingual Intelligent Commerce Discovery Engine (app.py)
-----------------------------------------------------------------------
Consolidated Streamlit frontend with three sections:
  1. Discover & Shop (Hybrid/Keyword/Semantic search, filters, seller comparison,
     side-by-side product compare, similar items, and integrated AI assistant)
  2. Seller Studio (Unstructured -> AI-standardized catalog ingestion)
  3. ML Analytics (Real catalog EDA + search evaluation metrics via Plotly)
"""

from __future__ import annotations

import html
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(BASE_DIR / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ai_assistant import VyapaarAIAssistant
from search_engine import SearchFilters, VyapaarSearchEngine

DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "commerce.db"
EDA_PATH = DATA_DIR / "eda_summary.json"
EVAL_RESULTS_PATH = DATA_DIR / "evaluation_results.json"

NAVY = "#0B1F3A"
TEAL = "#0D9488"
TEAL_DARK = "#0F766E"
SLATE_BG = "#F8FAFC"
BORDER = "#E2E8F0"

FALLBACK_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='240' height='240' viewBox='0 0 240 240'>"
    "<rect width='240' height='240' rx='12' fill='%23F1F5F9'/>"
    "<rect x='76' y='64' width='88' height='80' rx='10' fill='%23CBD5E1'/>"
    "<circle cx='104' cy='92' r='10' fill='%2394A3B8'/>"
    "<path d='M84 136 L112 108 L132 126 L146 112 L160 136 Z' fill='%2364748B'/>"
    "<text x='120' y='176' text-anchor='middle' font-family='sans-serif' font-size='13' fill='%23475569'>No Image Available</text>"
    "</svg>"
)


st.set_page_config(
    page_title="VyapaarAI — Discover Smarter. Shop Across Sellers.",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {SLATE_BG};
            color: #0F172A;
        }}
        .vy-hero {{
            background: linear-gradient(120deg, {NAVY} 0%, #13315C 60%, {TEAL_DARK} 100%);
            padding: 1.25rem 1.75rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1rem;
            box-shadow: 0 6px 20px rgba(11, 31, 58, 0.14);
        }}
        .vy-hero-title {{
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }}
        .vy-hero-badge {{
            background: rgba(13, 148, 136, 0.25);
            border: 1px solid rgba(45, 212, 191, 0.5);
            color: #CCFBF1;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .vy-hero-sub {{
            color: #CBD5E1;
            font-size: 0.96rem;
            margin-top: 0.25rem;
            margin-bottom: 0;
        }}
        .vy-disclaimer {{
            background: #EFF6FF;
            border-left: 4px solid {TEAL};
            padding: 0.55rem 0.9rem;
            border-radius: 8px;
            font-size: 0.82rem;
            color: #1E3A5F;
            margin-bottom: 0.9rem;
        }}
        .vy-card {{
            background: #FFFFFF;
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 0.85rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }}
        .vy-img-wrap {{
            width: 100%;
            height: 165px;
            background: #FFFFFF;
            border: 1px solid #F1F5F9;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            margin-bottom: 0.6rem;
        }}
        .vy-img-wrap img {{
            max-width: 100%;
            max-height: 155px;
            object-fit: contain;
        }}
        .vy-title {{
            font-weight: 700;
            font-size: 0.93rem;
            color: {NAVY};
            line-height: 1.3;
            min-height: 2.5rem;
            margin-bottom: 0.25rem;
        }}
        .vy-meta {{
            font-size: 0.78rem;
            color: #475569;
            margin-bottom: 0.4rem;
        }}
        .vy-price-row {{
            display: flex;
            align-items: baseline;
            gap: 0.45rem;
            margin-bottom: 0.35rem;
        }}
        .vy-price {{
            font-size: 1.1rem;
            font-weight: 800;
            color: {NAVY};
        }}
        .vy-mrp {{
            font-size: 0.8rem;
            color: #94A3B8;
            text-decoration: line-through;
        }}
        .vy-disc {{
            font-size: 0.76rem;
            font-weight: 700;
            color: {TEAL_DARK};
            background: #CCFBF1;
            padding: 0.08rem 0.4rem;
            border-radius: 6px;
        }}
        .vy-chip {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.14rem 0.5rem;
            border-radius: 999px;
            background: #F1F5F9;
            color: #334155;
            margin-right: 0.25rem;
            margin-bottom: 0.25rem;
        }}
        .vy-chip-teal {{
            background: #CCFBF1;
            color: #0F766E;
        }}
        .vy-kpi {{
            background: #FFFFFF;
            border: 1px solid {BORDER};
            border-top: 3px solid {TEAL};
            border-radius: 10px;
            padding: 0.8rem 1rem;
        }}
        .vy-kpi-label {{
            font-size: 0.76rem;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            font-weight: 600;
        }}
        .vy-kpi-val {{
            font-size: 1.45rem;
            font-weight: 800;
            color: {NAVY};
            margin-top: 0.15rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading VyapaarAI search index and multilingual embedding model...")
def get_engine() -> VyapaarSearchEngine:
    return VyapaarSearchEngine(load_model=True)


@st.cache_resource
def get_assistant(_engine: VyapaarSearchEngine) -> VyapaarAIAssistant:
    return VyapaarAIAssistant(_engine)


@st.cache_data(ttl=120)
def load_catalog_analytics() -> dict[str, Any]:
    """Load real catalog distributions from SQLite plus EDA & evaluation JSONs."""
    with sqlite3.connect(str(DB_PATH)) as conn:
        df = pd.read_sql_query(
            "SELECT product_id, brand, main_category, discounted_price, rating FROM products",
            conn,
        )
    eda = {}
    if EDA_PATH.exists():
        with open(EDA_PATH, "r", encoding="utf-8") as f:
            eda = json.load(f)
    eval_data = {}
    if EVAL_RESULTS_PATH.exists():
        with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
    return {"df": df, "eda": eda, "eval": eval_data}


def init_session_state() -> None:
    defaults = {
        "search_query": "Running shoes under 1500",
        "search_mode": "hybrid",
        "sort_by": "relevance",
        "last_response": None,
        "selected_product_id": None,
        "compare_ids": [],
        "chat_history": [],
        "assistant_products": [],
        "parsed_preview": None,
        "studio_draft": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_product_card(product: dict[str, Any], mode: str, idx: int) -> None:
    pid = str(product.get("product_id"))
    name = html.escape(str(product.get("product_name", "Unnamed Product")))
    short_name = name if len(name) <= 58 else name[:55] + "..."
    brand = html.escape(str(product.get("brand") or "Unbranded"))
    cat = html.escape(str(product.get("main_category") or "General"))
    img_url = str(product.get("image_url") or "").strip()
    img_src = html.escape(img_url) if img_url.startswith("http") else FALLBACK_SVG

    price = float(product.get("discounted_price") or 0.0)
    mrp = float(product.get("retail_price") or price)
    disc_pct = float(product.get("discount_pct") or 0.0)
    rating = product.get("rating")
    rating_txt = f"★ {float(rating):.1f}" if pd.notna(rating) and rating is not None else "No rating"

    offers = product.get("offers", [])
    in_stock_offers = [o for o in offers if o.get("in_stock")]
    if in_stock_offers:
        best = in_stock_offers[0]
        stock_badge = (
            f"<span class='vy-chip vy-chip-teal'>In Stock · ₹{best['seller_price']:,.0f} "
            f"({best['delivery_days']}d)</span>"
        )
    else:
        stock_badge = "<span class='vy-chip'>Out of Stock (Simulated)</span>"

    if mode == "semantic":
        score_label = f"Cosine Sim: {product.get('cosine_similarity', 0.0):.3f}"
    elif mode == "keyword":
        score_label = f"BM25: {product.get('bm25_score', 0.0):.2f}"
    else:
        score_label = f"RRF: {product.get('score', 0.0):.4f}"

    mrp_html = f"<span class='vy-mrp'>₹{mrp:,.0f}</span>" if mrp > price else ""
    disc_html = f"<span class='vy-disc'>{disc_pct:.0f}% off</span>" if disc_pct >= 1 else ""

    st.markdown(
        f"""
        <div class="vy-card">
            <div class="vy-img-wrap">
                <img src="{img_src}" alt="{name}" onerror="this.onerror=null;this.src='{FALLBACK_SVG}';"/>
            </div>
            <div class="vy-title" title="{name}">{short_name}</div>
            <div class="vy-meta">{brand} · {cat}</div>
            <div class="vy-price-row">
                <span class="vy-price">₹{price:,.0f}</span>
                {mrp_html}
                {disc_html}
            </div>
            <div>
                <span class="vy-chip">{rating_txt}</span>
                <span class="vy-chip">{score_label}</span>
                {stock_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Inspect & Sellers", key=f"inspect_{pid}_{idx}", use_container_width=True):
            st.session_state.selected_product_id = pid
            st.rerun()
    with c2:
        in_compare = pid in st.session_state.compare_ids
        lbl = "✓ Comparing" if in_compare else "+ Compare"
        if st.button(lbl, key=f"cmp_{pid}_{idx}", use_container_width=True):
            if in_compare:
                st.session_state.compare_ids.remove(pid)
            elif len(st.session_state.compare_ids) < 4:
                st.session_state.compare_ids.append(pid)
            else:
                st.toast("You can compare up to 4 products at once.")
            st.rerun()


def render_product_inspector(engine: VyapaarSearchEngine, product_id: str) -> None:
    details = engine.get_product_details(product_id)
    if not details:
        return

    with st.container(border=True):
        top_l, top_r = st.columns([5, 1])
        with top_l:
            st.subheader(details["product_name"])
            st.caption(
                f"Brand: **{details.get('brand') or 'Unbranded'}** · "
                f"Category: `{details.get('category_path')}` · "
                f"ID: `{details.get('product_id')}`"
            )
        with top_r:
            if st.button("Close ✕", key="close_inspector", use_container_width=True):
                st.session_state.selected_product_id = None
                st.rerun()

        col_img, col_info = st.columns([1, 2])
        with col_img:
            img_url = str(details.get("image_url") or "").strip()
            img_src = html.escape(img_url) if img_url.startswith("http") else FALLBACK_SVG
            st.markdown(
                f"<div class='vy-img-wrap' style='height:220px;'>"
                f"<img src='{img_src}' style='max-height:205px;' "
                f"onerror=\"this.onerror=null;this.src='{FALLBACK_SVG}';\"/></div>",
                unsafe_allow_html=True,
            )
            rating = details.get("rating")
            st.metric(
                "Catalog Price",
                f"₹{details.get('discounted_price', 0):,.0f}",
                delta=f"MRP ₹{details.get('retail_price', 0):,.0f}"
                if details.get("retail_price", 0) > details.get("discounted_price", 0)
                else None,
            )
            st.write(
                f"**Rating:** {'★ ' + str(round(float(rating), 1)) + '/5' if pd.notna(rating) and rating is not None else 'No rating available'}"
            )

        with col_info:
            st.markdown("**Description**")
            st.write(details.get("description") or "No description available.")

            specs_raw = details.get("specs_json") or "{}"
            try:
                specs_dict = json.loads(specs_raw)
            except Exception:
                specs_dict = {}
            if specs_dict:
                with st.expander("Product Specifications", expanded=True):
                    spec_df = pd.DataFrame(
                        [{"Attribute": k, "Value": v} for k, v in list(specs_dict.items())[:14]]
                    )
                    st.dataframe(spec_df, hide_index=True, use_container_width=True)

            st.markdown("**Multi-Seller Price & Delivery Comparison** *(Simulated ONDC Offers)*")
            offers = details.get("offers", [])
            if offers:
                offer_df = pd.DataFrame(offers)[
                    [
                        "seller_name",
                        "city",
                        "seller_price",
                        "stock_qty",
                        "seller_rating",
                        "delivery_days",
                    ]
                ].rename(
                    columns={
                        "seller_name": "Seller",
                        "city": "City",
                        "seller_price": "Price (₹)",
                        "stock_qty": "Stock",
                        "seller_rating": "Seller Rating",
                        "delivery_days": "Est. Delivery (Days)",
                    }
                )
                offer_df["Status"] = offer_df["Stock"].apply(
                    lambda q: "In Stock" if q > 0 else "Out of Stock"
                )
                st.dataframe(offer_df, hide_index=True, use_container_width=True)
            else:
                st.info("No simulated seller offers recorded for this item.")

        # Similar product recommendations via FAISS
        similar = engine.find_similar_products(product_id, top_k=4)
        if similar:
            st.markdown("**Similar Products (FAISS Embedding Similarity)**")
            sim_cols = st.columns(len(similar))
            for col, sim_item in zip(sim_cols, similar):
                with col:
                    s_name = str(sim_item.get("product_name", ""))
                    st.markdown(f"**{s_name[:42]}{'...' if len(s_name) > 42 else ''}**")
                    st.caption(
                        f"₹{sim_item.get('discounted_price', 0):,.0f} · "
                        f"Cosine: {sim_item.get('cosine_similarity', 0):.3f}"
                    )
                    if st.button("View", key=f"sim_{sim_item['product_id']}", use_container_width=True):
                        st.session_state.selected_product_id = sim_item["product_id"]
                        st.rerun()


def render_compare_drawer(engine: VyapaarSearchEngine) -> None:
    if not st.session_state.compare_ids:
        return
    with st.expander(
        f"Side-by-Side Product Comparison ({len(st.session_state.compare_ids)} selected)",
        expanded=True,
    ):
        rows = []
        for pid in st.session_state.compare_ids:
            d = engine.get_product_details(pid)
            if not d:
                continue
            offers = [o for o in d.get("offers", []) if o.get("in_stock")]
            best_offer = offers[0] if offers else None
            rows.append(
                {
                    "Product": d.get("product_name"),
                    "Brand": d.get("brand"),
                    "Category": d.get("main_category"),
                    "Price (₹)": d.get("discounted_price"),
                    "Rating": d.get("rating") if pd.notna(d.get("rating")) else "N/A",
                    "Color": d.get("color") or "N/A",
                    "Best Simulated Seller": best_offer["seller_name"] if best_offer else "Out of Stock",
                    "Best Offer (₹)": best_offer["seller_price"] if best_offer else None,
                    "Specs": (d.get("specs_text") or "")[:160],
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if st.button("Clear Comparison", key="clear_cmp"):
            st.session_state.compare_ids = []
            st.rerun()


def render_discover_section(engine: VyapaarSearchEngine, assistant: VyapaarAIAssistant) -> None:
    filter_opts = engine.get_filter_options()

    # Example query pills
    st.caption("Try multilingual & natural language queries:")
    examples = [
        "Running shoes under 1500",
        "Mujhe coding ke liye laptop chahiye",
        "Black formal shirt dikhao",
        "Best smartphone under 20000",
        "Comfortable shoes for daily walking",
        "कम कीमत में अच्छे जूते दिखाओ",
    ]
    ex_cols = st.columns(len(examples))
    for col, ex in zip(ex_cols, examples):
        with col:
            if st.button(ex, key=f"ex_{ex}", use_container_width=True):
                st.session_state.search_query = ex
                st.session_state.trigger_auto_search = True
                st.rerun()

    # Search bar + mode + smart parse controls
    s1, s2, s3, s4 = st.columns([4.2, 1.5, 1.3, 1.2])
    with s1:
        query_input = st.text_input(
            "Search products (English, Hindi, or Hinglish)",
            value=st.session_state.search_query,
            placeholder="e.g., Bhai 1500 ke andar black running shoes dikhao...",
            label_visibility="collapsed",
        )
    with s2:
        mode = st.selectbox(
            "Retrieval Mode",
            options=["hybrid", "semantic", "keyword"],
            format_func=lambda m: {
                "hybrid": "Hybrid (BM25 + FAISS RRF)",
                "semantic": "Semantic (FAISS)",
                "keyword": "Keyword (BM25)",
            }[m],
            index=["hybrid", "semantic", "keyword"].index(st.session_state.search_mode),
            label_visibility="collapsed",
        )
    with s3:
        use_ai_parse = st.checkbox(
            "AI Query Parse",
            value=True,
            help="Extract budget, color, and normalized search terms from Hinglish/Hindi queries.",
        )
    with s4:
        search_clicked = st.button("Search", type="primary", use_container_width=True)

    # Filter Bar
    with st.expander("Filters & Sorting", expanded=False):
        f1, f2, f3, f4, f5, f6 = st.columns([1.3, 1.3, 1.0, 1.0, 1.0, 1.2])
        with f1:
            sel_cat = st.selectbox("Category", ["All"] + filter_opts["categories"])
        with f2:
            sel_brand = st.selectbox("Brand", ["All"] + filter_opts["brands"])
        with f3:
            min_p = st.number_input("Min Price (₹)", min_value=0, value=0, step=100)
        with f4:
            max_p = st.number_input("Max Price (₹)", min_value=0, value=0, step=500)
        with f5:
            min_rating = st.selectbox("Min Rating", [0.0, 3.0, 3.5, 4.0, 4.5], format_func=lambda r: "Any" if r == 0 else f"{r}+ ★")
        with f6:
            sort_by = st.selectbox(
                "Sort By",
                ["relevance", "price_asc", "price_desc", "rating_desc"],
                format_func=lambda s: {
                    "relevance": "Relevance",
                    "price_asc": "Price: Low → High",
                    "price_desc": "Price: High → Low",
                    "rating_desc": "Rating: High → Low",
                }[s],
            )
        in_stock_only = st.checkbox("Show In-Stock Offers Only", value=False)
    # Run search on initial load, button click, or example pill click
    should_run = (
        search_clicked
        or st.session_state.pop("trigger_auto_search", False)
        or st.session_state.last_response is None
    )
    if should_run:
        st.session_state.search_query = query_input
        st.session_state.search_mode = mode
        st.session_state.sort_by = sort_by

        effective_query = query_input
        parsed_info = None
        if use_ai_parse and query_input.strip():
            parsed, used_gemini = assistant.parse_user_query(query_input)
            parsed_info = parsed.model_dump()
            parsed_info["used_gemini"] = used_gemini
            effective_query = parsed.search_query or query_input
            # Apply parsed constraints only if user didn't explicitly set UI overrides
            eff_max_price = float(max_p) if max_p > 0 else parsed.max_price
            eff_min_price = float(min_p) if min_p > 0 else parsed.min_price
            eff_color = parsed.color
            eff_brand = sel_brand if sel_brand != "All" else parsed.brand
            eff_specs = parsed.specs
        else:
            eff_max_price = float(max_p) if max_p > 0 else None
            eff_min_price = float(min_p) if min_p > 0 else None
            eff_color = None
            eff_brand = sel_brand
            eff_specs = None

        filters = SearchFilters(
            min_price=eff_min_price,
            max_price=eff_max_price,
            brand=eff_brand,
            category=sel_cat,
            min_rating=min_rating if min_rating > 0 else None,
            in_stock_only=in_stock_only,
            color=eff_color,
            spec_query=eff_specs,
        )
        with st.spinner("Searching VyapaarAI catalog..."):
            resp = engine.search(
                query=effective_query,
                mode=mode,
                top_k=12,
                filters=filters,
                sort_by=sort_by,
            )
            # If strict parsed brand/spec yielded 0 results, relax brand/spec while preserving mandatory price/in-stock
            if not resp.results and use_ai_parse and (eff_brand or eff_specs):
                relaxed_filters = SearchFilters(
                    min_price=eff_min_price,
                    max_price=eff_max_price,
                    brand=sel_brand if sel_brand != "All" else None,
                    category=sel_cat,
                    min_rating=min_rating if min_rating > 0 else None,
                    in_stock_only=in_stock_only,
                    color=eff_color,
                )
                resp = engine.search(
                    query=effective_query,
                    mode=mode,
                    top_k=12,
                    filters=relaxed_filters,
                    sort_by=sort_by,
                )
        st.session_state.last_response = resp
        st.session_state.parsed_preview = parsed_info

    resp = st.session_state.last_response

    # Split main shopping grid & integrated conversational AI assistant
    left_col, right_col = st.columns([2.2, 1.15], gap="large")

    with left_col:
        if st.session_state.parsed_preview:
            pp = st.session_state.parsed_preview
            chips = [f"Query: `{pp.get('search_query')}`", f"Lang: {pp.get('language')}"]
            if pp.get("max_price"):
                chips.append(f"Budget ≤ ₹{pp['max_price']:,.0f}")
            if pp.get("color"):
                chips.append(f"Color: {pp['color']}")
            if pp.get("brand"):
                chips.append(f"Brand: {pp['brand']}")
            chips.append("Parser: Gemini" if pp.get("used_gemini") else "Parser: Heuristic Fallback")
            st.caption(" · ".join(chips))

        if resp is not None:
            st.markdown(
                f"**{len(resp.results)}** shown of **{resp.total_candidates_matched}** matched candidates · "
                f"Mode: `{resp.mode.upper()}` · Search Latency: **{resp.latency_ms} ms**"
            )

        render_compare_drawer(engine)

        if st.session_state.selected_product_id:
            render_product_inspector(engine, st.session_state.selected_product_id)

        if resp is None or not resp.results:
            st.warning(
                "No products matched your query and filters. Try broadening your keywords or increasing your budget."
            )
        else:
            # 3-column responsive card grid
            results = resp.results
            for row_start in range(0, len(results), 3):
                cols = st.columns(3)
                for j in range(3):
                    idx = row_start + j
                    if idx < len(results):
                        with cols[j]:
                            render_product_card(results[idx], resp.mode, idx)

    with right_col:
        with st.container(border=True):
            st.markdown("### 🤖 VyapaarAI Shopping Assistant")
            status_txt = (
                f"Connected to `{assistant.model_name}`"
                if assistant.is_gemini_configured
                else "Offline Fallback Mode (no GOOGLE_API_KEY)"
            )
            st.caption(f"RAG + Read-Only Tools · {status_txt}")

            chat_box = st.container(height=420)
            with chat_box:
                if not st.session_state.chat_history:
                    st.info(
                        "Ask me anything! Try:\n"
                        "- *Suggest smartphones under 15000*\n"
                        "- *Which one has better storage?*\n"
                        "- *Show me a cheaper alternative*\n"
                        "- *Compare sellers for the top shoe*"
                    )
                for msg in st.session_state.chat_history:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if msg.get("tools"):
                            st.caption(f"Tools used: {', '.join(msg['tools'])}")

            user_chat = st.chat_input("Ask in English, Hindi, or Hinglish...")
            if user_chat:
                st.session_state.chat_history.append({"role": "user", "content": user_chat})
                prev_prods = st.session_state.assistant_products or (
                    resp.results if resp else []
                )
                with st.spinner("Thinking & checking catalog..."):
                    out = assistant.chat_recommend(
                        user_query=user_chat,
                        chat_history=st.session_state.chat_history[:-1],
                        previous_products=prev_prods,
                        search_mode=mode,
                        top_k=6,
                    )
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": out["reply"],
                        "tools": out.get("tools_called", []),
                    }
                )
                if out.get("products"):
                    st.session_state.assistant_products = out["products"]
                st.rerun()

            if st.session_state.chat_history and st.button("Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.assistant_products = []
                st.rerun()


def render_seller_studio(engine: VyapaarSearchEngine, assistant: VyapaarAIAssistant) -> None:
    st.subheader("Seller Studio — AI Catalog Standardization")
    st.caption(
        "Paste an unstructured seller listing below. VyapaarAI extracts standardized attributes "
        "for review before publishing to the live SQLite + FAISS + BM25 catalog."
    )

    col_in, col_form = st.columns([1, 1.3], gap="large")
    with col_in:
        sample_choice = st.selectbox(
            "Load Sample Seller Input",
            [
                "Custom Input",
                "Samsung black phone 8gb ram 128gb storage 15000rs.",
                "Nike Navy Blue Running Shoes size 9 lightweight mesh 1499 rs",
                "HP Pavilion silver laptop 16gb ram 512gb ssd i5 12th gen 52000 inr",
            ],
        )
        default_txt = (
            "Samsung black phone 8gb ram 128gb storage 15000rs."
            if sample_choice == "Custom Input"
            else sample_choice
        )
        raw_desc = st.text_area(
            "Unstructured Product Description",
            value=default_txt,
            height=150,
            placeholder="e.g., Samsung black phone 8gb ram 128gb storage 15000rs.",
        )
        if st.button("Standardize with AI", type="primary", use_container_width=True):
            if not raw_desc.strip():
                st.error("Please enter an unstructured product description.")
            else:
                with st.spinner("Extracting structured catalog attributes..."):
                    std, used_gemini = assistant.standardize_catalog_entry(raw_desc)
                draft = std.model_dump()
                draft["used_gemini"] = used_gemini
                st.session_state.studio_draft = draft

    with col_form:
        draft = st.session_state.studio_draft or {
            "product_name": "",
            "brand": "",
            "category": "General",
            "color": "",
            "ram": "",
            "storage": "",
            "size": "",
            "material": "",
            "price": 999.0,
            "description": "",
            "extra_specs": [],
            "used_gemini": None,
        }
        if draft.get("used_gemini") is True:
            st.success("Structured attributes extracted with Gemini.")
        elif draft.get("used_gemini") is False:
            st.info("Structured attributes extracted with deterministic parser (Gemini fallback).")

        with st.form("seller_publish_form"):
            c1, c2 = st.columns(2)
            with c1:
                p_name = st.text_input("Product Name *", value=draft.get("product_name") or "")
                p_brand = st.text_input("Brand", value=draft.get("brand") or "")
                p_cat = st.text_input("Category *", value=draft.get("category") or "General")
                p_color = st.text_input("Color", value=draft.get("color") or "")
            with c2:
                p_price = st.number_input(
                    "Price (INR) *",
                    min_value=1.0,
                    value=float(draft.get("price") or 999.0),
                    step=50.0,
                )
                p_ram = st.text_input("RAM", value=draft.get("ram") or "")
                p_storage = st.text_input("Storage", value=draft.get("storage") or "")
                p_size = st.text_input("Size / Dimensions", value=draft.get("size") or "")
            p_material = st.text_input("Material", value=draft.get("material") or "")
            p_stock = st.number_input("Initial Simulated Stock", min_value=1, value=15, step=1)
            p_desc = st.text_area("Catalog Description", value=draft.get("description") or "", height=90)
            submitted = st.form_submit_button("Validate & Add to Live Catalog", type="primary", use_container_width=True)

        if submitted:
            if not p_name.strip() or p_price <= 0:
                st.error("Product Name and a positive Price are required.")
            else:
                extra_specs = {
                    item["key"]: item["value"]
                    for item in (draft.get("extra_specs") or [])
                    if isinstance(item, dict) and item.get("key") and item.get("value")
                }
                with st.spinner("Updating SQLite, FAISS vector store, and BM25 index..."):
                    added = engine.add_product_to_catalog(
                        {
                            "product_name": p_name.strip(),
                            "brand": p_brand.strip() or "Unbranded",
                            "category": p_cat.strip() or "General",
                            "color": p_color.strip(),
                            "ram": p_ram.strip(),
                            "storage": p_storage.strip(),
                            "size": p_size.strip(),
                            "material": p_material.strip(),
                            "price": p_price,
                            "stock_qty": int(p_stock),
                            "description": p_desc.strip(),
                            "specs": extra_specs,
                        }
                    )
                st.success(
                    f"Added **{added['product_name']}** (`{added['product_id']}`) — now live and searchable!"
                )
                st.session_state.search_query = p_name.strip()
                st.session_state.last_response = None
                load_catalog_analytics.clear()


def render_analytics_section() -> None:
    st.subheader("Catalog EDA & Search Benchmark Analytics")
    data = load_catalog_analytics()
    df = data["df"]
    eval_res = data["eval"]

    total_products = len(df)
    n_categories = int(df["main_category"].nunique())
    n_brands = int(df[df["brand"] != "Unbranded"]["brand"].nunique())
    median_price = float(df["discounted_price"].median()) if total_products else 0.0

    k1, k2, k3, k4 = st.columns(4)
    for col, label, val in [
        (k1, "Total Indexed Products", f"{total_products:,}"),
        (k2, "Main Categories", f"{n_categories:,}"),
        (k3, "Normalized Brands", f"{n_brands:,}"),
        (k4, "Median Product Price", f"₹{median_price:,.0f}"),
    ]:
        with col:
            st.markdown(
                f"<div class='vy-kpi'><div class='vy-kpi-label'>{label}</div>"
                f"<div class='vy-kpi-val'>{val}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("")
    c1, c2 = st.columns(2)
    with c1:
        # Cap at 99th percentile so extreme outliers don't flatten the histogram
        p99 = float(df["discounted_price"].quantile(0.99)) if total_products else 10000.0
        capped = df[df["discounted_price"] <= p99]
        fig_price = px.histogram(
            capped,
            x="discounted_price",
            nbins=40,
            title=f"Product Price Distribution (≤ 99th percentile: ₹{p99:,.0f})",
            labels={"discounted_price": "Discounted Price (₹)"},
            color_discrete_sequence=[TEAL],
        )
        fig_price.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_price, use_container_width=True)

    with c2:
        top_cats = df["main_category"].value_counts().head(10).reset_index()
        top_cats.columns = ["Category", "Count"]
        fig_cat = px.bar(
            top_cats.sort_values("Count"),
            x="Count",
            y="Category",
            orientation="h",
            title="Top 10 Product Categories",
            color_discrete_sequence=[NAVY],
        )
        fig_cat.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_cat, use_container_width=True)

    st.divider()
    st.markdown("### Retrieval Evaluation Benchmark (Keyword vs Semantic vs Hybrid RRF)")
    if not eval_res or "methods" not in eval_res:
        st.warning(
            "Evaluation results not found yet. Run `python evaluation.py` to generate real benchmark metrics."
        )
        return

    meta = eval_res.get("metadata", {})
    st.caption(
        f"Benchmark Queries: **{meta.get('num_queries', 0)}** "
        f"(English / Hindi / Hinglish) · Corpus Size: **{meta.get('corpus_size', total_products):,}** · "
        f"Labeling Note: {meta.get('labeling_note', '')}"
    )

    methods_df = pd.DataFrame(eval_res["methods"])
    m1, m2, m3, m4 = st.columns(4)
    hybrid_row = methods_df[methods_df["method"] == "hybrid"].iloc[0]
    with m1:
        st.metric("Hybrid Precision@5", f"{hybrid_row['precision_at_5']:.3f}")
    with m2:
        st.metric("Hybrid Recall@5", f"{hybrid_row['recall_at_5']:.3f}")
    with m3:
        st.metric("Hybrid NDCG@10", f"{hybrid_row['ndcg_at_10']:.3f}")
    with m4:
        st.metric("Hybrid Avg Latency", f"{hybrid_row['avg_latency_ms']:.1f} ms")

    g1, g2 = st.columns(2)
    with g1:
        melted = methods_df.melt(
            id_vars=["method"],
            value_vars=["precision_at_5", "recall_at_5", "ndcg_at_10", "budget_satisfaction_rate"],
            var_name="Metric",
            value_name="Score",
        )
        fig_perf = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="method",
            barmode="group",
            title="Retrieval Quality Metrics by Search Method",
            color_discrete_map={"keyword": "#64748B", "semantic": TEAL, "hybrid": NAVY},
        )
        fig_perf.update_layout(height=360, yaxis_range=[0, 1.05])
        st.plotly_chart(fig_perf, use_container_width=True)

    with g2:
        fig_lat = px.bar(
            methods_df,
            x="method",
            y="avg_latency_ms",
            color="method",
            title="Average Retrieval Latency (ms)",
            labels={"avg_latency_ms": "Latency (ms)", "method": "Search Mode"},
            color_discrete_map={"keyword": "#64748B", "semantic": TEAL, "hybrid": NAVY},
        )
        fig_lat.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig_lat, use_container_width=True)

    if eval_res.get("by_language"):
        lang_df = pd.DataFrame(eval_res["by_language"])
        fig_lang = px.bar(
            lang_df,
            x="language",
            y="ndcg_at_10",
            color="method",
            barmode="group",
            title="Multilingual Retrieval Performance (NDCG@10 across English, Hindi & Hinglish)",
            labels={"ndcg_at_10": "NDCG@10", "language": "Query Language"},
            color_discrete_map={"keyword": "#64748B", "semantic": TEAL, "hybrid": NAVY},
        )
        fig_lang.update_layout(height=350, yaxis_range=[0, 1.05])
        st.plotly_chart(fig_lang, use_container_width=True)

    with st.expander("Detailed Benchmark Summary Table"):
        st.dataframe(methods_df, hide_index=True, use_container_width=True)


def main() -> None:
    inject_styles()
    init_session_state()

    st.markdown(
        """
        <div class="vy-hero">
            <div class="vy-hero-title">
                <span>VyapaarAI</span>
                <span class="vy-hero-badge">ONDC-Inspired Discovery Engine</span>
            </div>
            <p class="vy-hero-sub">Discover Smarter. Shop Across Sellers. · Multilingual Hybrid Search (BM25 + FAISS RRF) &amp; Grounded Gemini Assistant</p>
        </div>
        <div class="vy-disclaimer">
            <strong>Prototype Disclaimer:</strong> VyapaarAI is an ONDC-inspired academic/portfolio prototype built on historical public Flipkart product data and deterministically simulated multi-seller offers, inventory, and delivery estimates—not a live ONDC commerce network.
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        engine = get_engine()
        assistant = get_assistant(engine)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.code("python preprocessing.py\npython evaluation.py\nstreamlit run app.py", language="powershell")
        return

    tab_discover, tab_studio, tab_analytics = st.tabs(
        ["🛍️ Discover & Shop", "🏪 Seller Studio", "📊 ML Analytics"]
    )
    with tab_discover:
        render_discover_section(engine, assistant)
    with tab_studio:
        render_seller_studio(engine, assistant)
    with tab_analytics:
        render_analytics_section()


if __name__ == "__main__":
    main()
