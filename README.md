# CartSense — Hybrid Recommendation Engine for Quick-Commerce

A hybrid recommendation engine for grocery/quick-commerce, built on the real
Instacart Market Basket Analysis dataset. Given items currently in a cart
(or an empty cart), it recommends the next items most likely to complete
the basket — the "frequently bought together" problem quick-commerce apps
solve at checkout.

## Data

- Source: Instacart Market Basket Analysis dataset (Kaggle, free, real anonymized data)
- Files used: `orders.csv`, `order_products__train.csv`, `products.csv`, `aisles.csv`, `departments.csv`

**Honesty note on scope:** this project does not use `order_products__prior.csv`
(the 500MB+ per-user purchase history file), so there is no real per-user
purchase history here — only one full "train" basket per user is available.
As a result, CartSense is framed as a **basket-completion** engine (co-purchase
patterns across ~122K real baskets), not a user-personalization engine. This
is a legitimate, standard recsys framing — the same approach behind
"frequently bought together" features — not a workaround for missing data.

After cleaning/filtering (min 20 basket appearances per product, min basket
size 2): **121,856 baskets, 9,096 products** (from a raw 131,209 baskets /
39,123 products).

## Architecture

```
Instacart CSVs
    ↓
Data cleaning & filtering (notebooks/02_data_prep.py)
    ↓
Three signal sources (recsys/build_models.py):
  1. Popularity      — global product frequency (cold-start fallback)
  2. Co-occurrence   — item-item similarity from basket co-purchases
                        (cosine-normalized basket-matrix.T @ basket-matrix, scipy sparse)
  3. Content-based    — aisle/department one-hot cosine similarity
    ↓
Hybrid scorer (recsys/hybrid_recommender.py — CartSenseRecommender class)
  weighted blend (default weights: 0.6 cooc / 0.25 content / 0.15 popularity)
  + business rules: exclude items already in cart, cap recs per aisle (diversity)
    ↓
FastAPI backend (backend/main.py) — /recommend, /products/search, /products/{id}
    ↓
Streamlit frontend (frontend/app.py) — cart builder + live recommendations
```

## Results (real, evaluated — not projected)

**Basket-completion evaluation** (`recsys/evaluate.py`): hide one item from a
real basket, check if the model recommends it back given the rest of the
basket. Evaluated on 2,000 held-out cases (leave-one-out, seed=42).

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| **CartSense (hybrid)** | 0.0179 | **0.1785** | **0.1005** |
| Popularity-only baseline | 0.0073 | 0.0725 | 0.0397 |

**Hybrid model achieves ~2.5x lift in Recall@10 and NDCG@10 over the
popularity-only baseline.** This is an ablation study confirming the
co-occurrence + content signals add real value over a naive popularity
ranker, not just an unverified claim.

Full K sweep (K=5, 10, 20) is written to `data/processed/evaluation_results.json`
after running `recsys/evaluate.py`.

**Sanity-checked example:** Cart = `[Banana]` → top recommendations were
Organic Avocado, Large Lemon, Strawberries, Organic Baby Spinach, Seedless
Red Grapes — all genuinely sensible grocery co-purchase patterns, confirmed
against real product names via the live API.

## Tech stack

Python, pandas, NumPy, SciPy (sparse matrices — this is the actual
similarity engine, no external recsys library needed), scikit-learn,
FastAPI, Streamlit, requests, pydantic.

`implicit` and `lightfm` were considered but not used — scikit-learn +
scipy sparse matrices were sufficient and avoided install/build friction.

## Project structure

```
cartsense/
├── data/
│   ├── raw/            # original Instacart CSVs
│   ├── processed/      # cleaned basket_products, product metadata, eval results
│   └── models/         # persisted similarity matrices, popularity vector, product index
├── notebooks/
│   └── 02_data_prep.py # cleaning/filtering pipeline
├── recsys/
│   ├── build_models.py       # builds the three signal sources
│   ├── hybrid_recommender.py # CartSenseRecommender class
│   └── evaluate.py           # leave-one-out basket-completion evaluation
├── backend/
│   └── main.py          # FastAPI app: /recommend, /products/search, /products/{id}
├── frontend/
│   └── app.py            # Streamlit cart-builder UI
├── requirements.txt
└── README.md
```

## Running it locally

```bash
pip install -r requirements.txt

# 1. Clean and filter the raw data
python notebooks/02_data_prep.py

# 2. Build the recommendation signal sources
python recsys/build_models.py

# 3. (Optional) Run the evaluation harness
python recsys/evaluate.py

# 4. Start the API
uvicorn backend.main:app --reload

# 5. Start the frontend (in a separate terminal)
streamlit run frontend/app.py
```

## Known limitations / honest gaps

- No true per-user personalization — no purchase history data available,
  only one basket per user in the `train` split.
- Precision@10 (0.018) looks low in isolation — this is expected and
  standard for basket-completion tasks with thousands of candidate
  products. The meaningful comparison is the ~2.5x lift over baseline,
  not the absolute number.
- Aisle-diversity cap is a fixed hyperparameter (`aisle_cap=3`), not
  learned or tuned.
- No live A/B testing or online evaluation — standard limitation for
  portfolio-scale work, not unique to CartSense.
