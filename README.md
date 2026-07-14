# CartSense

Item-item recommender for grocery baskets, built on Instacart's public order data. Give it a cart (or nothing), it returns items likely to round out the basket, using co-purchase patterns from ~122k real orders.

I built this after noticing most recsys portfolio projects are movie or book recommenders on MovieLens - fine for learning the mechanics, but it doesn't show much about working with messier, more commercial data. Grocery basket data has the same core problems (implicit feedback, cold start, sparsity), but the eval story is more concrete: did we predict the item that was actually in the basket.

## Dataset

[Instacart Market Basket Analysis](https://www.kaggle.com/c/instacart-market-basket-analysis) (Kaggle) — public, anonymized, ~3M grocery orders.

Files used: `order_products__train.csv`, `orders.csv`, `products.csv`, `aisles.csv`, `departments.csv`

**What I didn't use, and why it matters:** the full dataset also ships `order_products__prior.csv` — each user's order history before their most recent order. It's 500MB+ and I didn't pull it in here. Without it there's no real per-user history, just one basket per user. That rules out actual personalization ("recommend based on what you buy"); what's left is basket completion ("given what's in the cart right now, what usually goes with it"). That's a legitimate, common recsys pattern on its own — it's literally how "frequently bought together" widgets work — but it's a narrower problem than the prior file would let you solve, and I don't want to overstate what this is.

### Filtering

Raw train split: 131,209 orders, 39,123 distinct products. The product frequency distribution is heavily skewed — median product appears in only 5 baskets, and 76% appear in fewer than 20. Below that, item-item similarity is mostly two products sharing a basket by coincidence, not a real pattern. So I filtered to products with at least 20 basket appearances, then dropped baskets that fell below 2 items as a result (filtering products can shrink a basket to a single item, which is no longer useful for co-purchase signal).

That filtering has to run to a fixed point — removing sparse products can knock a basket under the size floor, and removing baskets can knock a product back under the frequency floor. It converges in 2-3 passes here.

Result: **121,856 baskets, 9,096 products**.

## Approach

Three signals, blended:

1. **Co-purchase similarity** — item-item cosine similarity from the basket x product incidence matrix. L2-normalizing columns first means `M.T @ M` gives cosine similarity directly, no separate similarity loop needed. This is the main signal.
2. **Aisle/department similarity** — one-hot cosine similarity, used as a fallback for products where co-purchase data is thin even after filtering.
3. **Popularity** — plain frequency, used for cold start (empty cart) and as a small tie-breaker in the blend.

Default blend is 60% co-purchase / 25% content / 15% popularity. I set these by hand after checking recommendations against a handful of common carts (banana, milk + eggs, chips) rather than fitting them — there's no labeled "was this recommendation good" data to fit against. A cleaner version would tune these against the leave-one-out eval below instead of guessing; I didn't get to that here.

One business rule sits on top of the blended score: cap recommendations per aisle (default 3), so a produce-heavy cart doesn't return ten varieties of apple. That's a diversity heuristic, not learned from data.

### What I tried and dropped

- `implicit` / `lightfm` for the collaborative filtering piece — both add install/build complexity (native extensions, sometimes finicky to build) for something a from-scratch sparse cosine similarity already covers at this scale (9k products). Would reach for a real ALS/BPR implementation if this needed to scale past low hundreds of thousands of items.
- Matrix factorization (implicit ALS) — considered, but without `order_products__prior.csv` there's no user-item interaction matrix to factorize, just basket-item. Co-occurrence similarity is the more direct fit for what the data actually supports.

## Evaluation

Leave-one-out: for 2,000 sampled baskets, hide one item, feed the rest of the basket in as the cart, check whether the hidden item comes back in the top-k. Compared against a popularity-only baseline (always recommend whatever's most common, minus what's already in cart) so the numbers have something to be measured against.

| k  | model      | precision | recall | ndcg  |
|----|------------|-----------|--------|-------|
| 5  | hybrid     | 0.025     | 0.127  | 0.084 |
| 5  | popularity | 0.010     | 0.050  | 0.032 |
| 10 | hybrid     | 0.018     | 0.179  | 0.100 |
| 10 | popularity | 0.007     | 0.073  | 0.040 |
| 20 | hybrid     | 0.012     | 0.242  | 0.116 |
| 20 | popularity | 0.005     | 0.100  | 0.047 |

Recall@10 and NDCG@10 are both roughly **2.5x** the popularity baseline. Precision@10 (0.018) looks low read in isolation, but with ~9,000 candidate products and one relevant item per test case, that's the expected range for this kind of task — the informative comparison is against the baseline, not the raw number.

Sanity check (manual, not part of the formal eval): cart = `[Banana]` returns Organic Avocado, Large Lemon, Strawberries, Organic Baby Spinach, Seedless Red Grapes as the top 5. All produce, all plausible in the same basket as a banana. Doesn't prove correctness in any rigorous sense, but it's the kind of check that catches an obviously broken pipeline.

## Architecture

raw CSVs
-> notebooks/02_data_prep.py    (filter sparse products/baskets)
-> recsys/build_models.py       (co-purchase + content similarity matrices)
-> recsys/hybrid_recommender.py (blend + aisle-cap ranking)
-> backend/main.py              (FastAPI: /recommend, /products/search, /products/{id})
-> frontend/app.py              (Streamlit: cart builder + live recs)

`recsys/evaluate.py` runs independently against `data/processed/`, not the API — it's testing the recommender logic directly.

Everything downstream of the similarity matrices is a thin lookup layer; there's no online training or per-request recomputation. The API loads the matrices once at startup and serves off them.

## Running it

```bash
pip install -r requirements.txt

python notebooks/02_data_prep.py   # filter raw data
python recsys/build_models.py      # build similarity matrices
python recsys/evaluate.py          # optional: reproduce the eval table above

uvicorn backend.main:app --reload  # API on :8000
streamlit run frontend/app.py      # demo UI, separate terminal
```

