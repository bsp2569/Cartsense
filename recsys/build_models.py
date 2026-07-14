"""
CartSense - Model Building
===========================
Builds three signal sources from the cleaned basket data and persists them
to disk for use by the hybrid recommender:

  1. Popularity      - global product frequency (cold-start fallback)
  2. Co-occurrence   - item-item similarity from basket co-purchases
                        (cosine-normalized basket-matrix.T @ basket-matrix)
  3. Content-based    - aisle/department one-hot cosine similarity

All matrices are built and stored as scipy sparse matrices (npz) plus a
shared product-id <-> matrix-index mapping (json), so the hybrid scorer
can load them cheaply at API startup.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import sparse
from scipy.sparse import save_npz
from sklearn.preprocessing import normalize

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading processed data...")
    basket_products = pd.read_parquet(PROCESSED_DIR / "basket_products.parquet")
    products = pd.read_csv(PROCESSED_DIR / "products_clean.csv")

    product_ids = sorted(products["product_id"].unique())
    n_products = len(product_ids)
    pid_to_idx = {pid: i for i, pid in enumerate(product_ids)}
    idx_to_pid = {i: pid for pid, i in pid_to_idx.items()}

    order_ids = sorted(basket_products["order_id"].unique())
    n_orders = len(order_ids)
    oid_to_idx = {oid: i for i, oid in enumerate(order_ids)}

    print(f"n_products = {n_products:,}, n_baskets = {n_orders:,}")

    # ------------------------------------------------------------------
    # 1) Popularity signal: simple frequency count per product
    # ------------------------------------------------------------------
    print("Building popularity signal...")
    pop_counts = basket_products["product_id"].value_counts()
    popularity = np.zeros(n_products, dtype=np.float64)
    for pid, cnt in pop_counts.items():
        popularity[pid_to_idx[pid]] = cnt
    # normalize to [0, 1]
    popularity = popularity / popularity.max()
    np.save(MODELS_DIR / "popularity.npy", popularity)

    # ------------------------------------------------------------------
    # 2) Co-occurrence signal: basket-product sparse matrix -> item-item cosine sim
    # ------------------------------------------------------------------
    print("Building basket-product sparse matrix...")
    row = basket_products["order_id"].map(oid_to_idx).values
    col = basket_products["product_id"].map(pid_to_idx).values
    data = np.ones(len(basket_products), dtype=np.float64)
    basket_matrix = sparse.csr_matrix(
        (data, (row, col)), shape=(n_orders, n_products)
    )

    print("Computing item-item co-occurrence (cosine-normalized)...")
    # L2-normalize each product's basket-vector (column), then dot product
    # is equivalent to cosine similarity between products' co-purchase patterns.
    norm_matrix = normalize(basket_matrix, norm="l2", axis=0)  # normalize columns
    cooc_sim = (norm_matrix.T @ norm_matrix).tocsr()
    cooc_sim.setdiag(0)  # zero out self-similarity
    cooc_sim.eliminate_zeros()
    save_npz(MODELS_DIR / "cooc_similarity.npz", cooc_sim)

    # ------------------------------------------------------------------
    # 3) Content-based signal: aisle/department one-hot cosine similarity
    # ------------------------------------------------------------------
    print("Building content-based (aisle/department) similarity...")
    products_indexed = products.set_index("product_id").loc[product_ids]
    aisle_dummies = pd.get_dummies(products_indexed["aisle_id"], prefix="aisle")
    dept_dummies = pd.get_dummies(products_indexed["department_id"], prefix="dept")
    content_features = sparse.csr_matrix(
        pd.concat([aisle_dummies, dept_dummies], axis=1).values.astype(np.float64)
    )
    content_norm = normalize(content_features, norm="l2", axis=1)
    content_sim = (content_norm @ content_norm.T).tocsr()
    content_sim.setdiag(0)
    content_sim.eliminate_zeros()
    save_npz(MODELS_DIR / "content_similarity.npz", content_sim)

    # ------------------------------------------------------------------
    # Save shared mappings + product metadata for lookups
    # ------------------------------------------------------------------
    with open(MODELS_DIR / "product_index.json", "w") as f:
        json.dump({"pid_to_idx": {str(k): int(v) for k, v in pid_to_idx.items()},
                   "idx_to_pid": {str(k): int(v) for k, v in idx_to_pid.items()}}, f)

    products_indexed.reset_index().to_csv(MODELS_DIR / "products_meta.csv", index=False)

    print("\nSaved model artifacts to:", MODELS_DIR)
    for f in sorted(MODELS_DIR.iterdir()):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
