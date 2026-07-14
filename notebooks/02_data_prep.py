"""
CartSense - Data Preparation
=============================
Loads the Instacart order_products__train.csv + products/aisles/departments
metadata, filters to a clean, dense subset of baskets and products, and
writes processed artifacts used by the model-building step.

Filtering rules (matches project spec):
  - Keep only products that appear in at least MIN_PRODUCT_COUNT baskets
  - Keep only baskets (orders) with at least MIN_BASKET_SIZE items
    (after product filtering)

Outputs (data/processed/):
  - basket_products.parquet   -> (order_id, product_id) pairs, filtered
  - products_clean.csv        -> product metadata for kept products only
  - basket_stats.json         -> summary stats about the cleaned dataset
"""

import json
import pandas as pd
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MIN_PRODUCT_COUNT = 20   # a product must appear in at least this many baskets
MIN_BASKET_SIZE = 2      # a basket must have at least this many (kept) items


def main():
    print("Loading raw data...")
    order_products = pd.read_csv(RAW_DIR / "order_products__train.csv")
    products = pd.read_csv(RAW_DIR / "products.csv")
    aisles = pd.read_csv(RAW_DIR / "aisles.csv")
    departments = pd.read_csv(RAW_DIR / "departments.csv")

    print(f"Raw order_products__train: {len(order_products):,} rows, "
          f"{order_products['order_id'].nunique():,} baskets, "
          f"{order_products['product_id'].nunique():,} products")

    # --- Step 1: filter products by minimum popularity ---
    product_counts = order_products["product_id"].value_counts()
    keep_products = product_counts[product_counts >= MIN_PRODUCT_COUNT].index
    df = order_products[order_products["product_id"].isin(keep_products)].copy()
    print(f"After product-frequency filter (>= {MIN_PRODUCT_COUNT}): "
          f"{df['product_id'].nunique():,} products, {df['order_id'].nunique():,} baskets")

    # --- Step 2: filter baskets by minimum size (after product filtering) ---
    basket_sizes = df.groupby("order_id").size()
    keep_baskets = basket_sizes[basket_sizes >= MIN_BASKET_SIZE].index
    df = df[df["order_id"].isin(keep_baskets)].copy()
    print(f"After basket-size filter (>= {MIN_BASKET_SIZE}): "
          f"{df['order_id'].nunique():,} baskets, {df['product_id'].nunique():,} products")

    # --- Step 3: re-check products still meet the count threshold post basket-filter ---
    # (basket filtering can drop a product's last few occurrences below threshold;
    #  in practice this loop converges in 1-2 passes on this dataset)
    for _ in range(3):
        pc = df["product_id"].value_counts()
        keep = pc[pc >= MIN_PRODUCT_COUNT].index
        before = len(df)
        df = df[df["product_id"].isin(keep)]
        bs = df.groupby("order_id").size()
        keep_b = bs[bs >= MIN_BASKET_SIZE].index
        df = df[df["order_id"].isin(keep_b)]
        if len(df) == before:
            break

    n_baskets = df["order_id"].nunique()
    n_products = df["product_id"].nunique()
    print(f"Final cleaned dataset: {n_baskets:,} baskets, {n_products:,} products, "
          f"{len(df):,} basket-product pairs")

    # --- Build clean product metadata for kept products ---
    products_clean = products[products["product_id"].isin(df["product_id"].unique())].copy()
    products_clean = products_clean.merge(aisles, on="aisle_id", how="left")
    products_clean = products_clean.merge(departments, on="department_id", how="left")

    # --- Save outputs ---
    df[["order_id", "product_id", "add_to_cart_order", "reordered"]].to_parquet(
        PROCESSED_DIR / "basket_products.parquet", index=False
    )
    products_clean.to_csv(PROCESSED_DIR / "products_clean.csv", index=False)

    stats = {
        "min_product_count": MIN_PRODUCT_COUNT,
        "min_basket_size": MIN_BASKET_SIZE,
        "n_baskets": int(n_baskets),
        "n_products": int(n_products),
        "n_basket_product_pairs": int(len(df)),
        "raw_baskets": int(order_products["order_id"].nunique()),
        "raw_products": int(order_products["product_id"].nunique()),
    }
    with open(PROCESSED_DIR / "basket_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("\nSaved:")
    print(f"  - {PROCESSED_DIR / 'basket_products.parquet'}")
    print(f"  - {PROCESSED_DIR / 'products_clean.csv'}")
    print(f"  - {PROCESSED_DIR / 'basket_stats.json'}")


if __name__ == "__main__":
    main()
