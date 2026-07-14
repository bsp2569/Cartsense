"""
CartSense - Evaluation Harness
================================
Basket-completion evaluation: for each held-out test case, hide one item
from a real basket, then check whether the model recommends it back given
the rest of the basket as the "cart".

Metrics: Precision@K, Recall@K, NDCG@K
Compares the hybrid model against a popularity-only baseline.
"""

import sys
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recsys.hybrid_recommender import CartSenseRecommender

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

N_TEST_CASES = 2000
K_VALUES = [5, 10, 20]
SEED = 42


def build_test_cases(basket_products: pd.DataFrame, n_cases: int, seed: int):
    """Sample n_cases baskets (with >=2 items), hide one random item each."""
    rng = random.Random(seed)
    baskets = basket_products.groupby("order_id")["product_id"].apply(list)
    baskets = baskets[baskets.apply(len) >= 2]

    sample_order_ids = rng.sample(list(baskets.index), min(n_cases, len(baskets)))

    test_cases = []
    for oid in sample_order_ids:
        items = baskets.loc[oid]
        held_out = rng.choice(items)
        cart = [p for p in items if p != held_out]
        test_cases.append({"order_id": oid, "cart": cart, "held_out": held_out})
    return test_cases


def precision_recall_ndcg_at_k(recommended_ids, held_out_id, k):
    top_k = recommended_ids[:k]
    hit = held_out_id in top_k
    precision = (1 if hit else 0) / k
    recall = 1 if hit else 0  # single relevant item per case
    if hit:
        rank = top_k.index(held_out_id)
        ndcg = 1 / np.log2(rank + 2)
    else:
        ndcg = 0.0
    return precision, recall, ndcg


def evaluate_model(recommender_fn, test_cases, k_values):
    """recommender_fn(cart, k) -> list of product_ids (ranked)"""
    results = {k: {"precision": [], "recall": [], "ndcg": []} for k in k_values}
    max_k = max(k_values)

    for case in test_cases:
        recs = recommender_fn(case["cart"], max_k)
        for k in k_values:
            p, r, n = precision_recall_ndcg_at_k(recs, case["held_out"], k)
            results[k]["precision"].append(p)
            results[k]["recall"].append(r)
            results[k]["ndcg"].append(n)

    summary = {}
    for k in k_values:
        summary[k] = {
            "precision": float(np.mean(results[k]["precision"])),
            "recall": float(np.mean(results[k]["recall"])),
            "ndcg": float(np.mean(results[k]["ndcg"])),
        }
    return summary


def main():
    print("Loading data & building test cases...")
    basket_products = pd.read_parquet(PROCESSED_DIR / "basket_products.parquet")
    test_cases = build_test_cases(basket_products, N_TEST_CASES, SEED)
    print(f"Built {len(test_cases)} leave-one-out test cases")

    rec = CartSenseRecommender()

    # --- Hybrid model ---
    def hybrid_fn(cart, k):
        recs = rec.recommend(cart, k=k, aisle_cap=1000)  # no aisle cap during eval
        return [r["product_id"] for r in recs]

    # --- Popularity-only baseline ---
    pop_order = np.argsort(-rec.popularity)
    pop_ranked_pids = [rec.idx_to_pid[i] for i in pop_order]

    def popularity_fn(cart, k):
        cart_set = set(cart)
        out = []
        for pid in pop_ranked_pids:
            if pid in cart_set:
                continue
            out.append(pid)
            if len(out) >= k:
                break
        return out

    print("\nEvaluating hybrid model...")
    hybrid_results = evaluate_model(hybrid_fn, test_cases, K_VALUES)

    print("Evaluating popularity baseline...")
    baseline_results = evaluate_model(popularity_fn, test_cases, K_VALUES)

    print("\n=== Results ===")
    header = f"{'K':<5}{'Model':<12}{'Precision':<12}{'Recall':<12}{'NDCG':<12}"
    print(header)
    print("-" * len(header))
    for k in K_VALUES:
        h = hybrid_results[k]
        b = baseline_results[k]
        print(f"{k:<5}{'Hybrid':<12}{h['precision']:<12.4f}{h['recall']:<12.4f}{h['ndcg']:<12.4f}")
        print(f"{k:<5}{'Popularity':<12}{b['precision']:<12.4f}{b['recall']:<12.4f}{b['ndcg']:<12.4f}")

    # Lift @10
    lift_recall = hybrid_results[10]["recall"] / baseline_results[10]["recall"] if baseline_results[10]["recall"] > 0 else float("inf")
    lift_ndcg = hybrid_results[10]["ndcg"] / baseline_results[10]["ndcg"] if baseline_results[10]["ndcg"] > 0 else float("inf")
    print(f"\nRecall@10 lift (hybrid vs popularity): {lift_recall:.2f}x")
    print(f"NDCG@10 lift (hybrid vs popularity): {lift_ndcg:.2f}x")

    output = {
        "n_test_cases": len(test_cases),
        "hybrid": hybrid_results,
        "popularity_baseline": baseline_results,
        "recall_at_10_lift": lift_recall,
        "ndcg_at_10_lift": lift_ndcg,
    }
    out_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "evaluation_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
