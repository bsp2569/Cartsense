"""
CartSense - Hybrid Recommender
================================
CartSenseRecommender blends three signal sources into a single score per
candidate product, then applies business-rule filtering (exclude items
already in cart, cap recommendations per aisle for diversity).

Default weights: 0.6 co-occurrence / 0.25 content / 0.15 popularity
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import sparse

MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "models"

DEFAULT_WEIGHTS = {
    "cooc": 0.60,
    "content": 0.25,
    "popularity": 0.15,
}


class CartSenseRecommender:
    def __init__(self, models_dir: Path = MODELS_DIR, weights: dict = None):
        self.weights = weights or DEFAULT_WEIGHTS

        with open(models_dir / "product_index.json") as f:
            idx_data = json.load(f)
        self.pid_to_idx = {int(k): v for k, v in idx_data["pid_to_idx"].items()}
        self.idx_to_pid = {int(k): v for k, v in idx_data["idx_to_pid"].items()}

        self.popularity = np.load(models_dir / "popularity.npy")
        self.cooc_sim = sparse.load_npz(models_dir / "cooc_similarity.npz")
        self.content_sim = sparse.load_npz(models_dir / "content_similarity.npz")

        self.products_meta = pd.read_csv(models_dir / "products_meta.csv").set_index(
            "product_id"
        )
        self.n_products = len(self.pid_to_idx)

    def _cart_to_indices(self, cart_product_ids):
        return [self.pid_to_idx[pid] for pid in cart_product_ids if pid in self.pid_to_idx]

    def recommend(
        self,
        cart_product_ids: list,
        k: int = 10,
        aisle_cap: int = 3,
        weights: dict = None,
    ):
        """
        Return top-k recommended product_ids (with scores) given the current cart.
        Empty cart -> pure popularity fallback (cold start).
        """
        w = weights or self.weights
        cart_idx = self._cart_to_indices(cart_product_ids)

        if not cart_idx:
            # Cold start: empty cart or all-unknown items -> popularity only
            scores = self.popularity.copy()
        else:
            cooc_scores = np.asarray(self.cooc_sim[cart_idx].mean(axis=0)).ravel()
            content_scores = np.asarray(self.content_sim[cart_idx].mean(axis=0)).ravel()

            def _safe_norm(arr):
                m = arr.max()
                return arr / m if m > 0 else arr

            cooc_scores = _safe_norm(cooc_scores)
            content_scores = _safe_norm(content_scores)

            scores = (
                w["cooc"] * cooc_scores
                + w["content"] * content_scores
                + w["popularity"] * self.popularity
            )

        # Business rule: exclude items already in cart
        for i in cart_idx:
            scores[i] = -np.inf

        # Rank all candidates, then apply aisle-diversity cap while walking down the list
        ranked_idx = np.argsort(-scores)

        recs = []
        aisle_counts = {}
        for i in ranked_idx:
            if len(recs) >= k:
                break
            score = scores[i]
            if not np.isfinite(score):
                continue
            pid = self.idx_to_pid[i]
            aisle_id = self.products_meta.loc[pid, "aisle_id"] if pid in self.products_meta.index else None
            if aisle_id is not None:
                if aisle_counts.get(aisle_id, 0) >= aisle_cap:
                    continue
                aisle_counts[aisle_id] = aisle_counts.get(aisle_id, 0) + 1
            recs.append({"product_id": int(pid), "score": float(score)})

        return recs
