"""
CartSense - FastAPI Backend
=============================
Endpoints:
  GET  /                       -> health check
  POST /recommend              -> given a cart (list of product_ids), return top-k recs
  GET  /products/search?q=...  -> search products by name (substring match)
  GET  /products/{product_id}  -> product detail lookup
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional

from recsys.hybrid_recommender import CartSenseRecommender

app = FastAPI(title="CartSense API", version="1.0")

recommender = CartSenseRecommender()


class RecommendRequest(BaseModel):
    cart_product_ids: List[int] = []
    k: int = 10
    aisle_cap: int = 3


class RecommendedProduct(BaseModel):
    product_id: int
    product_name: str
    aisle: Optional[str] = None
    department: Optional[str] = None
    score: float


class RecommendResponse(BaseModel):
    recommendations: List[RecommendedProduct]


@app.get("/")
def health():
    return {"status": "ok", "service": "CartSense API", "n_products": recommender.n_products}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    raw_recs = recommender.recommend(
        req.cart_product_ids, k=req.k, aisle_cap=req.aisle_cap
    )
    out = []
    for r in raw_recs:
        pid = r["product_id"]
        if pid in recommender.products_meta.index:
            row = recommender.products_meta.loc[pid]
            out.append(
                RecommendedProduct(
                    product_id=pid,
                    product_name=row["product_name"],
                    aisle=row.get("aisle"),
                    department=row.get("department"),
                    score=r["score"],
                )
            )
    return RecommendResponse(recommendations=out)


@app.get("/products/search")
def search_products(q: str = Query(..., min_length=1), limit: int = 20):
    meta = recommender.products_meta
    matches = meta[meta["product_name"].str.contains(q, case=False, na=False)]
    matches = matches.head(limit).reset_index()
    return {
        "results": [
            {
                "product_id": int(row["product_id"]),
                "product_name": row["product_name"],
                "aisle": row.get("aisle"),
                "department": row.get("department"),
            }
            for _, row in matches.iterrows()
        ]
    }


@app.get("/products/{product_id}")
def get_product(product_id: int):
    meta = recommender.products_meta
    if product_id not in meta.index:
        raise HTTPException(status_code=404, detail="Product not found")
    row = meta.loc[product_id]
    return {
        "product_id": product_id,
        "product_name": row["product_name"],
        "aisle": row.get("aisle"),
        "department": row.get("department"),
    }
