"""
CartSense - Streamlit Frontend
=================================
A simple cart-builder UI: search for products, add them to a cart, and
see live "frequently bought together" style recommendations update as
the cart changes.

Run with: streamlit run frontend/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from recsys.hybrid_recommender import CartSenseRecommender

st.set_page_config(page_title="CartSense", page_icon="🛒", layout="wide")


@st.cache_resource
def load_recommender():
    return CartSenseRecommender()


recommender = load_recommender()

st.title("🛒 CartSense")
st.caption(
    "A hybrid recommendation engine for grocery/quick-commerce — built on the real "
    "Instacart Market Basket Analysis dataset. Add items to your cart and see the "
    "next items most likely to complete your basket."
)

if "cart" not in st.session_state:
    st.session_state.cart = []  # list of product_id

col_search, col_cart = st.columns([2, 1])

with col_search:
    st.subheader("Find products")
    query = st.text_input("Search products", placeholder="e.g. banana, milk, chips")
    if query:
        meta = recommender.products_meta
        matches = meta[meta["product_name"].str.contains(query, case=False, na=False)]
        matches = matches.head(15)
        for pid, row in matches.iterrows():
            c1, c2 = st.columns([4, 1])
            with c1:
                st.write(f"**{row['product_name']}**  \n_{row['aisle']} · {row['department']}_")
            with c2:
                disabled = pid in st.session_state.cart
                if st.button("Add", key=f"add_{pid}", disabled=disabled):
                    st.session_state.cart.append(int(pid))
                    st.rerun()

with col_cart:
    st.subheader("Your cart")
    if not st.session_state.cart:
        st.info("Cart is empty — search for a product to get started, or see popular items below.")
    else:
        meta = recommender.products_meta
        for pid in list(st.session_state.cart):
            name = meta.loc[pid, "product_name"] if pid in meta.index else f"#{pid}"
            c1, c2 = st.columns([4, 1])
            with c1:
                st.write(name)
            with c2:
                if st.button("Remove", key=f"remove_{pid}"):
                    st.session_state.cart.remove(pid)
                    st.rerun()
        if st.button("Clear cart"):
            st.session_state.cart = []
            st.rerun()

st.divider()

st.subheader("Recommended next" if st.session_state.cart else "Popular items to start your cart")
k = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)
aisle_cap = st.slider("Max items per aisle (diversity cap)", min_value=1, max_value=10, value=3)

recs = recommender.recommend(st.session_state.cart, k=k, aisle_cap=aisle_cap)

if not recs:
    st.write("No recommendations available.")
else:
    meta = recommender.products_meta
    cols = st.columns(5)
    for i, r in enumerate(recs):
        pid = r["product_id"]
        row = meta.loc[pid] if pid in meta.index else None
        with cols[i % 5]:
            with st.container(border=True):
                st.write(f"**{row['product_name'] if row is not None else pid}**")
                if row is not None:
                    st.caption(f"{row['aisle']} · {row['department']}")
                st.caption(f"score: {r['score']:.3f}")
                if st.button("Add to cart", key=f"rec_add_{pid}"):
                    st.session_state.cart.append(int(pid))
                    st.rerun()

st.divider()
with st.expander("About this project"):
    st.markdown(
        """
        **CartSense** is a hybrid recommendation engine combining:
        - **Co-occurrence** signal (item-item similarity from ~122K real basket co-purchases)
        - **Content-based** signal (aisle/department similarity)
        - **Popularity** signal (cold-start fallback)

        Evaluated via leave-one-out basket completion against a popularity-only
        baseline, showing a meaningful lift in Recall@10 and NDCG@10.

        Built on the real, publicly available Instacart Market Basket Analysis dataset.
        """
    )
