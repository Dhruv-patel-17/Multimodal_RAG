import streamlit as st
import pandas as pd
import os
import time,random
import ast
from search import search
from retrieval import generate_summary

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Multimodal Product Search",
    page_icon="🛍️",
    layout="wide"
)

# ======================================================
# CSS
# ======================================================
st.markdown("""
<style>
.stApp {
    background-color: #f6f8fb;
}
h1, h2, h3 {
    font-weight: 700;
}
.stButton>button {
    border-radius: 10px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ======================================================
# SESSION STATE
# ======================================================
if "history" not in st.session_state:
    st.session_state.history = []

if "wishlist" not in st.session_state:
    st.session_state.wishlist = []

if "results" not in st.session_state:
    st.session_state.results = None

# ======================================================
# HELPERS
# ======================================================
def get_product_image(asin):
    if not os.path.exists("images"):
        return None

    for file in os.listdir("images"):
        if file.startswith(str(asin)):
            return os.path.join("images", file)
    return None


@st.cache_data
def cached_summary(product_id, reviews):
    return generate_summary(tuple(reviews))

# ======================================================
# PRODUCT CARD
# ======================================================
def render_product_card(res, index):
    asin = res.get("parent_asin") or res.get("asin")
    img = get_product_image(asin)

    review_key = f"{asin}_reviews"
    summary_key = f"{asin}_summary"

    if review_key not in st.session_state:
        st.session_state[review_key] = False

    if summary_key not in st.session_state:
        st.session_state[summary_key] = None

    # ================= UI =================
    st.write(f"**{res.get('brand','Unknown')}**")
    st.write(res.get("title", "No Title")[:80])

    if img:
        st.image(img, use_container_width=True)
    else:
        st.info("No Image")

    st.write(f"⭐ {res.get('average_rating','N/A')}")

    # ================= VIEW REVIEWS BUTTON =================
    if st.button("📖 View Reviews", key=f"view_{asin}_{index}"):
        st.session_state[review_key] = not st.session_state[review_key]

    # ================= REVIEWS PROCESS =================
    raw_reviews = res.get("full_review", [])

    if isinstance(raw_reviews, str):
        try:
            raw_reviews = ast.literal_eval(raw_reviews)
        except:
            raw_reviews = [raw_reviews]

    clean_reviews = []
    for r in raw_reviews:
        r = str(r).strip()
        if len(r) > 20:
            clean_reviews.append(r)

    sampled_reviews = random.sample(clean_reviews, min(30, len(clean_reviews))) 
    sampled_reviews = [r[:300] for r in sampled_reviews]       

    # ================= SHOW REVIEWS =================
    if st.session_state[review_key]:

        st.divider()

        # ===== SUMMARY =====
        st.subheader("🧠 Review Summary")

        if clean_reviews:

            if st.session_state[summary_key] is None:
                with st.spinner("Generating summary..."):
                    st.session_state[summary_key] = cached_summary(
                        asin,
                        sampled_reviews
                    )

            if st.session_state[summary_key]:
                st.success(st.session_state[summary_key])
            else:
                st.error("Summary failed")

        else:
            st.warning("No useful reviews")

        # ===== TOP REVIEWS =====
        st.subheader("⭐ Top 5 Customer Reviews")

        for i, r in enumerate(clean_reviews[:5]):
            st.write(f"**Review {i+1}**")
            st.write(r)
            st.divider()

        # ===== ADD TO CART =====
        if st.button("🛒 Add to Cart", key=f"cart_{asin}_{index}"):
            if res not in st.session_state.wishlist:
                st.session_state.wishlist.append(res)
                st.toast("Added to wishlist")

# ======================================================
# MAIN UI
# ======================================================
st.title("🛍️ Multimodal Product Search")

query = st.text_input("Search products")
uploaded = st.file_uploader("Upload image")

top_k = st.slider("Results", 3, 15, 5)

# ================= SEARCH =================
if st.button("Search", key="search_btn"):
    if not query and not uploaded:
        st.warning("Enter query or image")
    else:
        with st.spinner("Searching..."):
            img = None

            if uploaded:
                img = "temp.jpg"
                with open(img, "wb") as f:
                    f.write(uploaded.read())

            st.session_state.results = search(query, img, top_k)

            # Save history (NO duplicates)
            if query and query not in st.session_state.history:
                st.session_state.history.insert(0, query)

            # Limit history
            st.session_state.history = st.session_state.history[:10]

            if img and os.path.exists(img):
                os.remove(img)

# ================= RESULTS =================
if st.session_state.results:
    cols = st.columns(3)

    for i, r in enumerate(st.session_state.results):
        with cols[i % 3]:
            render_product_card(r, i)

# ======================================================
# SIDEBAR
# ======================================================
with st.sidebar:

    st.subheader("History")

    for i, q in enumerate(st.session_state.history[:5]):
        if st.button(q, key=f"history_{i}"):
            st.session_state.results = search(q, None, 5)
            st.rerun()

    st.subheader("Wishlist")

    for i, w in enumerate(st.session_state.wishlist):
        if st.button(w["title"][:30], key=f"wishlist_{i}"):
            st.write(w["title"])