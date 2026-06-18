import streamlit as st
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Incident Search",
    page_icon=None,
    layout="centered"
)

# ── Styling ────────────────────────────────────────────────────────
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #f7f7f5;
        color: #1a1a1a;
    }

    .main {
        background-color: #f7f7f5;
    }

    h1 {
        font-size: 1.4rem;
        font-weight: 600;
        color: #1a1a1a;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 0.85rem;
        color: #666;
        margin-bottom: 1.5rem;
    }

    .result-card {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }

    .result-rank {
        font-size: 0.72rem;
        font-weight: 600;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }

    .result-description {
        font-size: 0.95rem;
        color: #1a1a1a;
        margin-bottom: 6px;
        line-height: 1.5;
    }

    .result-meta {
        font-size: 0.78rem;
        color: #888;
    }

    .stTextInput > div > div > input {
        background-color: #ffffff;
        border: 1px solid #d0d0d0;
        border-radius: 5px;
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        color: #1a1a1a;
    }

    .stButton > button {
        background-color: #1a1a1a;
        color: #ffffff;
        border: none;
        border-radius: 5px;
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        font-weight: 500;
        padding: 0.4rem 1.2rem;
    }

    .stButton > button:hover {
        background-color: #333;
    }

    .divider {
        border: none;
        border-top: 1px solid #e0e0e0;
        margin: 1.2rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# ── Load resources ─────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_data():
    df = pd.read_csv("supply_chain_incidents_v3_50000.csv")
    df_unique = df.drop_duplicates(subset=['incident_description']).reset_index(drop=True)
    return df_unique

@st.cache_resource
def load_index():
    return faiss.read_index("faiss_index_unique.index")

model = load_model()
df_unique = load_data()
index = load_index()

# ── Search function ────────────────────────────────────────────────
def search(query, top_k=5):
    query_embedding = model.encode([query]).astype('float32')
    distances, indices = index.search(query_embedding, k=top_k)
    results = []
    for i in range(top_k):
        idx = indices[0][i]
        results.append({
            "rank": i + 1,
            "description": df_unique['incident_description'].iloc[idx],
            "category": df_unique['incident_category'].iloc[idx],
            "distance": round(float(distances[0][i]), 4)
        })
    return results

# ── UI ─────────────────────────────────────────────────────────────
st.markdown("<h1>Incident Search</h1>", unsafe_allow_html=True)
st.markdown('<p class="subtitle">Search supply chain incidents by description</p>', unsafe_allow_html=True)

query = st.text_input("", placeholder="e.g. package damaged during unloading", label_visibility="collapsed")
search_clicked = st.button("Search")

if search_clicked:
    if query.strip() == "":
        st.warning("Enter a search query first.")
    else:
        results = search(query)
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)
        st.markdown(f'<p class="subtitle">Showing top 5 results for <strong>{query}</strong></p>', unsafe_allow_html=True)

        for r in results:
            st.markdown(f"""
                <div class="result-card">
                    <div class="result-rank">Result {r['rank']}</div>
                    <div class="result-description">{r['description']}</div>
                    <div class="result-meta">{r['category']} &nbsp;·&nbsp; Distance: {r['distance']}</div>
                </div>
            """, unsafe_allow_html=True)