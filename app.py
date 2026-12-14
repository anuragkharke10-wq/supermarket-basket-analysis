"""
Supermarket Basket Analysis - Streamlit App
============================================
Interactive association-rule explorer for a retail chain.

Deploy on Streamlit Community Cloud (see README_DEPLOY.md), or run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# --------------------------------------------------------------------------
st.set_page_config(page_title="Supermarket Basket Analysis",
                   page_icon="🛒", layout="wide")

BLUE, TEAL, AMBER, MUTED, GRID = "#2563EB", "#0D9488", "#D97706", "#6B7280", "#E5E7EB"


# --------------------------------------------------------------------------
# Data loading + model (cached so sliders are fast)
# --------------------------------------------------------------------------
@st.cache_data
def load_transactions(path="groceries.csv"):
    txns = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            items = [i.strip() for i in line.strip().split(",") if i.strip()]
            if items:
                txns.append(items)
    return txns


@st.cache_data
def build_matrix(txns):
    te = TransactionEncoder()
    arr = te.fit(txns).transform(txns)
    return pd.DataFrame(arr, columns=te.columns_)


@st.cache_data
def mine(df, min_support, min_confidence, min_lift):
    freq = apriori(df, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame(), freq
    rules = association_rules(freq, metric="confidence",
                              min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift].copy()
    rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]]
    rules = rules.sort_values(["lift", "confidence", "support"],
                              ascending=False).reset_index(drop=True)
    return rules, freq


# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------
try:
    txns = load_transactions()
except FileNotFoundError:
    st.error("groceries.csv not found. Make sure it sits next to app.py in the repo.")
    st.stop()

df = build_matrix(txns)
item_freq = df.mean().sort_values(ascending=False)
all_items = sorted(df.columns.tolist())

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("🛒 Supermarket Basket Analysis")
st.caption("Discovering which items are bought together — using Apriori "
           "association rules on 9,835 real grocery transactions.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions", f"{len(txns):,}")
c2.metric("Item categories", f"{len(all_items)}")
c3.metric("Avg items / basket", f"{sum(len(t) for t in txns)/len(txns):.2f}")
c4.metric("Most popular item", item_freq.index[0])

# --------------------------------------------------------------------------
# Sidebar controls
# --------------------------------------------------------------------------
st.sidebar.header("⚙️ Rule thresholds")
st.sidebar.write("Tune the three Apriori parameters and watch the rules change.")
min_support = st.sidebar.slider("Minimum support", 0.005, 0.10, 0.010, 0.005,
    help="How often the item-set must appear across all bills.")
min_conf = st.sidebar.slider("Minimum confidence", 0.05, 0.90, 0.20, 0.05,
    help="How often the rule is correct when the 'if' part is in the basket.")
min_lift = st.sidebar.slider("Minimum lift", 1.0, 5.0, 1.0, 0.1,
    help="Lift > 1 means the items appear together more than by chance.")

rules, freq = mine(df, min_support, min_conf, min_lift)

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Data overview (EDA)",
                            "🔗 Association rules",
                            "💡 Basket recommender"])

# ---- Tab 1: EDA ----
with tab1:
    st.subheader("What does a typical basket look like?")
    left, right = st.columns(2)

    with left:
        top = item_freq.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(top.index, top.values * 100, color=BLUE)
        ax.set_xlabel("Share of transactions (%)")
        ax.set_title("Top 15 items by frequency")
        ax.grid(axis="x", color=GRID)
        st.pyplot(fig)

    with right:
        sizes = pd.Series([len(t) for t in txns])
        counts = sizes.value_counts().sort_index()
        counts = counts[counts.index <= 15]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.bar(counts.index, counts.values, color=TEAL)
        ax.set_xlabel("Items in basket")
        ax.set_ylabel("Transactions")
        ax.set_title("Basket-size distribution")
        ax.grid(axis="y", color=GRID)
        st.pyplot(fig)

    st.info("Popular items like **whole milk** and **other vegetables** appear in "
            "a large share of baskets — which is exactly why raw co-occurrence "
            "counts mislead, and why **lift** is needed (see the Rules tab).")

# ---- Tab 2: Rules ----
with tab2:
    st.subheader(f"{len(rules)} rules at your current thresholds")
    if rules.empty:
        st.warning("No rules meet these thresholds. Lower the support or confidence.")
    else:
        show = rules.copy()
        show["support"] = (show["support"] * 100).round(2)
        show["confidence"] = (show["confidence"] * 100).round(1)
        show["lift"] = show["lift"].round(2)
        show.columns = ["If basket has…", "…then also likely",
                        "Support %", "Confidence %", "Lift"]
        st.dataframe(show, use_container_width=True, height=430)
        st.download_button("⬇️ Download these rules (CSV)",
                           rules.to_csv(index=False), "association_rules.csv",
                           "text/csv")

        st.markdown("**Top 10 rules by lift**")
        top = rules.head(10).copy()
        top["label"] = top["antecedents"] + " → " + top["consequents"]
        top = top.iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.barh(top["label"], top["lift"], color=AMBER)
        ax.set_xlabel("Lift")
        ax.grid(axis="x", color=GRID)
        st.pyplot(fig)

# ---- Tab 3: Recommender ----
with tab3:
    st.subheader("“Customers who bought these also bought…”")
    st.write("Pick one or more items currently in the basket. The app shows the "
             "strongest rules (highest lift) whose *if*-side is fully in your basket.")
    picked = st.multiselect("Items in the basket", all_items,
                            default=["whole milk"] if "whole milk" in all_items else [])
    if picked and not rules.empty:
        picked_set = set(picked)
        recs = rules[rules["antecedents"].apply(
            lambda a: set(x.strip() for x in a.split(",")).issubset(picked_set))]
        recs = recs[~recs["consequents"].apply(
            lambda c: any(x.strip() in picked_set for x in c.split(",")))]
        if recs.empty:
            st.warning("No strong recommendation for this combination at the "
                       "current thresholds. Try lowering support/confidence.")
        else:
            for _, r in recs.head(6).iterrows():
                st.success(
                    f"**{r['consequents']}**  —  confidence "
                    f"{r['confidence']*100:.0f}%, lift {r['lift']:.2f}")
    elif not picked:
        st.info("Select at least one item above.")

st.sidebar.markdown("---")
st.sidebar.caption("Model: Apriori + association rules (mlxtend). "
                   "Data: public Groceries dataset.")
