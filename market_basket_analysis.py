"""
Supermarket Basket Analysis - Association Rule Mining (Apriori)
================================================================
Case study: discover which items are bought together in a retail chain
so the chain can design shelf layouts and combo offers.

Dataset : Groceries (9,835 real point-of-sale transactions, 169 item
          categories) - a standard public market-basket dataset.
Method  : Apriori frequent-itemset mining + association rules
          (support, confidence, lift).

This single script performs:
  1. Data loading
  2. Data preprocessing + one-hot (transaction) encoding
  3. Exploratory Data Analysis (EDA) with saved charts
  4. Apriori frequent itemset mining
  5. Association rule generation (support / confidence / lift)
  6. Ranking + filtering of rules
  7. Saving of all artefacts used by the report, slides and app

Run:  python market_basket_analysis.py
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless: save figures, do not display
import matplotlib.pyplot as plt

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "groceries.csv")
OUT  = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)

# A clean, colour-blind-safe palette (one visual system across all charts)
INK   = "#1A1D29"
MUTED = "#6B7280"
BLUE  = "#2563EB"
TEAL  = "#0D9488"
AMBER = "#D97706"
GRID  = "#E5E7EB"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.dpi": 130, "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------
# 1. DATA LOADING
# --------------------------------------------------------------------------
def load_transactions(path):
    """Each line of the file is one bill: a comma-separated list of items."""
    transactions = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            items = [i.strip() for i in line.strip().split(",") if i.strip()]
            if items:
                transactions.append(items)
    return transactions


# --------------------------------------------------------------------------
# 3. EDA
# --------------------------------------------------------------------------
def run_eda(transactions, item_freq):
    n_tx = len(transactions)
    sizes = pd.Series([len(t) for t in transactions])
    n_items = item_freq.shape[0]

    print(f"Transactions            : {n_tx:,}")
    print(f"Unique item categories  : {n_items}")
    print(f"Avg items per basket    : {sizes.mean():.2f}")
    print(f"Median items per basket : {sizes.median():.0f}")
    print(f"Largest basket          : {sizes.max()} items")

    # Chart A: Top 15 most frequently purchased items
    top = item_freq.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(top.index, top.values * 100, color=BLUE)
    ax.set_xlabel("Share of transactions containing the item (%)")
    ax.set_title("Top 15 items by purchase frequency (support)", color=INK,
                 fontweight="bold")
    for y, v in enumerate(top.values * 100):
        ax.text(v + 0.3, y, f"{v:.1f}%", va="center", color=MUTED, fontsize=9)
    ax.margins(x=0.12)
    fig.savefig(os.path.join(OUT, "eda_top_items.png"))
    plt.close(fig)

    # Chart B: Distribution of basket sizes
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    counts = sizes.value_counts().sort_index()
    counts = counts[counts.index <= 15]
    ax.bar(counts.index, counts.values, color=TEAL)
    ax.set_xlabel("Number of items in a basket")
    ax.set_ylabel("Number of transactions")
    ax.set_title("How many items are in a typical basket?", color=INK,
                 fontweight="bold")
    fig.savefig(os.path.join(OUT, "eda_basket_sizes.png"))
    plt.close(fig)

    return {
        "n_tx": n_tx, "n_items": n_items,
        "avg_basket": round(sizes.mean(), 2),
        "median_basket": int(sizes.median()),
        "max_basket": int(sizes.max()),
    }


# --------------------------------------------------------------------------
# 5/6. RULE MINING
# --------------------------------------------------------------------------
def mine_rules(df_onehot, min_support=0.01, min_confidence=0.20, min_lift=1.0):
    frequent = apriori(df_onehot, min_support=min_support, use_colnames=True)
    print(f"\nFrequent itemsets (support >= {min_support}): {len(frequent)}")

    rules = association_rules(frequent, metric="confidence",
                              min_threshold=min_confidence)
    # Keep only genuinely useful (positively correlated) rules
    rules = rules[rules["lift"] >= min_lift].copy()

    # Readable columns
    rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    rules = rules[["antecedents", "consequents", "support",
                   "confidence", "lift"]]
    # Rank: lift first (surprise/strength), then confidence, then support
    rules = rules.sort_values(["lift", "confidence", "support"],
                              ascending=False).reset_index(drop=True)
    print(f"Rules after pruning (lift >= {min_lift}): {len(rules)}")
    return frequent, rules


def chart_rules(rules):
    """Scatter of confidence vs support, bubble size/colour = lift."""
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    sc = ax.scatter(rules["support"] * 100, rules["confidence"] * 100,
                    s=rules["lift"] * 30, c=rules["lift"],
                    cmap="viridis", alpha=0.75, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Support (%)")
    ax.set_ylabel("Confidence (%)")
    ax.set_title("Every discovered rule, coloured by lift", color=INK,
                 fontweight="bold")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Lift")
    fig.savefig(os.path.join(OUT, "rules_scatter.png"))
    plt.close(fig)

    # Bar chart: top 10 rules by lift
    top = rules.head(10).copy()
    top["label"] = top["antecedents"] + "  →  " + top["consequents"]
    top = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.barh(top["label"], top["lift"], color=AMBER)
    ax.set_xlabel("Lift")
    ax.set_title("Top 10 association rules by lift", color=INK, fontweight="bold")
    for y, v in enumerate(top["lift"]):
        ax.text(v + 0.03, y, f"{v:.2f}", va="center", color=MUTED, fontsize=9)
    ax.margins(x=0.12)
    fig.savefig(os.path.join(OUT, "rules_top_lift.png"))
    plt.close(fig)


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("SUPERMARKET BASKET ANALYSIS  -  Apriori association rules")
    print("=" * 60)

    # 1. Load
    transactions = load_transactions(DATA)

    # 2. Preprocess -> one-hot transaction matrix
    te = TransactionEncoder()
    arr = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(arr, columns=te.columns_)

    # Item frequency (= single-item support), descending
    item_freq = df.mean().sort_values(ascending=False)
    item_freq.to_csv(os.path.join(OUT, "item_frequency.csv"),
                     header=["support"])

    # 3. EDA
    print("\n--- EDA ---")
    stats = run_eda(transactions, item_freq)

    # 5/6. Mine + prune
    print("\n--- RULE MINING ---")
    frequent, rules = mine_rules(df, min_support=0.01,
                                 min_confidence=0.20, min_lift=1.0)
    rules.to_csv(os.path.join(OUT, "association_rules.csv"), index=False)

    # Charts
    chart_rules(rules)

    # Console preview of the headline rules
    print("\nTop 10 rules by lift:")
    show = rules.head(10).copy()
    for c in ("support", "confidence", "lift"):
        show[c] = show[c].round(3)
    print(show.to_string(index=False))

    # Persist a tiny stats file for the report/slides
    pd.Series(stats).to_csv(os.path.join(OUT, "dataset_stats.csv"),
                            header=["value"])
    print(f"\nAll artefacts written to: {OUT}")


if __name__ == "__main__":
    main()
