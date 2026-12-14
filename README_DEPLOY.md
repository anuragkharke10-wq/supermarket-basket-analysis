# Supermarket Basket Analysis — Streamlit App

An interactive association-rule explorer (Apriori) for a retail chain, built on
the public **Groceries** dataset (9,835 transactions, 169 item categories).

## Files in this folder
| File | Purpose |
|------|---------|
| `app.py` | The Streamlit application |
| `groceries.csv` | The transaction dataset (bundled so the app is self-contained) |
| `requirements.txt` | Python dependencies for Streamlit Cloud |

## Run it locally (optional, to test first)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open the URL it prints (usually http://localhost:8501).

## Deploy on Streamlit Community Cloud (free) — the submission step

1. **Create a GitHub repo.** Sign in at github.com → **New repository** →
   name it e.g. `supermarket-basket-analysis` → **Create**.
2. **Upload the three files** (`app.py`, `groceries.csv`, `requirements.txt`).
   Easiest in the browser: on the repo page click **Add file → Upload files**,
   drag all three in, then **Commit changes**. Keep them in the repo root.
3. **Go to** https://share.streamlit.io and sign in with the same GitHub account.
4. Click **Create app → Deploy a public app from GitHub**.
5. Fill in:
   - **Repository:** `your-username/supermarket-basket-analysis`
   - **Branch:** `main`
   - **Main file path:** `app.py`
6. Click **Deploy**. The first build takes 2–4 minutes while it installs the
   requirements. When it finishes you get a public URL like
   `https://supermarket-basket-analysis.streamlit.app` — **this is the link you
   submit / demo.**

## What to show in the demo
- **Data overview tab:** top items and basket sizes (your EDA).
- **Association rules tab:** move the support / confidence / lift sliders and
  watch the rule count and table update live; download the rules as CSV.
- **Basket recommender tab:** add items (e.g. *root vegetables* + *tropical
  fruit*) and show the “customers also bought” suggestions it returns.

## Troubleshooting
- *"groceries.csv not found"* → the CSV must be in the **same folder** as
  `app.py` in the repo (the repo root if `app.py` is in the root).
- *Build fails on dependencies* → confirm `requirements.txt` was uploaded and
  is spelled exactly as above.
- *App sleeps after inactivity* → free apps sleep; just open the URL and it
  wakes in a few seconds. Open it a minute before your demo.
