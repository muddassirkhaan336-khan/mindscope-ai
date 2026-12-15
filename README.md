# 🧠 MindScope AI

Personality DNA analyzer built with **Streamlit + Plotly + scikit-learn**.

**Features**
- 21 sliders in 4 categories (Social Intelligence, Personality Core, Leadership, Growth & Goals)
- Personality type (16 types), AI confidence score gauge, 4-dimension split bars
- KPI cards, horizontal Personality-DNA bar chart, Elite / Average / Needs-Improvement strength meter
- Career match analysis (12 careers) and a personalised 90-day growth roadmap
- Downloadable report (.txt) and scores (.csv)
- 🤖 **AI Text Analyzer** – ML model (TF-IDF + 32 engineered features, trained on 8,675 users) predicts type from your writing
- Animations: gradient title, pop-in type letters, growing bars, progress sequence, balloons
- Built-in "How To Use" guide

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `app.py` | the Streamlit app |
| `ml_engine.py` | feature pipeline + prediction for the text model |
| `mindscope_model.joblib` | trained model (optional – the sliders work without it) |
| `train_model.py` | re-train the model: `python train_model.py mbti_1.csv` |
| `.streamlit/config.toml` | dark theme |

## Deploy free on Streamlit Community Cloud
1. Push this folder to a GitHub repo (keep `mindscope_model.joblib` in the root).
2. Go to https://share.streamlit.io → **New app** → pick the repo, branch `main`, main file `app.py` → **Deploy**.
3. If the model fails to load (scikit-learn version mismatch), run `python train_model.py mbti_1.csv` locally and commit the new `.joblib`.

> For self-reflection and learning only – not a clinical, hiring or diagnostic tool.
