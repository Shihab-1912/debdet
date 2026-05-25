# Space Debris Detection — Streamlit App

## Deployment

### Streamlit Community Cloud

1. Push this folder to a GitHub repo (keep the files at the **root** of the repo, or set the main module path accordingly in the Streamlit dashboard).
2. In **Streamlit Cloud → App settings**, set:
   - **Main file path**: `app.py`
   - Python version is controlled by `runtime.txt` — it pins **Python 3.11**.
3. Click **Deploy**. All dependencies are installed from `requirements.txt`.

> **Why `runtime.txt`?**  
> Streamlit Cloud was picking up Python 3.14 automatically, which doesn't have
> binary wheels for `xgboost`, `scikit-learn`, or `joblib` yet. `runtime.txt`
> forces Python 3.11, which has full wheel support for all packages.

## Usage

1. Open the deployed app.
2. Upload your `space_debris_uncleaned.csv` via the sidebar.
3. Navigate through **Overview → EDA → Model Training & Evaluation → Predict**.

## File structure

```
sdd/
├── app.py            # Main Streamlit application
├── requirements.txt  # Pinned dependencies
├── runtime.txt       # Pins Python 3.11 for Streamlit Cloud
└── README.md
```
