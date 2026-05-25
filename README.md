# Space Debris Risk Detection

Final lightweight Streamlit deployment folder.

This version avoids heavy deployment dependencies such as `plotly`, `pandas`, `numpy`, `scikit-learn`, and `joblib`. It uses Python's standard library plus Streamlit, so Streamlit Cloud starts much faster.

## GitHub root structure

```text
app.py
requirements.txt
runtime.txt
README.md
space_debris_uncleaned.csv
.streamlit/
```

## Run locally

```bash
cd space_debris_streamlit_light
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud

1. Create a GitHub repository.
2. Upload only the contents of this folder.
3. Confirm `app.py`, `requirements.txt`, `runtime.txt`, and `space_debris_uncleaned.csv` are visible in the repository root.
4. In Streamlit Cloud, set the main file path to `app.py`.
5. Deploy or reboot the app.

## Why this version is safer

- Total folder size is under GitHub limits.
- No model file over 100 MB.
- No scikit-learn installation delay.
- No Plotly dependency error.
- No nested app folder import issue.
