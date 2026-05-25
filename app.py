from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import streamlit as st


DATA_PATH = Path(__file__).with_name("space_debris_uncleaned.csv")

LOW_THRESHOLD = 0.11076287915701526
HIGH_THRESHOLD = 0.14393594866075193

NUMERIC_FIELDS = {
    "Altitude_km": {"label": "Altitude (km)", "min": 200.0, "default": 854.7371872097834, "max": 1980.1983530234575},
    "Inclination_deg": {"label": "Inclination (deg)", "min": 0.0, "default": 90.54804725812772, "max": 180.0},
    "Eccentricity": {"label": "Eccentricity", "min": 0.0, "default": 0.2500195210788495, "max": 0.5},
    "Perigee_km": {"label": "Perigee (km)", "min": 100.0, "default": 797.6179856355245, "max": 1801.4711975280889},
    "Apogee_km": {"label": "Apogee (km)", "min": 150.0, "default": 898.8082880215975, "max": 2306.7966840069885},
    "Size_m": {"label": "Size (m)", "min": 0.0036952920506893956, "default": 0.9841892568081066, "max": 150.0},
    "Radar_Cross_Section_m2": {"label": "Radar Cross Section (m2)", "min": 0.001, "default": 0.04971044132046163, "max": 13.663648612975852},
    "Collision_Probability": {"label": "Collision Probability", "min": 0.0000000133, "default": 0.000695289169611117, "max": 0.011122103348164174},
}

CATEGORICAL_FIELDS = {
    "Operator": ["arianespace", "casc", "cnsa", "esa", "isro", "jaxa", "nasa", "roscosmos", "spacex", "unknown", "ussf"],
    "Country": ["china", "europe", "india", "japan", "russia", "uk", "usa", "ussr"],
    "Status": ["active", "debris", "decayed", "defunct", "manned"],
    "Material": ["aluminium", "composite", "plastic", "steel", "titanium", "unknown"],
    "Debris_Type": ["antenna", "battery", "bolt", "fairing", "fragment", "paint flake", "panel", "rocket body", "tank"],
    "Tracked": ["no", "yes"],
}


st.set_page_config(
    page_title="Space Debris Risk Detection",
    page_icon=":satellite:",
    layout="wide",
)


@st.cache_data
def load_dataset_summary() -> dict:
    risk_counts: Counter[str] = Counter()
    debris_counts: Counter[str] = Counter()
    country_counts: Counter[str] = Counter()
    altitude_values: list[float] = []
    row_count = 0

    with DATA_PATH.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            row_count += 1
            risk_counts[(row.get("Risk_Level") or "Unknown").strip().title()] += 1
            debris_counts[(row.get("Debris_Type") or "Unknown").strip().lower()] += 1
            country_counts[(row.get("Country") or "Unknown").strip().title()] += 1
            try:
                altitude_values.append(float(row.get("Altitude_km") or ""))
            except ValueError:
                pass

    return {
        "row_count": row_count,
        "risk_counts": dict(risk_counts),
        "debris_counts": dict(debris_counts.most_common(8)),
        "country_counts": dict(country_counts.most_common(8)),
        "altitude_min": min(altitude_values),
        "altitude_max": max(altitude_values),
        "altitude_avg": sum(altitude_values) / len(altitude_values),
    }


def calculate_risk_score(values: dict[str, float]) -> float:
    return (
        values["Collision_Probability"] * 0.6
        + values["Radar_Cross_Section_m2"] * 0.2
        + values["Altitude_km"] * 0.0001
        + values["Eccentricity"] * 0.1
    )


def classify_risk(score: float) -> str:
    if score <= LOW_THRESHOLD:
        return "Low"
    if score <= HIGH_THRESHOLD:
        return "Medium"
    return "High"


def confidence_text(score: float) -> str:
    if score <= LOW_THRESHOLD:
        distance = LOW_THRESHOLD - score
    elif score <= HIGH_THRESHOLD:
        distance = min(score - LOW_THRESHOLD, HIGH_THRESHOLD - score)
    else:
        distance = score - HIGH_THRESHOLD

    if distance > 0.02:
        return "High confidence"
    if distance > 0.008:
        return "Moderate confidence"
    return "Near boundary"


summary = load_dataset_summary()

st.title("Space Debris Risk Detection")
st.caption("Lightweight Streamlit deployment based on the risk-scoring workflow from the notebook.")

top_metrics = st.columns(4)
top_metrics[0].metric("Dataset Rows", f"{summary['row_count']:,}")
top_metrics[1].metric("Average Altitude", f"{summary['altitude_avg']:.1f} km")
top_metrics[2].metric("Low Threshold", f"{LOW_THRESHOLD:.4f}")
top_metrics[3].metric("High Threshold", f"{HIGH_THRESHOLD:.4f}")

tab_predict, tab_explore, tab_data = st.tabs(["Predict", "Explore", "Dataset"])

with tab_predict:
    st.subheader("Predict debris risk level")
    left, right = st.columns(2)
    values: dict[str, float] = {}

    with left:
        st.markdown("#### Orbital measurements")
        for field in list(NUMERIC_FIELDS)[:4]:
            config = NUMERIC_FIELDS[field]
            values[field] = st.number_input(
                config["label"],
                min_value=float(config["min"]),
                max_value=float(config["max"]),
                value=float(config["default"]),
                format="%.6f",
            )

    with right:
        st.markdown("#### Object measurements")
        for field in list(NUMERIC_FIELDS)[4:]:
            config = NUMERIC_FIELDS[field]
            values[field] = st.number_input(
                config["label"],
                min_value=float(config["min"]),
                max_value=float(config["max"]),
                value=float(config["default"]),
                format="%.6f",
            )

    cat_cols = st.columns(3)
    for index, (field, options) in enumerate(CATEGORICAL_FIELDS.items()):
        cat_cols[index % 3].selectbox(field.replace("_", " "), options)

    if st.button("Predict risk", type="primary"):
        score = calculate_risk_score(values)
        risk = classify_risk(score)
        st.success(f"Predicted Risk Level: {risk}")
        st.metric("Risk Score", f"{score:.6f}", confidence_text(score))
        st.progress(min(max(score / 0.22, 0.0), 1.0))

with tab_explore:
    st.subheader("Dataset overview")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Risk level distribution")
        st.bar_chart(summary["risk_counts"])

    with col2:
        st.markdown("#### Top debris types")
        st.bar_chart(summary["debris_counts"])

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("#### Top countries")
        st.bar_chart(summary["country_counts"])

    with col4:
        st.markdown("#### Altitude range")
        st.write(f"Minimum altitude: **{summary['altitude_min']:.1f} km**")
        st.write(f"Maximum altitude: **{summary['altitude_max']:.1f} km**")
        st.write(f"Average altitude: **{summary['altitude_avg']:.1f} km**")

with tab_data:
    st.subheader("Dataset file")
    st.write(f"Included dataset: `{DATA_PATH.name}`")
    st.write("This deployment keeps the original dataset in the repository and calculates summary statistics at runtime.")
    with DATA_PATH.open("rb") as file:
        st.download_button(
            "Download dataset",
            file,
            file_name="space_debris_uncleaned.csv",
            mime="text/csv",
        )
