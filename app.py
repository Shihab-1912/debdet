import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import io

from mpl_toolkits.mplot3d import Axes3D
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, auc, confusion_matrix,
    f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Space Debris Detection",
    page_icon="🛸",
    layout="wide",
)

sns.set_style("whitegrid")
sns.set_palette("pastel")

# ── Helpers ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_and_clean(file) -> pd.DataFrame:
    df = pd.read_csv(file)

    # Remove duplicates
    df = df.drop_duplicates()

    # Fill numeric NaNs with median
    num_cols = df.select_dtypes(include=np.number).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Fill categorical NaNs with mode
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)

    # Drop high-missing column if present
    if 'Last_Updated' in df.columns:
        df = df.drop(columns=['Last_Updated'])

    # Convert date columns
    date_cols = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)

    # Clean text columns
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        df[col] = df[col].str.lower().str.strip()
        df[col] = df[col].str.replace(r'[^a-zA-Z0-9 ]', '', regex=True)

    # Remove outliers via IQR
    num_cols = df.select_dtypes(include=np.number).columns
    for col in num_cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]

    return df


@st.cache_data
def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop irrelevant columns
    df = df.drop(
        columns=['ID', 'Name', 'Satellite_ID', 'Launch_Date', 'Notes', 'Extra_Junk'],
        errors='ignore'
    )

    # Interaction features (only if base columns present)
    if 'Apogee_km' in df.columns and 'Perigee_km' in df.columns:
        df['Perigee_Apogee_Diff'] = df['Apogee_km'] - df['Perigee_km']
    if 'Eccentricity' in df.columns and 'Inclination_deg' in df.columns:
        df['Orbit_Stability'] = df['Eccentricity'] * df['Inclination_deg']
    if 'Collision_Probability' in df.columns and 'Radar_Cross_Section_m2' in df.columns:
        df['Risk_Score'] = df['Collision_Probability'] * df['Radar_Cross_Section_m2']
    if 'Altitude_km' in df.columns and 'Collision_Probability' in df.columns:
        df['Altitude_Risk'] = df['Altitude_km'] * df['Collision_Probability']

    # Numeric conversion
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            pass

    # Encode categoricals
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype('category').cat.codes

    df = df.fillna(df.median(numeric_only=True)).fillna(0)

    # Target engineering
    risk_cols = ['Collision_Probability', 'Radar_Cross_Section_m2', 'Altitude_km', 'Eccentricity']
    if all(c in df.columns for c in risk_cols):
        df['Risk_Level_Final'] = (
            df['Collision_Probability'] * 0.6 +
            df['Radar_Cross_Section_m2'] * 0.2 +
            df['Altitude_km'] * 0.0001 +
            df['Eccentricity'] * 0.1
        )
        df['Risk_Level_Final'] = pd.qcut(
            df['Risk_Level_Final'], q=3, labels=[0, 1, 2]
        )
    return df


@st.cache_resource
def train_models(df: pd.DataFrame):
    X = df.drop(columns=['Risk_Level', 'Risk_Level_Final'], errors='ignore')
    y = df['Risk_Level_Final'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    with st.spinner("Training XGBoost…"):
        xgb = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.1,
                            random_state=42, eval_metric='mlogloss')
        xgb.fit(X_train, y_train)

    with st.spinner("Training SVM…"):
        svm = SVC(kernel='rbf', probability=True)
        svm.fit(X_train_s, y_train)

    with st.spinner("Training Random Forest…"):
        rf = RandomForestClassifier(n_estimators=400, random_state=42)
        rf.fit(X_train, y_train)

    with st.spinner("Training Decision Tree…"):
        dt = DecisionTreeClassifier(max_depth=10, random_state=42)
        dt.fit(X_train, y_train)

    return {
        'models': {'XGBoost': xgb, 'SVM': svm, 'Random Forest': rf, 'Decision Tree': dt},
        'scaler': scaler,
        'X': X, 'X_train': X_train, 'X_test': X_test,
        'X_train_s': X_train_s, 'X_test_s': X_test_s,
        'y_train': y_train, 'y_test': y_test,
    }


def make_fig():
    """Return a figure closed to prevent Streamlit double-render."""
    return plt.figure()


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🛸 Space Debris Detection")
st.sidebar.markdown("Upload your raw CSV to begin.")

uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

section = st.sidebar.radio(
    "Navigate",
    ["Overview", "EDA", "Model Training & Evaluation", "Predict"],
    disabled=(uploaded is None),
)

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("🛸 Space Debris Detection & Risk Classification")

if uploaded is None:
    st.info("👈 Upload your `space_debris_uncleaned.csv` from the sidebar to get started.")
    st.stop()

# Load & clean
df_raw = load_and_clean(uploaded)
df_eng = feature_engineer(df_raw)

# ── OVERVIEW ──────────────────────────────────────────────────────────────────
if section == "Overview":
    st.header("📋 Dataset Overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows (after cleaning)", df_raw.shape[0])
    c2.metric("Columns", df_raw.shape[1])
    c3.metric("Missing values", int(df_raw.isnull().sum().sum()))

    st.subheader("First 10 rows")
    st.dataframe(df_raw.head(10), use_container_width=True)

    st.subheader("Summary statistics")
    st.dataframe(df_raw.describe(include='all'), use_container_width=True)

# ── EDA ───────────────────────────────────────────────────────────────────────
elif section == "EDA":
    st.header("🔍 Exploratory Data Analysis")

    # Altitude distribution
    if 'Altitude_km' in df_raw.columns:
        st.subheader("Distribution of Space Debris by Altitude")
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.histplot(df_raw['Altitude_km'], bins=30, kde=True, ax=ax)
        ax.set_xlabel("Altitude (km)")
        ax.set_ylabel("Number of Objects")
        ax.set_title("Distribution of Space Debris Across Orbital Altitudes", fontweight='bold')
        st.pyplot(fig)
        plt.close(fig)
        st.info("Most debris concentrates between ~700–1000 km (Low Earth Orbit).")

    # Risk Level
    if 'Risk_Level' in df_raw.columns:
        st.subheader("Risk Level Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(x='Risk_Level', data=df_raw, ax=ax)
        ax.set_title("Distribution of Risk Levels", fontweight='bold')
        st.pyplot(fig)
        plt.close(fig)
        st.info("Most objects fall under the **medium** risk category.")

    # Debris type
    if 'Debris_Type' in df_raw.columns:
        st.subheader("Debris Type Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.countplot(x='Debris_Type', data=df_raw, ax=ax)
        plt.xticks(rotation=45)
        ax.set_title("Distribution of Debris Types", fontweight='bold')
        st.pyplot(fig)
        plt.close(fig)

    # Altitude vs Size scatter
    if 'Altitude_km' in df_raw.columns and 'Size_m' in df_raw.columns:
        st.subheader("Altitude vs. Debris Size")
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.scatterplot(x='Altitude_km', y='Size_m', data=df_raw, alpha=0.5, ax=ax)
        ax.set_title("Altitude vs Size of Space Debris", fontweight='bold')
        st.pyplot(fig)
        plt.close(fig)
        st.info("No strong relationship between altitude and debris size.")

    # 3D orbital plot
    req_3d = {'Altitude_km', 'Inclination_deg', 'Eccentricity'}
    if req_3d.issubset(df_raw.columns):
        st.subheader("3D Orbital Characteristics")
        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(111, projection='3d')
        sc = ax.scatter(
            df_raw['Altitude_km'], df_raw['Inclination_deg'], df_raw['Eccentricity'],
            c=df_raw['Altitude_km'], cmap='viridis', alpha=0.6
        )
        ax.set_xlabel('Altitude (km)')
        ax.set_ylabel('Inclination (deg)')
        ax.set_zlabel('Eccentricity')
        ax.view_init(elev=20, azim=45)
        fig.colorbar(sc, ax=ax, label='Altitude (km)')
        ax.set_title("3D Orbital Distribution", fontweight='bold')
        st.pyplot(fig)
        plt.close(fig)

    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    corr = df_raw.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm',
                linewidths=0.5, square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation Heatmap of Features", fontweight='bold')
    st.pyplot(fig)
    plt.close(fig)

# ── MODEL TRAINING & EVALUATION ───────────────────────────────────────────────
elif section == "Model Training & Evaluation":
    st.header("🤖 Model Training & Evaluation")

    if 'Risk_Level_Final' not in df_eng.columns:
        st.error("Could not construct target column. Check that your dataset has the required columns.")
        st.stop()

    trained = train_models(df_eng)
    models = trained['models']
    X_test, y_test = trained['X_test'], trained['y_test']
    X_test_s = trained['X_test_s']
    X = trained['X']
    rf = models['Random Forest']
    svm = models['SVM']

    # Metrics table
    results = []
    for name, model in models.items():
        preds = model.predict(X_test_s if name == "SVM" else X_test)
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, average='weighted', zero_division=0),
            "Recall": recall_score(y_test, preds, average='weighted', zero_division=0),
            "F1 Score": f1_score(y_test, preds, average='weighted', zero_division=0),
        })
    results_df = pd.DataFrame(results)

    st.subheader("Model Comparison")
    st.dataframe(results_df.style.format({c: "{:.4f}" for c in results_df.columns[1:]}),
                 use_container_width=True)

    # Bar chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    metrics_m = results_df.melt(id_vars="Model",
                                value_vars=["Accuracy", "F1 Score", "Precision"],
                                var_name="Metric", value_name="Score")
    sns.barplot(ax=axes[0], x="Model", y="Score", hue="Metric", data=metrics_m, palette="Set2")
    axes[0].set_title("Model Performance Comparison", fontweight='bold')
    axes[0].tick_params(axis='x', rotation=20)

    # Feature importances
    importances = rf.feature_importances_
    indices = np.argsort(importances)[-10:]
    axes[1].barh(range(len(indices)), importances[indices],
                 color=sns.color_palette("husl", 10))
    axes[1].set_yticks(range(len(indices)))
    axes[1].set_yticklabels([X.columns[i] for i in indices])
    axes[1].set_title("Top 10 Feature Importances (RF)", fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Confusion matrices
    st.subheader("Confusion Matrices")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    cm_info = [
        (models['Random Forest'], X_test, "Random Forest", "Blues", axes[0][0]),
        (models['SVM'], X_test_s, "SVM", "Purples", axes[0][1]),
        (models['XGBoost'], X_test, "XGBoost", "Greens", axes[1][0]),
        (models['Decision Tree'], X_test, "Decision Tree", "Oranges", axes[1][1]),
    ]
    for model, Xd, title, cmap, ax in cm_info:
        cm = confusion_matrix(y_test, model.predict(Xd))
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax, cbar=False)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices", fontsize=16, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ROC Curve (Random Forest)
    st.subheader("ROC Curve — Random Forest (Best Model)")
    classes = np.unique(y_test)
    y_test_bin = label_binarize(y_test, classes=classes)
    y_score = rf.predict_proba(X_test)

    fpr_d, tpr_d, roc_auc_d = {}, {}, {}
    for i in range(len(classes)):
        fpr_d[i], tpr_d[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc_d[i] = auc(fpr_d[i], tpr_d[i])

    all_fpr = np.unique(np.concatenate(list(fpr_d.values())))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(len(classes)):
        mean_tpr += np.interp(all_fpr, fpr_d[i], tpr_d[i])
    mean_tpr /= len(classes)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(all_fpr, mean_tpr, linewidth=2,
            label="Random Forest (AUC = %.4f)" % auc(all_fpr, mean_tpr))
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Random Forest", fontweight='bold')
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    # Download model
    st.subheader("Download Best Model")
    buf = io.BytesIO()
    joblib.dump(rf, buf)
    buf.seek(0)
    st.download_button(
        "⬇️ Download best_model.pkl",
        data=buf,
        file_name="best_model.pkl",
        mime="application/octet-stream",
    )

# ── PREDICT ──────────────────────────────────────────────────────────────────
elif section == "Predict":
    st.header("🔮 Predict Risk Level")

    if 'Risk_Level_Final' not in df_eng.columns:
        st.error("Target column missing — check dataset columns.")
        st.stop()

    trained = train_models(df_eng)
    rf = trained['models']['Random Forest']
    X = trained['X']

    st.markdown("Enter feature values below to get a risk prediction from the Random Forest model.")

    col1, col2 = st.columns(2)
    user_input = {}
    for i, col in enumerate(X.columns):
        mn = float(X[col].min())
        mx = float(X[col].max())
        med = float(X[col].median())
        target_col = col1 if i % 2 == 0 else col2
        user_input[col] = target_col.number_input(col, min_value=mn, max_value=mx, value=med)

    if st.button("Predict"):
        input_df = pd.DataFrame([user_input])
        pred = rf.predict(input_df)[0]
        proba = rf.predict_proba(input_df)[0]
        labels = {0: "🟢 Low Risk", 1: "🟡 Medium Risk", 2: "🔴 High Risk"}
        st.success(f"Predicted Risk Level: **{labels.get(pred, pred)}**")
        st.bar_chart(
            pd.DataFrame({'Probability': proba},
                         index=[labels.get(i, str(i)) for i in range(len(proba))])
        )
