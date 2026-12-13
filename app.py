import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================================================
# 1. PAGE CONFIG + STYLING
# =========================================================
st.set_page_config(
    page_title="HFR-MADM Clinical Portal",
    page_icon="🩺",
    layout="wide"
)

st.markdown("""
<style>
.stApp { background-color: #f8f9fa; }

.main-header {
    background: linear-gradient(90deg, #002b5b 0%, #004e92 100%);
    padding: 2rem;
    border-radius: 15px;
    color: white;
    margin-bottom: 2rem;
    box-shadow: 0 8px 16px rgba(0,0,0,0.1);
}

[data-testid="stSidebar"] {
    background-image: linear-gradient(180deg, #002b5b 0%, #004e92 100%) !important;
    background-color: #002b5b !important;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
.sidebar-title {
    color: white !important;
    font-weight: 700 !important;
}
div[data-baseweb="select"] > div { color: black !important; }

.sidebar-card {
    background-color: rgba(255, 255, 255, 0.15) !important;
    backdrop-filter: blur(10px);
    padding: 16px;
    border-radius: 15px;
    border: 1px solid rgba(255, 255, 255, 0.2);
    margin-bottom: 1rem;
    color: white !important;
}
.sidebar-card b, .sidebar-card span, .sidebar-card div { color: white !important; }

.rank-badge {
    background: linear-gradient(90deg, #ffd700 0%, #ffae00 100%) !important;
    color: #002b5b !important;
    padding: 12px;
    border-radius: 12px;
    font-weight: 700;
    text-align: center;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 2. DATA LOADING (drops ID columns & preserves raw features for UI)
# =========================================================
def load_datasets(folder="data", uploaded_files=None):
    """Loads CSVs, tracks retention rate, drops ID-like columns,
    and prepares both One-Hot Encoded features for training and raw
    features for human-readable UI inputs.
    """
    datasets = {}
    sources = []

    if os.path.exists(folder):
        for file in os.listdir(folder):
            if file.endswith(".csv"):
                sources.append((file, os.path.join(folder, file)))

    if uploaded_files:
        for f in uploaded_files:
            sources.append((f.name, f))

    for name, source in sources:
        try:
            raw = pd.read_csv(source)
        except Exception:
            continue

        original_rows = len(raw)
        if original_rows == 0:
            continue

        # Drop 100% empty columns and all ID-like columns
        df = raw.dropna(axis=1, how="all")
        id_cols = [
            c for c in df.columns
            if c.strip().lower() in {"id", "patient_id", "index", "sl_no", "sno"}
            or c.strip().lower().endswith("_id")
            or c.lower().startswith("unnamed")
        ]
        df = df.drop(columns=id_cols, errors="ignore")

        df = df.dropna().drop_duplicates()
        cleaned_rows = len(df)
        retention_rate = cleaned_rows / original_rows if original_rows else 0

        if df.shape[0] < 10 or df.shape[1] < 2:
            continue

        X_raw = df.iloc[:, :-1].copy()
        y_raw = df.iloc[:, -1].copy()

        # Encode target with LabelEncoder
        if not pd.api.types.is_numeric_dtype(y_raw):
            y = pd.Series(LabelEncoder().fit_transform(y_raw.astype(str)), index=y_raw.index)
        else:
            y = y_raw

        if y.nunique() < 2:
            continue

        # One-Hot Encode categorical features for Logistic Regression
        X_encoded = pd.get_dummies(X_raw, drop_first=True, dtype=float)

        datasets[name] = {
            "X": X_encoded,
            "y": y,
            "X_raw": X_raw,
            "retention": retention_rate
        }

    return datasets


# =========================================================
# 3. HFR-MADM RANKING
# =========================================================
def normalized_entropy_balance(y):
    counts = y.value_counts(normalize=True).values
    k = len(counts)
    if k <= 1:
        return 0.0
    ent = -np.sum(counts * np.log(counts + 1e-9))
    return ent / np.log(k)


def hfr_madm_logic(datasets, weights, n_bootstrap=8, seed=42):
    rng = np.random.default_rng(seed)
    results = []

    for name, d in datasets.items():
        X, y, retention = d["X"], d["y"], d["retention"]
        n = len(X)

        size_samples, balance_samples, feat_samples = [], [], []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            Xb, yb = X.iloc[idx], y.iloc[idx]
            size_samples.append(min(len(Xb) / 1500, 1.0))
            balance_samples.append(normalized_entropy_balance(yb))
            feat_samples.append(min(Xb.shape[1] / 25, 1.0))

        criteria_stats = {
            "size": (np.mean(size_samples), np.std(size_samples)),
            "balance": (np.mean(balance_samples), np.std(balance_samples)),
            "features": (np.mean(feat_samples), np.std(feat_samples)),
            "reliability": (retention, 0.0),
        }

        agg_mean, agg_uncertainty = 0.0, 0.0
        for i, key in enumerate(["size", "balance", "features", "reliability"]):
            mean_val, std_val = criteria_stats[key]
            agg_mean += weights[i] * mean_val
            agg_uncertainty += weights[i] * std_val

        final_score = agg_mean - agg_uncertainty

        results.append({
            "Dataset": name,
            "Score": round(final_score, 4),
            "Uncertainty": round(agg_uncertainty, 4),
            "Samples": n,
            "Features": X.shape[1],
            "Balance": round(criteria_stats["balance"][0], 3),
            "Reliability": round(retention, 3),
        })

    return pd.DataFrame(results).sort_values("Score", ascending=False)


# =========================================================
# 4. MODEL TRAINING
# =========================================================
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_train_s, y_train)
    preds = model.predict(X_test_s)

    X_all_s = StandardScaler().fit_transform(X)
    cv_scores = cross_val_score(LogisticRegression(max_iter=1000, class_weight="balanced"), X_all_s, y, cv=5)

    return (
        model,
        accuracy_score(y_test, preds),
        cv_scores,
        confusion_matrix(y_test, preds),
        classification_report(y_test, preds, output_dict=True),
        scaler,
        X.columns
    )


# =========================================================
# 5. SIDEBAR
# =========================================================
st.sidebar.markdown(
    """
    <div style="text-align:center;">
        <img src="https://cdn-icons-png.flaticon.com/512/3774/3774299.png" width="90"/>
        <div class="sidebar-title">Navigation Menu</div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown('<div class="sidebar-card">📤 <b>Add a Dataset</b>', unsafe_allow_html=True)
uploaded = st.sidebar.file_uploader(
    "Upload additional CSVs (last column = target)",
    type=["csv"], accept_multiple_files=True
)
st.sidebar.markdown('</div>', unsafe_allow_html=True)

all_data = load_datasets("data", uploaded_files=uploaded)
if not all_data:
    st.error("❌ No usable datasets found. Add CSVs to the 'data' folder or upload one from the sidebar.")
    st.stop()

st.sidebar.markdown('<div class="sidebar-card">⚖️ <b>Ranking Weights</b>', unsafe_allow_html=True)
w_size = st.sidebar.slider("Sample size weight", 0.0, 1.0, 0.35, 0.05)
w_balance = st.sidebar.slider("Class balance weight", 0.0, 1.0, 0.25, 0.05)
w_features = st.sidebar.slider("Feature richness weight", 0.0, 1.0, 0.25, 0.05)
w_reliability = st.sidebar.slider("Data reliability weight", 0.0, 1.0, 0.15, 0.05)
raw_weights = np.array([w_size, w_balance, w_features, w_reliability])
weights = raw_weights / raw_weights.sum() if raw_weights.sum() > 0 else np.array([0.25]*4)
st.sidebar.caption(f"Normalized: {', '.join(f'{w:.2f}' for w in weights)}")
st.sidebar.markdown('</div>', unsafe_allow_html=True)

rankings = hfr_madm_logic(all_data, weights)
rankings = rankings.reset_index(drop=True)
rankings.insert(0, "Rank", rankings.index + 1)

st.sidebar.markdown("---")
st.sidebar.markdown('<div class="sidebar-card">📂 <b>Database Access</b>', unsafe_allow_html=True)
dataset_choice = st.sidebar.selectbox("", list(all_data.keys()))
st.sidebar.markdown('</div>', unsafe_allow_html=True)

st.sidebar.markdown('<div class="sidebar-card">🏷️ <b>Top Ranked Dataset</b>', unsafe_allow_html=True)
st.sidebar.markdown(
    f'<div class="rank-badge">{rankings.iloc[0]["Dataset"]}</div>',
    unsafe_allow_html=True
)
st.sidebar.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# 6. MAIN INTERFACE
# =========================================================
st.markdown(f"""
<div class="main-header">
    <h1>🩺 Predictive Healthcare Decision System</h1>
    <p>HFR-MADM Optimized Analysis | Active Source: {dataset_choice}</p>
</div>
""", unsafe_allow_html=True)

X_sel = all_data[dataset_choice]["X"]
y_sel = all_data[dataset_choice]["y"]
X_raw_sel = all_data[dataset_choice]["X_raw"]

model, acc, cv_scores, cm, report, scaler, feature_names = train_model(X_sel, y_sel)

tab1, tab2, tab3 = st.tabs(
    ["📊 Data Intelligence", "🧪 Model Performance", "🔍 Risk Diagnosis"]
)

with tab1:
    with st.expander("ℹ️ How this ranking works", expanded=False):
        st.write(
            "Each dataset is scored on 4 criteria: sample size, class balance "
            "(entropy-based, so it works for multi-class targets too), feature "
            "richness, and reliability (share of rows that survived cleaning — "
            "a proxy for original data quality). Size, balance, and feature "
            "scores are recomputed across several bootstrap resamples of each "
            "dataset, so each carries a range of plausible values rather than "
            "a single fixed number. The final score is the weighted average of "
            "these criteria, minus a penalty for how much that value swings "
            "across resamples."
        )

    st.markdown("### *HFR-MADM Quality Ranking*")
    st.dataframe(
        rankings.style
        .background_gradient(cmap="Blues", subset=["Score"])
        .format({"Score": "{:.3f}", "Uncertainty": "{:.3f}", "Balance": "{:.3f}", "Reliability": "{:.3f}"}),
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write("*Dataset Quality Scores (with uncertainty band)*")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.barh(rankings["Dataset"], rankings["Score"], xerr=rankings["Uncertainty"],
                 color="#004e92", capsize=4)
        ax1.invert_yaxis()
        ax1.set_xlabel("Score")
        st.pyplot(fig1)

    with col2:
        st.write("*Dataset Size vs Feature Count*")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.barplot(data=rankings, x="Samples", y="Dataset", palette="Blues_d", ax=ax2)
        ax2.set_xlabel("Number of Samples")
        ax2.set_ylabel("Dataset")
        st.pyplot(fig2)

with tab2:
    st.markdown("### **Metrics**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test-Split Accuracy", f"{acc:.2%}")
    m2.metric("5-Fold CV Accuracy", f"{cv_scores.mean():.2%}", f"±{cv_scores.std():.2%}")
    m3.metric("Weighted F1-Score", f"{report['weighted avg']['f1-score']:.2%}")
    m4.metric("Processed Samples", f"{int(report['macro avg']['support'])}")
    st.caption(
        "CV accuracy is a more stable estimate than the single test-split number above — "
        "use it as the headline figure if asked how confident the model's accuracy claim is."
    )

    st.markdown("---")
    l, r = st.columns(2)
    with l:
        st.write("**Confusion Matrix**")
        fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
        st.pyplot(fig_cm)

    with r:
        st.write("**Clinical Feature Weights**")
        coef = pd.Series(abs(model.coef_[0]), index=feature_names)
        fig_fi, ax_fi = plt.subplots(figsize=(6, 4))
        coef.nlargest(10).plot(kind="barh", color="#004e92", ax=ax_fi)
        ax_fi.invert_yaxis()
        st.pyplot(fig_fi)

with tab3:
    st.markdown("### **Patient Risk Predictor**")
    st.info("Input clinical parameters to generate a risk probability score.")

    form_col, info_col = st.columns([2, 1])

    with info_col:
        st.write("**Overall Dataset Risk Context**")
        risk_counts = y_sel.value_counts().sort_index()
        class_labels = risk_counts.index.tolist()
        sizes = risk_counts.values.tolist()
        palette = ['#4A90E2', '#E53935', '#F5A623', '#7ED321']
        colors = [palette[i % len(palette)] for i in range(len(class_labels))]
        labels = [f"Class {c}" for c in class_labels]

        fig_pie, ax_pie = plt.subplots(figsize=(3, 2))
        ax_pie.pie(
            sizes, labels=labels, autopct='%1.1f%%', startangle=90,
            colors=colors, radius=1.0, textprops={'fontsize': 7},
            wedgeprops={'edgecolor': 'white', 'linewidth': 1}
        )
        ax_pie.axis('equal')
        st.pyplot(fig_pie, bbox_inches='tight')
        plt.close(fig_pie)
        st.caption("This chart shows the distribution of the entire dataset.")

    with form_col:
        with st.form("clinical_form"):
            cols = st.columns(2)
            raw_inputs = {}
            for i, col in enumerate(X_raw_sel.columns):
                with cols[i % 2]:
                    if not pd.api.types.is_numeric_dtype(X_raw_sel[col]):
                        options = sorted(X_raw_sel[col].dropna().unique().tolist())
                        raw_inputs[col] = st.selectbox(col, options)
                    else:
                        raw_inputs[col] = st.number_input(
                            col, value=float(X_raw_sel[col].median())
                        )
            submit = st.form_submit_button("Generate Individual Prediction", use_container_width=True)

    if submit:
        st.divider()
        # One-hot encode single patient row and align columns to training features
        input_df = pd.DataFrame([raw_inputs])
        input_encoded = pd.get_dummies(input_df, drop_first=True, dtype=float)
        input_aligned = input_encoded.reindex(columns=feature_names, fill_value=0.0)

        input_scaled = scaler.transform(input_aligned)
        minority_class = y_sel.value_counts().idxmin()
        minority_idx = list(model.classes_).index(minority_class)
        risk_prob = model.predict_proba(input_scaled)[0][minority_idx]

        if risk_prob >= 0.60:
            st.error(f"### ⚠️ HIGH RISK ({risk_prob:.1%} Risk Probability)")
            st.warning("**Recommendation:** Immediate clinical review and diagnostic follow-up recommended.")
        elif risk_prob >= 0.30:
            st.warning(f"### 🟠 MODERATE RISK ({risk_prob:.1%} Risk Probability)")
            st.info("**Recommendation:** Preventive monitoring and lifestyle/clinical consultation advised.")
        else:
            st.success(f"### ✅ LOW RISK ({risk_prob:.1%} Risk Probability)")
            st.toast("Analysis Complete: Low Risk Detected", icon='✅')
