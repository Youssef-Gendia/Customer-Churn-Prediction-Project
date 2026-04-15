import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title='ChurnGuard AI',
    page_icon='⚡',
    layout='wide',
    initial_sidebar_state='expanded'
)

DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0d1117;
    color: #c9d1d9;
}

.stApp { background-color: #0d1117; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-right: 1px solid #21262d;
}

.hero-banner {
    background: linear-gradient(135deg, #0d1117 0%, #1a1f2e 50%, #0d1117 100%);
    border: 1px solid #FFD700;
    border-radius: 16px;
    padding: 40px;
    margin-bottom: 32px;
    text-align: center;
    box-shadow: 0 0 40px rgba(255, 215, 0, 0.08);
}

.hero-title {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(90deg, #FFD700, #FFA500, #FFD700);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    letter-spacing: -1px;
}

.hero-sub {
    color: #8b949e;
    font-size: 1.1rem;
    margin-top: 8px;
    font-weight: 300;
}

.metric-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.metric-card:hover {
    border-color: #FFD700;
    box-shadow: 0 0 20px rgba(255, 215, 0, 0.1);
}

.metric-label {
    color: #8b949e;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 500;
    margin-bottom: 6px;
}

.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #FFD700;
}

.section-header {
    color: #FFD700;
    font-size: 1.1rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 2px;
    border-left: 3px solid #FFD700;
    padding-left: 12px;
    margin: 28px 0 18px 0;
}

.result-card-churn {
    background: linear-gradient(135deg, #1a0a0a, #2d0f0f);
    border: 2px solid #f85149;
    border-radius: 16px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 0 40px rgba(248, 81, 73, 0.15);
}

.result-card-safe {
    background: linear-gradient(135deg, #0a1a0a, #0f2d0f);
    border: 2px solid #3fb950;
    border-radius: 16px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 0 40px rgba(63, 185, 80, 0.15);
}

.result-label {
    font-size: 1rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-weight: 500;
}

.result-verdict {
    font-size: 2.8rem;
    font-weight: 700;
    margin: 8px 0;
}

.result-verdict-churn { color: #f85149; }
.result-verdict-safe  { color: #3fb950; }

.risk-badge-high {
    display: inline-block;
    background: rgba(248, 81, 73, 0.15);
    border: 1px solid #f85149;
    color: #f85149;
    border-radius: 20px;
    padding: 4px 16px;
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.risk-badge-low {
    display: inline-block;
    background: rgba(63, 185, 80, 0.15);
    border: 1px solid #3fb950;
    color: #3fb950;
    border-radius: 20px;
    padding: 4px 16px;
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stTextInput > div > div > input {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    color: #c9d1d9 !important;
    border-radius: 8px !important;
}

.stSelectbox > div > div:focus-within,
.stNumberInput > div > div > input:focus {
    border-color: #FFD700 !important;
    box-shadow: 0 0 0 2px rgba(255, 215, 0, 0.1) !important;
}

div[data-testid="stFileUploader"] {
    background: #161b22;
    border: 2px dashed #30363d;
    border-radius: 12px;
    padding: 20px;
    transition: border-color 0.2s;
}

div[data-testid="stFileUploader"]:hover {
    border-color: #FFD700;
}

.stButton > button {
    background: linear-gradient(135deg, #FFD700, #FFA500) !important;
    color: #0d1117 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 14px 32px !important;
    width: 100% !important;
    letter-spacing: 0.5px !important;
    transition: opacity 0.2s ease, transform 0.1s ease !important;
    box-shadow: 0 4px 20px rgba(255, 215, 0, 0.25) !important;
}

.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 25px rgba(255, 215, 0, 0.35) !important;
}

.stButton > button:active {
    transform: translateY(0) !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: #161b22;
    border-radius: 10px;
    padding: 4px;
    border: 1px solid #21262d;
}

.stTabs [data-baseweb="tab"] {
    color: #8b949e;
    font-weight: 500;
    border-radius: 8px;
    padding: 8px 20px;
}

.stTabs [aria-selected="true"] {
    background: #FFD700 !important;
    color: #0d1117 !important;
    font-weight: 700 !important;
}

.stDataFrame { border-radius: 10px; overflow: hidden; }

hr {
    border-color: #21262d;
    margin: 24px 0;
}

.footer-note {
    text-align: center;
    color: #30363d;
    font-size: 0.75rem;
    padding: 20px 0 10px;
    letter-spacing: 1px;
}
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model_data, preprocessor = None, None
    if os.path.exists('best_model.pkl'):
        with open('best_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
    if os.path.exists('preprocessor.pkl'):
        with open('preprocessor.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
    return model_data, preprocessor


def get_feature_names(preprocessor):
    try:
        num_cols = list(preprocessor.transformers_[0][2])
        cat_encoder = preprocessor.named_transformers_['cat']
        if hasattr(cat_encoder, 'named_steps'):
            encoder = cat_encoder.named_steps['encoder']
        else:
            encoder = cat_encoder
        cat_cols = encoder.get_feature_names_out(preprocessor.transformers_[1][2]).tolist()
        return num_cols + cat_cols
    except Exception:
        return None


def make_prediction(model_data, input_df):
    pipe = model_data['model']
    prob = pipe.predict_proba(input_df)[:, 1]
    pred = pipe.predict(input_df)
    return pred, prob


def render_prob_bar(prob: float):
    pct = int(prob * 100)
    color = '#f85149' if prob >= 0.5 else '#3fb950'
    bar_html = f"""
    <div style="margin: 16px 0;">
        <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
            <span style="color:#8b949e; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px;">Churn Probability</span>
            <span style="color:{color}; font-weight:700; font-size:1rem;">{pct}%</span>
        </div>
        <div style="background:#21262d; border-radius:8px; height:14px; overflow:hidden;">
            <div style="width:{pct}%; height:100%; background:linear-gradient(90deg, {color}88, {color}); border-radius:8px;
                        transition:width 0.8s ease; box-shadow: 0 0 10px {color}66;"></div>
        </div>
    </div>"""
    st.markdown(bar_html, unsafe_allow_html=True)


def plot_feature_importance_chart(pipe, preprocessor):
    clf = pipe.named_steps['classifier']
    if not hasattr(clf, 'feature_importances_'):
        return None

    feature_names = get_feature_names(preprocessor)
    if feature_names is None:
        return None

    importances = clf.feature_importances_
    n = min(15, len(importances))
    indices = np.argsort(importances)[::-1][:n]

    plt.rcParams.update({
        'figure.facecolor': '#0d1117', 'axes.facecolor': '#161b22',
        'axes.edgecolor': '#30363d', 'axes.labelcolor': '#c9d1d9',
        'text.color': '#c9d1d9', 'xtick.color': '#8b949e', 'ytick.color': '#8b949e',
        'grid.color': '#21262d', 'grid.alpha': 0.5,
    })
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.YlOrRd(np.linspace(0.4, 0.9, n))
    labels = [feature_names[i] if i < len(feature_names) else f'f{i}' for i in indices[::-1]]
    ax.barh(labels, importances[indices[::-1]], color=colors, edgecolor='none')
    ax.set_title('Top Feature Importances', fontsize=14, color='#FFD700', pad=12)
    ax.set_xlabel('Importance Score', fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig


def manual_input_form():
    st.markdown('<div class="section-header">Customer Profile</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox('Gender', ['Male', 'Female'])
        senior = st.selectbox('Senior Citizen', [0, 1], format_func=lambda x: 'Yes' if x else 'No')
        partner = st.selectbox('Partner', ['Yes', 'No'])
        dependents = st.selectbox('Dependents', ['Yes', 'No'])
        tenure = st.number_input('Tenure (months)', 0, 72, 12)
    with c2:
        phone_service = st.selectbox('Phone Service', ['Yes', 'No'])
        multiple_lines = st.selectbox('Multiple Lines', ['Yes', 'No', 'No phone service'])
        internet_service = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
        online_security = st.selectbox('Online Security', ['Yes', 'No', 'No internet service'])
        online_backup = st.selectbox('Online Backup', ['Yes', 'No', 'No internet service'])
    with c3:
        device_protection = st.selectbox('Device Protection', ['Yes', 'No', 'No internet service'])
        tech_support = st.selectbox('Tech Support', ['Yes', 'No', 'No internet service'])
        streaming_tv = st.selectbox('Streaming TV', ['Yes', 'No', 'No internet service'])
        streaming_movies = st.selectbox('Streaming Movies', ['Yes', 'No', 'No internet service'])

    st.markdown('<div class="section-header">Billing & Contract</div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    with b1:
        contract = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
    with b2:
        paperless = st.selectbox('Paperless Billing', ['Yes', 'No'])
        payment = st.selectbox('Payment Method', [
            'Electronic check', 'Mailed check',
            'Bank transfer (automatic)', 'Credit card (automatic)'
        ])
    with b3:
        monthly_charges = st.number_input('Monthly Charges ($)', 0.0, 200.0, 65.0, step=0.5)
        total_charges = st.number_input('Total Charges ($)', 0.0, 10000.0, float(monthly_charges * tenure), step=1.0)

    row = {
        'gender': gender, 'seniorcitizen': senior, 'partner': partner,
        'dependents': dependents, 'tenure': tenure, 'phoneservice': phone_service,
        'multiplelines': multiple_lines, 'internetservice': internet_service,
        'onlinesecurity': online_security, 'onlinebackup': online_backup,
        'deviceprotection': device_protection, 'techsupport': tech_support,
        'streamingtv': streaming_tv, 'streamingmovies': streaming_movies,
        'contract': contract, 'paperlessbilling': paperless,
        'paymentmethod': payment, 'monthlycharges': monthly_charges,
        'totalcharges': total_charges
    }
    return pd.DataFrame([row])


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    bins = [0, 12, 24, 36, 48, 60, 72, np.inf]
    labels = ['0-12', '12-24', '24-36', '36-48', '48-60', '60-72', '72+']
    df['tenure_group'] = pd.cut(df['tenure'], bins=bins, labels=labels, right=False)

    service_cols = [
        'phoneservice', 'multiplelines', 'internetservice',
        'onlinesecurity', 'onlinebackup', 'deviceprotection',
        'techsupport', 'streamingtv', 'streamingmovies'
    ]
    df['total_services'] = df[service_cols].apply(
        lambda r: sum(1 for v in r if v not in ['No', 'No phone service', 'No internet service', 0, '0']),
        axis=1
    )
    df['avg_monthly_value'] = np.where(
        df['tenure'] > 0,
        df['totalcharges'] / df['tenure'],
        df['monthlycharges']
    )
    return df


def render_single_result(pred, prob):
    is_churn = pred[0] == 1
    card_cls = 'result-card-churn' if is_churn else 'result-card-safe'
    verdict_cls = 'result-verdict-churn' if is_churn else 'result-verdict-safe'
    verdict_txt = '⚠ CHURN RISK' if is_churn else '✓ RETAINED'
    badge = '<span class="risk-badge-high">High Risk</span>' if is_churn else '<span class="risk-badge-low">Low Risk</span>'

    st.markdown(f"""
    <div class="{card_cls}">
        <div class="result-label">Prediction Result</div>
        <div class="result-verdict {verdict_cls}">{verdict_txt}</div>
        {badge}
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<br>', unsafe_allow_html=True)
    render_prob_bar(prob[0])


def render_batch_results(df, preds, probs):
    df = df.copy()
    df['churn_probability'] = (probs * 100).round(1)
    df['prediction'] = np.where(preds == 1, '⚠ Churn', '✓ Retain')
    df['risk_level'] = pd.cut(
        probs, bins=[0, 0.3, 0.6, 1.0],
        labels=['🟢 Low', '🟡 Medium', '🔴 High']
    )

    total = len(df)
    churn_count = preds.sum()
    retain_count = total - churn_count
    churn_rate = churn_count / total * 100

    st.markdown('<div class="section-header">Batch Summary</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Total Customers</div><div class="metric-value">{total:,}</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Churn Predicted</div><div class="metric-value" style="color:#f85149">{churn_count:,}</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Retained</div><div class="metric-value" style="color:#3fb950">{retain_count:,}</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Churn Rate</div><div class="metric-value">{churn_rate:.1f}%</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Customer Risk Table</div>', unsafe_allow_html=True)
    display_cols = ['prediction', 'churn_probability', 'risk_level'] + [
        c for c in ['tenure', 'contract', 'monthlycharges', 'internetservice'] if c in df.columns
    ]
    st.dataframe(
        df[[c for c in display_cols if c in df.columns]].sort_values('churn_probability', ascending=False),
        use_container_width=True, height=420
    )

    high_risk = df[df['churn_probability'] >= 60]
    if not high_risk.empty:
        st.markdown(f'<div class="section-header">🔴 High-Risk Customers ({len(high_risk)})</div>', unsafe_allow_html=True)
        st.dataframe(high_risk[[c for c in display_cols if c in high_risk.columns]], use_container_width=True, height=300)


def main():
    model_data, preprocessor = load_artifacts()

    with st.sidebar:
        st.markdown('<div style="text-align:center; padding: 20px 0 10px;">'
                    '<span style="font-size:2rem;">⚡</span>'
                    '<div style="color:#FFD700; font-weight:700; font-size:1.2rem; margin-top:4px;">ChurnGuard AI</div>'
                    '<div style="color:#8b949e; font-size:0.75rem; margin-top:4px;">Powered by ML</div>'
                    '</div>', unsafe_allow_html=True)
        st.markdown('<hr>', unsafe_allow_html=True)

        if model_data:
            st.markdown(f'<div style="background:#161b22; border:1px solid #3fb950; border-radius:10px; padding:12px; text-align:center;">'
                        f'<div style="color:#3fb950; font-size:0.7rem; text-transform:uppercase; letter-spacing:1px;">Model Active</div>'
                        f'<div style="color:#c9d1d9; font-weight:600; font-size:0.9rem; margin-top:4px;">{model_data.get("model_name", "Unknown")}</div>'
                        f'</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="background:#161b22; border:1px solid #f85149; border-radius:10px; padding:12px; text-align:center;">'
                        '<div style="color:#f85149; font-size:0.8rem;">⚠ No model found</div>'
                        '<div style="color:#8b949e; font-size:0.75rem; margin-top:4px;">Run churn_pipeline.py first</div>'
                        '</div>', unsafe_allow_html=True)

        st.markdown('<hr>', unsafe_allow_html=True)
        st.markdown('<div style="color:#8b949e; font-size:0.7rem; text-transform:uppercase; letter-spacing:1px; padding: 8px 0;">About</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#8b949e; font-size:0.8rem; line-height:1.6;">Production-grade customer churn prediction system. Upload data or enter manually to get instant risk scores.</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">⚡ ChurnGuard AI</div>
        <div class="hero-sub">Enterprise Customer Churn Prediction — Powered by Machine Learning</div>
    </div>
    """, unsafe_allow_html=True)

    if not model_data:
        st.error('Model not loaded. Please run `churn_pipeline.py` first to train and save the model.')
        return

    tab1, tab2, tab3 = st.tabs(['  📊  Batch Prediction  ', '  👤  Manual Prediction  ', '  📈  Model Insights  '])

    with tab1:
        st.markdown('<div class="section-header">Upload Customer Dataset</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            'Drop your CSV file here (same format as training data)',
            type=['csv'], label_visibility='collapsed'
        )
        if uploaded:
            try:
                df = pd.read_csv(uploaded)
                df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
                df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')
                df['totalcharges'].fillna(df['totalcharges'].median(), inplace=True)
                if 'churn' in df.columns:
                    df.drop(columns=['churn'], inplace=True)
                if 'customerid' in df.columns:
                    df.drop(columns=['customerid'], inplace=True)
                df = add_engineered_features(df)

                st.markdown(f'<div style="color:#3fb950; font-size:0.9rem; margin-bottom:12px;">✓ Loaded {len(df):,} customer records</div>', unsafe_allow_html=True)

                if st.button('Run Batch Prediction', key='batch_btn'):
                    with st.spinner('Analyzing customers...'):
                        preds, probs = make_prediction(model_data, df)
                    render_batch_results(df, preds, probs)
            except Exception as e:
                st.error(f'Error processing file: {e}')

    with tab2:
        input_df = manual_input_form()
        st.markdown('<br>', unsafe_allow_html=True)

        if st.button('Predict Churn Risk', key='manual_btn'):
            with st.spinner('Analyzing...'):
                enriched = add_engineered_features(input_df)
                try:
                    preds, probs = make_prediction(model_data, enriched)
                    st.markdown('<div class="section-header">Prediction Result</div>', unsafe_allow_html=True)
                    render_single_result(preds, probs)
                except Exception as e:
                    st.error(f'Prediction failed: {e}')

    with tab3:
        st.markdown('<div class="section-header">Feature Importance Analysis</div>', unsafe_allow_html=True)
        pipe = model_data['model']
        fig = plot_feature_importance_chart(pipe, preprocessor if preprocessor else pipe.named_steps['preprocessor'])
        if fig:
            st.pyplot(fig, use_container_width=True)
        else:
            st.info('Feature importance is available for tree-based models (Random Forest, XGBoost). The current best model does not expose feature importances directly.')

        st.markdown('<div class="section-header">Saved EDA Plots</div>', unsafe_allow_html=True)
        plot_files = {
            'Churn Distribution': 'churn_distribution.png',
            'Churn vs Contract': 'churn_vs_contract.png',
            'Monthly Charges': 'churn_vs_monthlycharges.png',
            'Correlation Heatmap': 'correlation_heatmap.png',
            'ROC Curves': 'roc_curves.png',
        }
        cols = st.columns(2)
        for i, (label, fname) in enumerate(plot_files.items()):
            if os.path.exists(fname):
                with cols[i % 2]:
                    st.markdown(f'<div style="color:#FFD700; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">{label}</div>', unsafe_allow_html=True)
                    st.image(fname, use_container_width=True)

    st.markdown('<div class="footer-note">CHURNGUARD AI · PRODUCTION ML SYSTEM · BUILT WITH SCIKIT-LEARN & STREAMLIT</div>', unsafe_allow_html=True)


if __name__ == '__main__':
    main()