"""
AI-Powered Tax Compliance Monitoring System
Streamlit Dashboard — app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import warnings
import PIL.Image

warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Powered Tax Complaince Monitoring System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)




# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark background */
.stApp {
    background: #0a0e1a;
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0d1220 !important;
    border-right: 1px solid #1e2a42;
}
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #111827 0%, #1a2035 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 16px 20px;   /* slightly reduced padding */

    height: 120px;        /* reduce height slightly */

    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;

    gap: 4px;             /* 👈 IMPORTANT: controls spacing between items */

    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(59,130,246,0.15);
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #60a5fa;
    line-height: 1;
}
.metric-label {
    font-size: 0.78rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 6px;
}
.metric-delta {
    font-size: 0.85rem;
    color: #34d399;
    margin-top: 4px;
    font-weight: 500;
}

/* Section headers */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #93c5fd;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* Risk badge */
.risk-critical { color: #f87171; font-weight: 700; }
.risk-high     { color: #fb923c; font-weight: 700; }
.risk-medium   { color: #fbbf24; font-weight: 600; }
.risk-low      { color: #34d399; font-weight: 500; }

/* Hero title */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #a78bfa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    color: #475569;
    font-size: 0.9rem;
    margin-top: 4px;
}

/* Dataframe styling */
[data-testid="stDataFrame"] { border: 1px solid #1e3a5f; border-radius: 8px; }

/* Plotly charts dark */
.js-plotly-plot .plotly .modebar { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ── Data loading (cached) ─────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df  = pd.read_parquet("data/taxpayer_scored.parquet")
    pca = pd.read_parquet("data/pca_sample.parquet")
    fi  = pd.read_csv("data/feature_importance.csv")
    aq  = pd.read_csv("data/audit_queue.csv")
    return df, pca, fi, aq

@st.cache_resource
def load_models():
    meta = joblib.load("models/meta.pkl")
    return meta

# Plotly dark template
DARK = dict(
    plot_bgcolor='#111827',
    paper_bgcolor='rgba(0,0,0,0)',
    font_color='#94a3b8',
    title_font_color='#e2e8f0',
)
COLORS = ['#60a5fa','#a78bfa','#34d399','#fb923c','#f87171','#fbbf24','#38bdf8','#e879f9']

def fmt_money(v):
    if v >= 1e9:  return f"${v/1e9:.2f}B"
    if v >= 1e6:  return f"${v/1e6:.2f}M"
    if v >= 1e3:  return f"${v/1e3:.1f}K"
    return f"${v:.0f}"

def fmt_num(v):
    if v >= 1e6: return f"{v/1e6:.2f}M"
    if v >= 1e3: return f"{v/1e3:.1f}K"
    return f"{v:,.0f}"

# ── Load ──────────────────────────────────────────────────────────────────────
try:
    df, pca_df, fi_df, audit_queue = load_data()
    meta = load_models()
    data_loaded = True
except Exception as e:
    data_loaded = False
    st.error(f"❌ Could not load data: {e}")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p style="font-family:Syne;font-size:1.4rem;font-weight:800;color:#60a5fa;margin-bottom:0">🛡️</p>', unsafe_allow_html=True)
    st.markdown('<p style="color:#475569;font-size:0.78rem;margin-top:2px">Compliance Intelligence Platform</p>', unsafe_allow_html=True)
    st.divider()

    page = st.radio("Navigation", [
        "📊 Executive Dashboard",
        "🤖 AI Risk Scoring",
        "🔍 Anomaly Detection",
        "📋 Audit Queue",
        "🗂️ Cluster Analysis",
        "📈 Feature Insights",
        "🔎 Taxpayer Lookup",
    ], label_visibility="collapsed")

    st.divider()
    st.markdown("**Filters**")

    sel_years = st.multiselect("Filing Year", sorted(df['filing_year'].unique()), default=sorted(df['filing_year'].unique()))
    sel_types = st.multiselect("Taxpayer Type", sorted(df['taxpayer_type'].unique()), default=sorted(df['taxpayer_type'].unique()))
    risk_range = st.slider("ML Risk Score Range", 0.0, 1.0, (0.0, 1.0), 0.01)

    st.divider()
    st.markdown(f"""
    <div style="font-size:0.75rem;color:#334155">
    <b style="color:#60a5fa">Model Performance</b><br>
    RF&nbsp;&nbsp;AUC:&nbsp;<b style="color:#34d399">{meta.get('rf_auc',0):.4f}</b><br>
    XGB AUC:&nbsp;<b style="color:#34d399">{meta.get('xgb_auc',0):.4f}</b><br>
    Ens AUC:&nbsp;<b style="color:#34d399">{meta.get('ens_auc',0):.4f}</b><br>
    Records:&nbsp;<b style="color:#93c5fd">{meta.get('n_records',500000):,}</b>
    </div>
    """, unsafe_allow_html=True)

# ── Apply filters ─────────────────────────────────────────────────────────────
mask = (
    df['filing_year'].isin(sel_years) &
    df['taxpayer_type'].isin(sel_types) &
    df['ml_risk_score'].between(*risk_range)
)
fdf = df[mask].copy()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — Executive Dashboard
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊 Executive Dashboard":
    st.markdown('<div class="hero-title">Executive Compliance Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Real-time intelligence across all taxpayer filings</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # KPI row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpis = [
        (c1, "Total Taxpayers",     fmt_num(len(fdf)),              f"+{len(fdf[fdf['filing_year']==fdf['filing_year'].max()]):,} this year"),
        (c2, "Total Reported Income", fmt_money(fdf['reported_income'].sum()), "Gross filing income"),
        (c3, "Tax Collected",        fmt_money(fdf['tax_paid'].sum()),          "vs liability"),
        (c4, "Tax Gap Identified",   fmt_money(fdf['tax_gap'].sum()),           "Potential losses"),
        (c5, "ML Audit Flags",       fmt_num(fdf['ml_audit_flag'].sum()),       f"{fdf['ml_audit_flag'].mean():.1%} of records"),
        (c6, "Anomalies Detected",   fmt_num(fdf['is_anomaly'].sum()),          f"{fdf['is_anomaly'].mean():.1%} rate"),
    ]
    for col, label, val, delta in kpis:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
                <div class="metric-delta">{delta}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1 — Revenue by Year + Type
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown('<div class="section-header">Revenue & Tax Gap by Year</div>', unsafe_allow_html=True)
        yr_data = fdf.groupby('filing_year').agg(
            reported_income=('reported_income','sum'),
            tax_paid=('tax_paid','sum'),
            tax_gap=('tax_gap','sum')
        ).reset_index()
        fig = go.Figure()
        fig.add_bar(x=yr_data['filing_year'], y=yr_data['reported_income']/1e9, name='Reported Income', marker_color='#60a5fa')
        fig.add_bar(x=yr_data['filing_year'], y=yr_data['tax_paid']/1e9,        name='Tax Paid',       marker_color='#34d399')
        fig.add_bar(x=yr_data['filing_year'], y=yr_data['tax_gap']/1e9,         name='Tax Gap',        marker_color='#f87171')
        fig.update_layout(**DARK, barmode='group', height=280,
                          legend=dict(orientation='h', y=1.1, x=0),
                          yaxis_title='Amount ($B)', xaxis_title='',title='')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Taxpayer Type Distribution</div>', unsafe_allow_html=True)
        tp_data = fdf['taxpayer_type'].value_counts().reset_index()
        fig = px.pie(tp_data, values='count', names='taxpayer_type',
                     color_discrete_sequence=COLORS, hole=0.55)
        fig.update_layout(**DARK, height=280, showlegend=True,
                          legend=dict(orientation='v', font_size=11),title='')
        fig.update_traces(textinfo='percent', textfont_color='white')
        st.plotly_chart(fig, use_container_width=True)


    # Row 2 — Risk distribution + State heatmap
    col3, col4 = st.columns([2, 3])
    with col3:
        st.markdown('<div class="section-header">ML Risk Score Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(fdf.sample(min(50000, len(fdf))), x='ml_risk_score', nbins=60,
                           color_discrete_sequence=['#a78bfa'])
        fig.add_vline(x=0.5, line_dash='dash', line_color='#f87171', annotation_text='Audit Threshold')
        fig.update_layout(**DARK, height=260, xaxis_title='Risk Score', yaxis_title='Count',title='')
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Tax Gap by State (Top 15)</div>', unsafe_allow_html=True)
        st_data = fdf.groupby('state')['tax_gap'].sum().nlargest(15).reset_index()
        fig = px.bar(st_data, x='tax_gap', y='state', orientation='h',
                     color='tax_gap', color_continuous_scale='Blues')
        fig.update_layout(**DARK, height=260, showlegend=False,
                          xaxis_title='Tax Gap ($)', yaxis_title='', coloraxis_showscale=False,title='')
        st.plotly_chart(fig, use_container_width=True)

    # Row 3 — Sector Analysis
    st.markdown('<div class="section-header">Sector Compliance Overview</div>', unsafe_allow_html=True)
    sec_data = fdf.groupby('sector').agg(
        count=('taxpayer_id','count'),
        avg_risk=('ml_risk_score','mean'),
        total_gap=('tax_gap','sum'),
        anomaly_rate=('is_anomaly','mean'),
        audit_rate=('ml_audit_flag','mean')
    ).reset_index().sort_values('avg_risk', ascending=False)

    fig = px.scatter(sec_data, x='avg_risk', y='anomaly_rate',
                     size='total_gap', color='audit_rate',
                     text='sector', size_max=60,
                     color_continuous_scale='RdYlGn_r',
                     labels={'avg_risk':'Avg ML Risk','anomaly_rate':'Anomaly Rate','audit_rate':'Audit Rate'})
    fig.update_traces(textposition='top center', textfont_size=10)
    fig.update_layout(**DARK, height=380, coloraxis_showscale=True,title='')
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — AI Risk Scoring
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖 AI Risk Scoring":
    st.markdown('<div class="hero-title">AI Risk Scoring Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Ensemble ML model predictions (RF 40% + XGBoost 60%)</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    bins = [0, 0.25, 0.5, 0.75, 1.01]
    labels_ = ['Low (0-0.25)', 'Medium (0.25-0.5)', 'High (0.5-0.75)', 'Critical (0.75-1)']
    fdf['risk_band'] = pd.cut(fdf['ml_risk_score'], bins=bins, labels=labels_)
    rb = fdf['risk_band'].value_counts()
    colors_band = ['#34d399','#fbbf24','#fb923c','#f87171']
    for i, (col, label, clr) in enumerate(zip([c1,c2,c3,c4], labels_, colors_band)):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:{clr}">{rb.get(label,0):,}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Risk Score vs Tax Gap</div>', unsafe_allow_html=True)
        sample = fdf.sample(min(20000, len(fdf)), random_state=1)
        fig = px.scatter(sample, x='ml_risk_score', y='tax_gap',
                         color='ml_audit_flag', size='reported_income',
                         color_discrete_map={0:'#60a5fa', 1:'#f87171'},
                         labels={'ml_risk_score':'ML Risk Score','tax_gap':'Tax Gap ($)','ml_audit_flag':'Audit Flag'},
                         opacity=0.5, size_max=12)
        fig.update_layout(**DARK, height=340,title='')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Risk by Taxpayer Type</div>', unsafe_allow_html=True)
        fig = px.box(fdf, x='taxpayer_type', y='ml_risk_score',
                     color='taxpayer_type', color_discrete_sequence=COLORS)
        fig.add_hline(y=0.5, line_dash='dash', line_color='#f87171', annotation_text='Audit Threshold')
        fig.update_layout(**DARK, height=340, showlegend=False, xaxis_title='', yaxis_title='Risk Score',title='')
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Risk Band by Sector</div>', unsafe_allow_html=True)
        sec_risk = fdf.groupby(['sector','risk_band']).size().reset_index(name='count')
        fig = px.bar(sec_risk, x='sector', y='count', color='risk_band',
                     color_discrete_sequence=colors_band, barmode='stack')
        fig.update_layout(**DARK, height=340, xaxis_tickangle=-45, legend=dict(orientation='h',y=1.1),title='')
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Deduction Ratio vs Risk Score</div>', unsafe_allow_html=True)
        sample2 = fdf.sample(min(15000, len(fdf)), random_state=2)
        fig = px.scatter(sample2, x='deduction_to_income_ratio', y='ml_risk_score',
                         color='is_anomaly', color_discrete_map={0:'#60a5fa',1:'#f87171'},
                         opacity=0.4, labels={'deduction_to_income_ratio':'Deduction/Income Ratio'})
        fig.update_layout(**DARK, height=340,title='')
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — Anomaly Detection
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔍 Anomaly Detection":
    st.markdown('<div class="hero-title">Anomaly Detection Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Isolation Forest — detecting financial outliers in real-time</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#f87171">{fdf['is_anomaly'].sum():,}</div>
            <div class="metric-label">Total Anomalies</div>
            <div class="metric-delta">{fdf['is_anomaly'].mean():.1%} of filtered records</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#fb923c">{fmt_money(fdf[fdf['is_anomaly']==1]['tax_gap'].sum())}</div>
            <div class="metric-label">Anomaly Tax Gap</div>
            <div class="metric-delta">Potential revenue recovery</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        avg_anm_risk = fdf[fdf['is_anomaly']==1]['ml_risk_score'].mean()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#fbbf24">{avg_anm_risk:.3f}</div>
            <div class="metric-label">Avg Risk (Anomalies)</div>
            <div class="metric-delta">vs {fdf['ml_risk_score'].mean():.3f} overall</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Anomaly Score Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(fdf.sample(min(50000,len(fdf))), x='anomaly_score',
                           color='is_anomaly', barmode='overlay',
                           color_discrete_map={0:'#60a5fa',1:'#f87171'},
                           nbins=80, opacity=0.7)
        fig.update_layout(**DARK, height=300, xaxis_title='Anomaly Score', yaxis_title='Count',
                          legend=dict(title='Anomaly'),title='')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Anomalies by Sector</div>', unsafe_allow_html=True)
        anm_sec = fdf.groupby('sector').agg(
            total=('is_anomaly','count'), anomalies=('is_anomaly','sum')
        ).reset_index()
        anm_sec['rate'] = anm_sec['anomalies'] / anm_sec['total']
        anm_sec = anm_sec.sort_values('rate', ascending=False)
        fig = px.bar(anm_sec, x='sector', y='rate', color='rate',
                     color_continuous_scale='Reds', text=anm_sec['rate'].apply(lambda x: f"{x:.1%}"))
        fig.update_layout(**DARK, height=300, coloraxis_showscale=False,
                          xaxis_tickangle=-45, yaxis_title='Anomaly Rate',title='')
        fig.update_traces(textposition='outside')
        st.plotly_chart(fig, use_container_width=True)

    # Deduction vs Income anomaly plot
    st.markdown('<div class="section-header">Deduction Anomaly Map — Reported Income vs Deductions</div>', unsafe_allow_html=True)
    sample = fdf.sample(min(30000, len(fdf)), random_state=3)
    fig = px.scatter(sample, x='reported_income', y='deductions',
                     color='is_anomaly', size='anomaly_score',
                     color_discrete_map={0:'#334155',1:'#f87171'},
                     opacity=0.6, log_x=True, log_y=True, size_max=10,
                     labels={'is_anomaly':'Anomaly','reported_income':'Reported Income ($)','deductions':'Deductions ($)'})
    fig.update_layout(**DARK, height=380,title='')
    st.plotly_chart(fig, use_container_width=True)

    # Top anomalies table
    st.markdown('<div class="section-header">Top 20 Anomalous Taxpayers</div>', unsafe_allow_html=True)
    top_anm = fdf[fdf['is_anomaly']==1].nlargest(20, 'anomaly_score')[
        ['taxpayer_id','taxpayer_type','sector','state','reported_income',
         'deductions','tax_gap','anomaly_score','ml_risk_score']
    ].copy()
    top_anm['reported_income'] = top_anm['reported_income'].apply(lambda x: f"${x:,.0f}")
    top_anm['deductions']      = top_anm['deductions'].apply(lambda x: f"${x:,.0f}")
    top_anm['tax_gap']         = top_anm['tax_gap'].apply(lambda x: f"${x:,.0f}")
    top_anm['anomaly_score']   = top_anm['anomaly_score'].round(4)
    top_anm['ml_risk_score']   = top_anm['ml_risk_score'].round(4)
    st.dataframe(top_anm, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — Audit Queue
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📋 Audit Queue":
    st.markdown('<div class="hero-title">Audit Queue Management</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">AI-prioritised investigation list ranked by risk & recovery potential</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    aq = fdf[fdf['ml_audit_flag']==1].sort_values('ml_risk_score', ascending=False)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{len(aq):,}</div>
            <div class="metric-label">Cases in Queue</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#34d399">{fmt_money(aq['potential_recovery'].sum())}</div>
            <div class="metric-label">Potential Recovery</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#fb923c">{aq['ml_risk_score'].mean():.3f}</div>
            <div class="metric-label">Avg Risk Score</div></div>""", unsafe_allow_html=True)
    with c4:
        critical = (aq['ml_risk_score'] >= 0.75).sum()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#f87171">{critical:,}</div>
            <div class="metric-label">Critical Cases</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Queue by Taxpayer Type</div>', unsafe_allow_html=True)
        tp_aq = aq.groupby('taxpayer_type').agg(
            count=('taxpayer_id','count'),
            recovery=('potential_recovery','sum')
        ).reset_index().sort_values('recovery', ascending=False)
        fig = px.bar(tp_aq, x='taxpayer_type', y='recovery',
                     color='count', color_continuous_scale='Blues',
                     text=tp_aq['recovery'].apply(fmt_money))
        fig.update_layout(**DARK, height=300, xaxis_title='', yaxis_title='Potential Recovery ($)',
                          coloraxis_showscale=False,title='')
        fig.update_traces(textposition='outside')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Risk Score vs Recovery Potential</div>', unsafe_allow_html=True)
        sample_aq = aq.sample(min(10000, len(aq)), random_state=4)
        fig = px.scatter(sample_aq, x='ml_risk_score', y='potential_recovery',
                         color='taxpayer_type', size='tax_gap',
                         color_discrete_sequence=COLORS, opacity=0.6, size_max=15)
        fig.update_layout(**DARK, height=300, xaxis_title='ML Risk Score', yaxis_title='Potential Recovery ($)',title='')
        st.plotly_chart(fig, use_container_width=True)

    # Priority filters
    st.markdown('<div class="section-header">🔎 Filtered Audit Queue</div>', unsafe_allow_html=True)
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        min_risk = st.slider("Min Risk Score", 0.5, 1.0, 0.5, 0.01, key="aq_risk")
    with col_f2:
        show_types = st.multiselect("Taxpayer Types", sorted(aq['taxpayer_type'].unique()),
                                    default=sorted(aq['taxpayer_type'].unique()), key="aq_types")
    with col_f3:
        sort_col = st.selectbox("Sort By", ['ml_risk_score','potential_recovery','tax_gap','anomaly_score'])

    display_aq = aq[aq['ml_risk_score'] >= min_risk]
    if show_types:
        display_aq = display_aq[display_aq['taxpayer_type'].isin(show_types)]
    display_aq = display_aq.sort_values(sort_col, ascending=False).head(500)

    show_cols = ['taxpayer_id','taxpayer_type','sector','state',
                 'reported_income','tax_gap','ml_risk_score',
                 'anomaly_score','is_anomaly','potential_recovery',
                 'cluster_label','prior_audits']
    fmt_aq = display_aq[show_cols].copy()
    for col_ in ['reported_income','tax_gap','potential_recovery']:
        fmt_aq[col_] = fmt_aq[col_].apply(lambda x: f"${x:,.0f}")
    for col_ in ['ml_risk_score','anomaly_score']:
        fmt_aq[col_] = fmt_aq[col_].round(4)

    st.dataframe(fmt_aq, use_container_width=True, hide_index=True, height=400)
    st.caption(f"Showing {len(fmt_aq):,} cases")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — Cluster Analysis
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🗂️ Cluster Analysis":
    st.markdown('<div class="hero-title">Taxpayer Segmentation</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">K-Means clustering (k=5) with PCA 2-D projection</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    cluster_labels = {0:'Low Risk Standard',1:'High Income Complex',2:'Foreign Activity',3:'High Deduction Risk',4:'Prior Offenders'}
    cluster_colors = {0:'#60a5fa',1:'#a78bfa',2:'#34d399',3:'#fb923c',4:'#f87171'}

    # Cluster KPIs
    cl_stats = fdf.groupby('cluster').agg(
        count=('taxpayer_id','count'),
        avg_income=('reported_income','mean'),
        avg_risk=('ml_risk_score','mean'),
        audit_rate=('ml_audit_flag','mean'),
        anomaly_rate=('is_anomaly','mean'),
        avg_gap=('tax_gap','mean')
    ).reset_index()
    cl_stats['label'] = cl_stats['cluster'].map(cluster_labels)

    cols = st.columns(5)
    for i, row in cl_stats.iterrows():
        with cols[i]:
            c = cluster_colors.get(row['cluster'],'#60a5fa')
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:0.7rem;color:{c};font-weight:700;text-transform:uppercase;letter-spacing:0.08em">{row['label']}</div>
                <div class="metric-value" style="color:{c};font-size:1.5rem;margin-top:6px">{row['count']:,}</div>
                <div class="metric-label">Taxpayers</div>
                <div class="metric-delta">Risk: {row['avg_risk']:.3f}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown('<div class="section-header">PCA 2-D Cluster Projection</div>', unsafe_allow_html=True)
        pca_df['cluster_label'] = pca_df['cluster'].map(cluster_labels)
        fig = px.scatter(pca_df, x='pca_x', y='pca_y',
                         color='cluster_label',
                         color_discrete_sequence=list(cluster_colors.values()),
                         opacity=0.4, size_max=4,
                         labels={'pca_x':'PC1','pca_y':'PC2','cluster_label':'Segment'})
        fig.update_traces(marker_size=3)
        fig.update_layout(**DARK, height=420, legend=dict(orientation='h', y=-0.15, font_size=10),title='')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Cluster Risk Profiles</div>', unsafe_allow_html=True)
        radar_cats = ['Avg Risk','Audit Rate','Anomaly Rate','Income (norm)','Tax Gap (norm)']
        fig = go.Figure()
        max_income = cl_stats['avg_income'].max()
        max_gap    = cl_stats['avg_gap'].max()
        for _, row in cl_stats.iterrows():
            vals = [row['avg_risk'], row['audit_rate'], row['anomaly_rate'],
                    row['avg_income']/max_income, row['avg_gap']/max_gap]
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=radar_cats + [radar_cats[0]],
                name=row['label'],
                line_color=cluster_colors.get(row['cluster'],'#60a5fa'),
                fill='toself', opacity=0.3
            ))
        fig.update_layout(**DARK, height=420,
                          polar=dict(bgcolor='#111827',
                                     radialaxis=dict(color='#334155', gridcolor='#1e3a5f'),
                                     angularaxis=dict(color='#64748b', gridcolor='#1e3a5f')),
                          legend=dict(orientation='v', font_size=10),title='')
        st.plotly_chart(fig, use_container_width=True)

    # Cluster detail table
    st.markdown('<div class="section-header">Cluster Summary Statistics</div>', unsafe_allow_html=True)
    display_cl = cl_stats.copy()
    display_cl['avg_income'] = display_cl['avg_income'].apply(fmt_money)
    display_cl['avg_gap']    = display_cl['avg_gap'].apply(fmt_money)
    display_cl['audit_rate'] = display_cl['audit_rate'].apply(lambda x: f"{x:.1%}")
    display_cl['anomaly_rate'] = display_cl['anomaly_rate'].apply(lambda x: f"{x:.1%}")
    display_cl['avg_risk']   = display_cl['avg_risk'].round(4)
    display_cl = display_cl.rename(columns={'label':'Segment','count':'Taxpayers',
                                             'avg_income':'Avg Income','avg_risk':'Avg Risk',
                                             'audit_rate':'Audit Rate','anomaly_rate':'Anomaly Rate','avg_gap':'Avg Tax Gap'})
    st.dataframe(display_cl[['cluster','Segment','Taxpayers','Avg Income','Avg Risk','Audit Rate','Anomaly Rate','Avg Tax Gap']],
                 use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6 — Feature Insights
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Feature Insights":
    st.markdown('<div class="hero-title">Model Feature Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Understanding what drives audit risk predictions</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Top 15 Features — Random Forest</div>', unsafe_allow_html=True)
        top_rf = fi_df.nlargest(15, 'rf_importance')
        fig = px.bar(top_rf, x='rf_importance', y='feature', orientation='h',
                     color='rf_importance', color_continuous_scale='Blues')
        fig.update_layout(**DARK, height=420, coloraxis_showscale=False,
                          xaxis_title='Importance', yaxis_title='',title='')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Top 15 Features — XGBoost</div>', unsafe_allow_html=True)
        top_xgb = fi_df.nlargest(15, 'xgb_importance')
        fig = px.bar(top_xgb, x='xgb_importance', y='feature', orientation='h',
                     color='xgb_importance', color_continuous_scale='Purples')
        fig.update_layout(**DARK, height=420, coloraxis_showscale=False,
                          xaxis_title='Importance', yaxis_title='',title='')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-header">RF vs XGBoost Feature Importance Comparison</div>', unsafe_allow_html=True)
    top15 = fi_df.nlargest(15, 'avg_importance')
    fig = go.Figure()
    fig.add_bar(y=top15['feature'], x=top15['rf_importance'], name='Random Forest',
                orientation='h', marker_color='#60a5fa')
    fig.add_bar(y=top15['feature'], x=top15['xgb_importance'], name='XGBoost',
                orientation='h', marker_color='#a78bfa')
    fig.update_layout(**DARK, barmode='group', height=480,
                      xaxis_title='Importance', yaxis_title='',
                      legend=dict(orientation='h', y=1.05),title='')
    st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.markdown('<div class="section-header">Feature Correlations with Risk Score</div>', unsafe_allow_html=True)
    num_cols = ['reported_income','deductions','tax_gap','effective_tax_rate',
                'deduction_to_income_ratio','income_variance','prior_audits',
                'prior_penalties','late_filing','has_foreign_transactions',
                'foreign_transaction_amount','ml_risk_score','anomaly_score']
    corr = fdf[num_cols].sample(min(50000,len(fdf))).corr()[['ml_risk_score']].drop('ml_risk_score').sort_values('ml_risk_score')
    fig = px.bar(corr.reset_index(), x='ml_risk_score', y='index', orientation='h',
                 color='ml_risk_score', color_continuous_scale='RdBu',
                 color_continuous_midpoint=0)
    fig.update_layout(**DARK, height=380, xaxis_title='Correlation with ML Risk Score',
                      yaxis_title='', coloraxis_showscale=False,title='')
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 7 — Taxpayer Lookup
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔎 Taxpayer Lookup":
    st.markdown('<div class="hero-title">Taxpayer Lookup</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Individual record deep-dive</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    search = st.text_input("🔍 Search Taxpayer ID (e.g., TXP00000001)", "")

    if search:
        rec = df[df['taxpayer_id'].str.upper() == search.upper()]
        if len(rec) == 0:
            # Try random high-risk
            st.warning("ID not found. Showing a random high-risk taxpayer.")
            rec = df[df['ml_risk_score'] > 0.8].sample(1, random_state=42)
    else:
        st.info("💡 Enter a Taxpayer ID above, or click below to load a random high-risk case.")
        if st.button("🎲 Load Random High-Risk Case"):
            rec = df[df['ml_risk_score'] > 0.8].sample(1)
        else:
            rec = None

    if rec is not None and len(rec) > 0:
        r = rec.iloc[0]
        risk = r['ml_risk_score']
        risk_color = '#f87171' if risk > 0.75 else '#fb923c' if risk > 0.5 else '#fbbf24' if risk > 0.25 else '#34d399'
        risk_label = 'CRITICAL' if risk > 0.75 else 'HIGH' if risk > 0.5 else 'MEDIUM' if risk > 0.25 else 'LOW'

        st.markdown(f"""
        <div class="metric-card" style="text-align:left;margin-bottom:16px">
            <span style="font-family:Syne;font-size:1.4rem;font-weight:800;color:#e2e8f0">{r['taxpayer_id']}</span>
            &nbsp;&nbsp;
            <span style="background:{risk_color}22;color:{risk_color};padding:4px 12px;border-radius:20px;font-weight:700;font-size:0.85rem">{risk_label} RISK</span>
            &nbsp;
            <span style="color:#64748b;font-size:0.85rem">{r['taxpayer_type']} · {r['sector']} · {r['state']}</span>
        </div>""", unsafe_allow_html=True)

        c1, c2, c3, c4, c5 = st.columns(5)
        metrics = [
            (c1, "ML Risk Score",   f"{risk:.4f}",                risk_color),
            (c2, "Reported Income", fmt_money(r['reported_income']), '#60a5fa'),
            (c3, "Tax Gap",         fmt_money(r['tax_gap']),        '#fb923c'),
            (c4, "Anomaly Score",   f"{r['anomaly_score']:.4f}",   '#a78bfa'),
            (c5, "Deduction Ratio", f"{r['deduction_to_income_ratio']:.3f}", '#34d399'),
        ]
        for col_, label, val, clr in metrics:
            with col_:
                st.markdown(f"""<div class="metric-card">
                    <div class="metric-value" style="color:{clr};font-size:1.5rem">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown('<div class="section-header">Financial Details</div>', unsafe_allow_html=True)
            details = {
                'Reported Income': fmt_money(r['reported_income']),
                'Actual Income (est.)': fmt_money(r['actual_income']),
                'Deductions': fmt_money(r['deductions']),
                'Taxable Income': fmt_money(r['taxable_income']),
                'Tax Liability': fmt_money(r['tax_liability']),
                'Tax Paid': fmt_money(r['tax_paid']),
                'Tax Gap': fmt_money(r['tax_gap']),
                'Effective Tax Rate': f"{r['effective_tax_rate']:.2%}",
                'Foreign Transactions': 'Yes' if r['has_foreign_transactions'] else 'No',
                'Foreign Amount': fmt_money(r['foreign_transaction_amount']),
                'Business Expenses': fmt_money(r['business_expenses']),
            }
            st.dataframe(pd.DataFrame(details.items(), columns=['Field','Value']),
                         use_container_width=True, hide_index=True, height=360)

        with col_b:
            st.markdown('<div class="section-header">Compliance Profile</div>', unsafe_allow_html=True)
            compliance = {
                'Filing Year': r['filing_year'],
                'Late Filing': 'Yes' if r['late_filing'] else 'No',
                'Amended Returns': r['amended_returns'],
                'Prior Audits': r['prior_audits'],
                'Prior Penalties': r['prior_penalties'],
                'Cluster': r.get('cluster_label','—'),
                'Is Anomaly': '🚨 Yes' if r['is_anomaly'] else '✅ No',
                'ML Audit Flag': '🚩 Flagged' if r['ml_audit_flag'] else '✅ Clear',
                'Potential Recovery': fmt_money(r['potential_recovery']),
            }
            st.dataframe(pd.DataFrame(compliance.items(), columns=['Field','Value']),
                         use_container_width=True, hide_index=True, height=280)

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk * 100,
                number={'suffix': '%', 'font': {'color': risk_color, 'size': 36}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': '#334155'},
                    'bar': {'color': risk_color},
                    'bgcolor': '#1e293b',
                    'steps': [
                        {'range': [0, 25],   'color': '#052e16'},
                        {'range': [25, 50],  'color': '#1c1917'},
                        {'range': [50, 75],  'color': '#431407'},
                        {'range': [75, 100], 'color': '#450a0a'},
                    ],
                    'threshold': {'line': {'color': 'white', 'width': 2}, 'value': 50}
                }
            ))
            fig.update_layout(**DARK, height=220, margin=dict(l=20,r=20,t=20,b=10),title='')
            st.plotly_chart(fig, use_container_width=True)
