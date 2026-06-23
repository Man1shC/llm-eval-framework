import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="LLM Eval Framework — Manish Cheeti", layout="wide")

# ── Custom CSS — museum/gallery aesthetic ───────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@300;400&display=swap');

    html, body, [class*="css"] {
        background-color: #f5f2ee;
        color: #1a1a1a;
        font-family: 'DM Mono', monospace;
    }

    .stApp {
        background-color: #f5f2ee;
    }

    h1, h2, h3 {
        font-family: 'DM Serif Display', serif;
        color: #1a1a1a;
        font-weight: 400;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    /* Ticket header */
    .ticket-header {
        border: 1px solid #1a1a1a;
        padding: 2rem 2.5rem;
        margin-bottom: 2.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #fff;
    }

    .ticket-label {
        font-size: 0.65rem;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        color: #666;
        margin-bottom: 0.2rem;
    }

    .ticket-value {
        font-size: 0.95rem;
        font-family: 'DM Mono', monospace;
        color: #1a1a1a;
    }

    .ticket-title {
        font-family: 'DM Serif Display', serif;
        font-size: 1.8rem;
        color: #1a1a1a;
        font-style: italic;
    }

    .ticket-tag {
        font-size: 0.65rem;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        border: 1px solid #1a1a1a;
        padding: 0.3rem 0.7rem;
        display: inline-block;
        margin-top: 0.5rem;
    }

    /* Section headers */
    .section-label {
        font-size: 0.65rem;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        color: #999;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid #ddd;
        padding-bottom: 0.4rem;
    }

    /* Metric cards */
    .metric-card {
        border: 1px solid #1a1a1a;
        padding: 1.5rem;
        background: #fff;
        margin-bottom: 1rem;
    }

    .metric-model {
        font-size: 0.65rem;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: #999;
        margin-bottom: 0.5rem;
    }

    .metric-score {
        font-family: 'DM Serif Display', serif;
        font-size: 2.5rem;
        color: #1a1a1a;
        line-height: 1;
    }

    .metric-sub {
        font-size: 0.75rem;
        color: #666;
        margin-top: 0.3rem;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0px;
        border-bottom: 1px solid #1a1a1a;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'DM Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #999;
        border: none;
        padding: 0.5rem 1.2rem;
    }

    .stTabs [aria-selected="true"] {
        color: #1a1a1a !important;
        border-bottom: 2px solid #1a1a1a !important;
        background: transparent !important;
    }

    /* Selectbox and multiselect */
    .stSelectbox label, .stMultiSelect label {
        font-size: 0.65rem;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: #999;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #fff;
        border-right: 1px solid #ddd;
    }

    [data-testid="stSidebar"] .stMarkdown {
        font-size: 0.75rem;
        color: #999;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }

    /* Dataframe */
    .stDataFrame {
        border: 1px solid #ddd;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Ticket Header ────────────────────────────────────────
st.markdown("""
<div class="ticket-header">
    <div>
        <div class="ticket-label">Exhibition</div>
        <div class="ticket-title">LLM Evaluation Framework</div>
        <span class="ticket-tag">Research · 2025</span>
    </div>
    <div style="text-align:right">
        <div class="ticket-label">Author</div>
        <div class="ticket-value">Manish Cheeti</div>
        <div class="ticket-label" style="margin-top:0.8rem">Models Evaluated</div>
        <div class="ticket-value">03</div>
        <div class="ticket-label" style="margin-top:0.8rem">Total Responses</div>
        <div class="ticket-value">060</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Load data ────────────────────────────────────────────
df = pd.read_csv("results_scored.csv")

# ── Sidebar ──────────────────────────────────────────────
st.sidebar.markdown("### Filter")
selected_models = st.sidebar.multiselect(
    "Models",
    options=df["model"].unique(),
    default=df["model"].unique()
)
df_filtered = df[df["model"].isin(selected_models)]

model_labels = {
    "anthropic/claude-haiku-4-5-20251001": "Claude Haiku",
    "groq/llama-3.1-8b-instant": "Llama 3.1 8B",
    "groq/llama-3.3-70b-versatile": "Llama 3.3 70B",
}

# ── Summary metrics ──────────────────────────────────────
st.markdown('<div class="section-label">— Average Scores by Model</div>', unsafe_allow_html=True)
summary = df_filtered.groupby("model")[["llm_judge_score", "keyword_relevance", "word_count", "latency_seconds"]].mean().round(2).reset_index()

cols = st.columns(len(summary))
for i, row in summary.iterrows():
    label = model_labels.get(row["model"], row["model"])
    with cols[i]:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-model">{label}</div>
            <div class="metric-score">{row['llm_judge_score']}<span style="font-size:1rem">/10</span></div>
            <div class="metric-sub">⚡ {row['latency_seconds']}s avg latency</div>
            <div class="metric-sub">📝 {row['word_count']} avg words</div>
            <div class="metric-sub">🔑 {row['keyword_relevance']} keyword relevance</div>
        </div>
        """, unsafe_allow_html=True)

# ── Charts ───────────────────────────────────────────────
st.markdown('<div class="section-label" style="margin-top:2rem">— Metric Comparison</div>', unsafe_allow_html=True)

chart_colors = ["#1a1a1a", "#666666", "#aaaaaa"]

tab1, tab2, tab3, tab4 = st.tabs(["LLM Judge Score", "Keyword Relevance", "Word Count", "Latency"])

def make_chart(y_col, title, y_range=None):
    summary["short_model"] = summary["model"].map(model_labels)
    fig = px.bar(
        summary, x="short_model", y=y_col,
        color="short_model",
        color_discrete_sequence=chart_colors,
        title=title,
        range_y=y_range
    )
    fig.update_layout(
        plot_bgcolor="#ffffff",
        paper_bgcolor="#f5f2ee",
        font_family="DM Mono, monospace",
        font_color="#1a1a1a",
        font_size=12,
        title_font_size=13,
        showlegend=False,
        xaxis=dict(
            showgrid=False,
            title="",
            tickfont=dict(color="#1a1a1a", size=11),
            linecolor="#1a1a1a",
            linewidth=1,
        ),
        yaxis=dict(
            gridcolor="#e0ddd8",
            title="",
            tickfont=dict(color="#1a1a1a", size=11),
            linecolor="#1a1a1a",
            linewidth=1,
        ),
        margin=dict(l=40, r=20, t=40, b=40),
    )
    fig.update_traces(marker_line_width=0)
    return fig

with tab1:
    st.plotly_chart(make_chart("llm_judge_score", "LLM Judge Score (1–10)", [0, 10]), use_container_width=True)
with tab2:
    st.plotly_chart(make_chart("keyword_relevance", "Keyword Relevance (0–1)"), use_container_width=True)
with tab3:
    st.plotly_chart(make_chart("word_count", "Average Word Count"), use_container_width=True)
with tab4:
    st.plotly_chart(make_chart("latency_seconds", "Average Latency (seconds)"), use_container_width=True)

# ── Per question drilldown ───────────────────────────────
st.markdown('<div class="section-label" style="margin-top:2rem">— Per-Question Drilldown</div>', unsafe_allow_html=True)
selected_q = st.selectbox("Select a question", df_filtered["question"].unique())
q_df = df_filtered[df_filtered["question"] == selected_q][["model", "answer", "llm_judge_score", "word_count", "latency_seconds"]].copy()
q_df["model"] = q_df["model"].map(model_labels)
st.dataframe(q_df, use_container_width=True, hide_index=True)

# ── Raw data ─────────────────────────────────────────────
with st.expander("— View Raw Data"):
    st.dataframe(df_filtered, use_container_width=True, hide_index=True)

# ── Footer ───────────────────────────────────────────────
st.markdown("""
<div style="border-top: 1px solid #ddd; margin-top: 3rem; padding-top: 1rem; font-size: 0.65rem; letter-spacing: 0.15em; text-transform: uppercase; color: #999;">
    © 2025 Manish Cheeti · UMD MS Data Science · github.com/Man1shC
</div>
""", unsafe_allow_html=True)