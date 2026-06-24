# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import io

# ─── PAGE CONFIG ────────────────────────────────────────────────
st.set_page_config(
    page_title="📊 Data Explorer Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────
st.markdown("""
    <style>
    .metric-card {
        background-color: #1e1e2e;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
    }
    </style>
""", unsafe_allow_html=True)

# ─── SIDEBAR ────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://streamlit.io/images/brand/streamlit-logo-secondary-colormark-darktext.png", width=200)
    st.markdown("---")
    st.subheader("📂 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload file CSV atau Excel",
        type=["csv", "xlsx", "xls"],
        help="Mendukung format CSV dan Excel"
    )

    st.markdown("---")
    st.markdown("### ⚙️ Pengaturan")
    show_raw_data = st.checkbox("Tampilkan Raw Data", value=True)
    sample_size = st.slider("Jumlah baris preview", 5, 50, 10)

# ─── LOAD DATA ──────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    return df

# ─── MAIN CONTENT ───────────────────────────────────────────────
st.title("📊 Interactive Data Explorer Dashboard")
st.markdown("Upload dataset Anda dan dapatkan analisis lengkap secara otomatis.")

if uploaded_file is None:
    st.info("👈 Silakan upload file CSV atau Excel dari sidebar untuk memulai.")
    st.markdown("### 🧪 Contoh fitur yang tersedia:")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.success("✅ Overview & Statistik Deskriptif")
        st.success("✅ Deteksi Missing Values")
        st.success("✅ Deteksi Outlier (Z-Score & IQR)")
    with col2:
        st.success("✅ Distribusi Data (Histogram & Box Plot)")
        st.success("✅ Heatmap Korelasi")
        st.success("✅ Scatter Plot Interaktif")
    with col3:
        st.success("✅ Analisis Kolom Kategorikal")
        st.success("✅ Trend & Rolling Mean")
        st.success("✅ Export Laporan CSV")
    st.stop()

# Load dataset
df = load_data(uploaded_file)
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
datetime_cols = df.select_dtypes(include=["datetime"]).columns.tolist()

# ─── TOP METRIC CARDS ───────────────────────────────────────────
st.markdown("---")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("📋 Total Baris", f"{df.shape[0]:,}")
m2.metric("📐 Total Kolom", f"{df.shape[1]}")
m3.metric("🔢 Kolom Numerik", f"{len(numeric_cols)}")
m4.metric("🔤 Kolom Kategorikal", f"{len(cat_cols)}")
m5.metric("❌ Missing Values", f"{df.isnull().sum().sum():,}")
st.markdown("---")

# ─── TABS ───────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📋 Overview",
    "📈 Distribusi",
    "🔗 Korelasi",
    "📊 Kategorikal",
    "🔍 Outlier & Trend",
    "📤 Export"
])

# ══════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════
with tab1:
    st.subheader("🔎 Preview Dataset")
    if show_raw_data:
        st.dataframe(df.head(sample_size), use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("📊 Statistik Deskriptif")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

    with col_b:
        st.subheader("❓ Missing Values")
        missing = df.isnull().sum().reset_index()
        missing.columns = ["Kolom", "Jumlah Missing"]
        missing["Persentase (%)"] = (missing["Jumlah Missing"] / len(df) * 100).round(2)
        missing = missing[missing["Jumlah Missing"] > 0]
        if missing.empty:
            st.success("✅ Tidak ada missing values!")
        else:
            st.dataframe(missing, use_container_width=True)
            fig_miss = px.bar(
                missing, x="Kolom", y="Persentase (%)",
                title="Persentase Missing Values per Kolom",
                color="Persentase (%)", color_continuous_scale="Reds"
            )
            st.plotly_chart(fig_miss, use_container_width=True)

    st.subheader("🧬 Tipe Data Kolom")
    dtype_df = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str).values,
        "Nilai Unik": [df[c].nunique() for c in df.columns],
        "Contoh Nilai": [str(df[c].dropna().iloc[0]) if not df[c].dropna().empty else "N/A" for c in df.columns]
    })
    st.dataframe(dtype_df, use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 2 — DISTRIBUSI
# ══════════════════════════════════════════════════
with tab2:
    st.subheader("📈 Distribusi Kolom Numerik")
    if not numeric_cols:
        st.warning("Tidak ada kolom numerik ditemukan.")
    else:
        col_sel = st.selectbox("Pilih kolom numerik:", numeric_cols, key="dist_col")

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            fig_hist = px.histogram(
                df, x=col_sel, nbins=40,
                title=f"Histogram — {col_sel}",
                marginal="box", color_discrete_sequence=["#636EFA"]
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_d2:
            fig_box = px.box(
                df, y=col_sel,
                title=f"Box Plot — {col_sel}",
                color_discrete_sequence=["#EF553B"]
            )
            st.plotly_chart(fig_box, use_container_width=True)

        # Scatter plot dua variabel
        st.subheader("🔵 Scatter Plot")
        sc1, sc2 = st.columns(2)
        x_col = sc1.selectbox("Pilih kolom X:", numeric_cols, key="sc_x")
        y_col = sc2.selectbox("Pilih kolom Y:", numeric_cols, index=min(1, len(numeric_cols)-1), key="sc_y")
        color_col = st.selectbox("Warnai berdasarkan (opsional):", ["(tidak ada)"] + cat_cols, key="sc_color")

        color_param = None if color_col == "(tidak ada)" else color_col
        fig_sc = px.scatter(
            df, x=x_col, y=y_col, color=color_param,
            title=f"Scatter: {x_col} vs {y_col}",
            opacity=0.7, trendline="ols" if color_param is None else None
        )
        st.plotly_chart(fig_sc, use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 3 — KORELASI
# ══════════════════════════════════════════════════
with tab3:
    st.subheader("🌡️ Heatmap Korelasi")
    if len(numeric_cols) < 2:
        st.warning("Butuh minimal 2 kolom numerik untuk analisis korelasi.")
    else:
        corr_method = st.radio("Metode korelasi:", ["pearson", "spearman", "kendall"], horizontal=True)
        corr_matrix = df[numeric_cols].corr(method=corr_method)

        fig_corr, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(
            corr_matrix, annot=True, fmt=".2f",
            cmap="coolwarm", center=0,
            linewidths=0.5, ax=ax
        )
        ax.set_title(f"Korelasi ({corr_method.capitalize()})", fontsize=14)
        st.pyplot(fig_corr)

        st.subheader("🏆 Top Korelasi Tertinggi")
        corr_pairs = (
            corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            .stack()
            .reset_index()
        )
        corr_pairs.columns = ["Variabel 1", "Variabel 2", "Korelasi"]
        corr_pairs["Korelasi Absolut"] = corr_pairs["Korelasi"].abs()
        corr_pairs = corr_pairs.sort_values("Korelasi Absolut", ascending=False).head(10)
        st.dataframe(corr_pairs[["Variabel 1", "Variabel 2", "Korelasi"]].reset_index(drop=True), use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 4 — KATEGORIKAL
# ══════════════════════════════════════════════════
with tab4:
    st.subheader("📊 Analisis Kolom Kategorikal")
    if not cat_cols:
        st.warning("Tidak ada kolom kategorikal ditemukan.")
    else:
        cat_sel = st.selectbox("Pilih kolom kategorikal:", cat_cols, key="cat_col")
        top_n = st.slider("Tampilkan top N kategori:", 5, 30, 10)

        val_counts = df[cat_sel].value_counts().head(top_n).reset_index()
        val_counts.columns = ["Kategori", "Jumlah"]
        val_counts["Persentase (%)"] = (val_counts["Jumlah"] / len(df) * 100).round(2)

        c1, c2 = st.columns(2)
        with c1:
            fig_bar = px.bar(
                val_counts, x="Kategori", y="Jumlah",
                title=f"Frekuensi — {cat_sel}",
                color="Jumlah", color_continuous_scale="Blues",
                text="Jumlah"
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with c2:
            fig_pie = px.pie(
                val_counts, names="Kategori", values="Jumlah",
                title=f"Proporsi — {cat_sel}",
                hole=0.4
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        st.dataframe(val_counts, use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 5 — OUTLIER & TREND
# ══════════════════════════════════════════════════
with tab5:
    st.subheader("🔍 Deteksi Outlier")
    if not numeric_cols:
        st.warning("Tidak ada kolom numerik.")
    else:
        out_col = st.selectbox("Pilih kolom:", numeric_cols, key="out_col")
        method = st.radio("Metode deteksi:", ["Z-Score (threshold=3)", "IQR"], horizontal=True)

        col_data = df[out_col].dropna()
        if "Z-Score" in method:
            z_scores = np.abs(stats.zscore(col_data))
            outlier_mask = z_scores > 3
            outliers = col_data[outlier_mask]
        else:
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            outlier_mask = (col_data < Q1 - 1.5 * IQR) | (col_data > Q3 + 1.5 * IQR)
            outliers = col_data[outlier_mask]

        oc1, oc2, oc3 = st.columns(3)
        oc1.metric("Total Data", f"{len(col_data):,}")
        oc2.metric("Jumlah Outlier", f"{len(outliers):,}")
        oc3.metric("Persentase Outlier", f"{len(outliers)/len(col_data)*100:.2f}%")

        fig_out = go.Figure()
        fig_out.add_trace(go.Scatter(
            x=col_data.index, y=col_data.values,
            mode="markers", name="Data Normal",
            marker=dict(color="steelblue", size=5)
        ))
        fig_out.add_trace(go.Scatter(
            x=outliers.index, y=outliers.values,
            mode="markers", name="Outlier",
            marker=dict(color="red", size=9, symbol="x")
        ))
        fig_out.update_layout(title=f"Visualisasi Outlier — {out_col}")
        st.plotly_chart(fig_out, use_container_width=True)

        # Rolling Trend
        st.subheader("📉 Analisis Trend (Rolling Mean)")
        window = st.slider("Window Size:", 2, 30, 5)
        rolling_mean = col_data.rolling(window=window).mean()

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(x=col_data.index, y=col_data.values, name="Original", line=dict(color="#636EFA", width=1.5)))
        fig_trend.add_trace(go.Scatter(x=rolling_mean.index, y=rolling_mean.values, name=f"Rolling Mean ({window})", line=dict(color="#FF6361", width=2.5, dash="dash")))
        fig_trend.update_layout(title=f"Trend Analisis — {out_col}")
        st.plotly_chart(fig_trend, use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 6 — EXPORT
# ══════════════════════════════════════════════════
with tab6:
    st.subheader("📤 Export Laporan")

    col_e1, col_e2 = st.columns(2)

    with col_e1:
        st.markdown("#### 📋 Download Dataset (CSV)")
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download CSV",
            data=csv,
            file_name="dataset_cleaned.csv",
            mime="text/csv"
        )

    with col_e2:
        st.markdown("#### 📊 Download Statistik Deskriptif")
        stats_csv = df.describe(include="all").T.to_csv().encode("utf-8")
        st.download_button(
            label="⬇️ Download Statistik",
            data=stats_csv,
            file_name="statistik_deskriptif.csv",
            mime="text/csv"
        )

    st.markdown("---")
    st.subheader("📝 Ringkasan Otomatis Dataset")
    st.markdown(f"""
    | Info | Detail |
    |------|--------|
    | **Nama File** | `{uploaded_file.name}` |
    | **Jumlah Baris** | {df.shape[0]:,} |
    | **Jumlah Kolom** | {df.shape[1]} |
    | **Kolom Numerik** | {len(numeric_cols)} |
    | **Kolom Kategorikal** | {len(cat_cols)} |
    | **Total Missing Values** | {df.isnull().sum().sum():,} |
    | **Duplikat Baris** | {df.duplicated().sum():,} |
    | **Memory Usage** | {df.memory_usage(deep=True).sum() / 1024:.2f} KB |
    """)