import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import io
import random
import statistics
from matplotlib.ticker import MaxNLocator

# ─── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📊 Data Dashboard — Analisis & Eksplorasi",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #01696f, #006494);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
        color: white;
    }
    .metric-card {
        background: #f9f8f5;
        border-left: 5px solid #01696f;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    .section-header {
        background: #e8f4f8;
        border-radius: 8px;
        padding: 10px 16px;
        margin: 16px 0 8px 0;
        font-weight: bold;
        color: #01696f;
    }
    [data-testid="stMetricValue"] { font-size: 1.6rem !important; }
</style>
""", unsafe_allow_html=True)

# ─── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; font-size:2rem;">📊 Dashboard Eksplorasi & Analisis Data</h1>
    <p style="margin:4px 0 0 0; opacity:0.85;">Upload dataset CSV/Excel → lihat statistik, distribusi, korelasi, dan outlier secara otomatis</p>
</div>
""", unsafe_allow_html=True)

# ─── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/data-configuration.png", width=80)
    st.title("⚙️ Pengaturan")
    
    uploaded_file = st.file_uploader(
        "📂 Upload Dataset",
        type=["csv", "xlsx", "xls"],
        help="Format yang didukung: CSV, Excel (.xlsx/.xls)"
    )
    
    st.markdown("---")
    st.markdown("### 🎨 Tampilan")
    color_palette = st.selectbox(
        "Palet Warna Chart",
        ["teal", "viridis", "plasma", "Set2", "husl"],
        index=0
    )
    chart_height = st.slider("Tinggi Chart (px)", 300, 700, 420, 20)
    
    st.markdown("---")
    st.markdown("### 📌 Info")
    st.info("Upload file CSV atau Excel untuk memulai analisis otomatis.")

# ─── LOAD DATA ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    if file.name.endswith(".csv"):
        # Coba berbagai encoding
        for enc in ["utf-8", "latin-1", "cp1252"]:
            try:
                return pd.read_csv(file, encoding=enc)
            except Exception:
                file.seek(0)
    else:
        return pd.read_excel(file)

# ─── HELPER FUNCTIONS ──────────────────────────────────────────────────────────
def get_num_cols(df):
    return df.select_dtypes(include=np.number).columns.tolist()

def get_cat_cols(df):
    return df.select_dtypes(include=["object", "category"]).columns.tolist()

def color_map(palette):
    palettes = {
        "teal":    ["#01696f", "#006494", "#437a22", "#da7101", "#a12c7b"],
        "viridis": ["#440154", "#31688e", "#35b779", "#fde725", "#21918c"],
        "plasma":  ["#0d0887", "#7e03a8", "#cc4778", "#f89540", "#f0f921"],
        "Set2":    ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854"],
        "husl":    ["#f77f00", "#d62728", "#2ca02c", "#1f77b4", "#9467bd"],
    }
    return palettes.get(palette, palettes["teal"])

# ─── MAIN CONTENT ──────────────────────────────────────────────────────────────
if uploaded_file is None:
    # Welcome screen
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px;">
        <img src="https://img.icons8.com/fluency/120/upload-to-cloud.png" />
        <h2 style="color:#01696f;">Silakan Upload Dataset</h2>
        <p style="color:#666; font-size:1.1rem;">
            Dashboard ini akan secara <b>otomatis</b> menampilkan:<br><br>
            🔢 <b>Statistik Deskriptif</b> — mean, median, std, min, max<br>
            📊 <b>Distribusi Data</b> — histogram & boxplot tiap kolom numerik<br>
            🔗 <b>Analisis Korelasi</b> — heatmap korelasi Pearson<br>
            🔍 <b>Deteksi Outlier</b> — metode IQR otomatis<br>
            🏷️ <b>Analisis Kategorikal</b> — bar chart frekuensi kolom teks<br>
            📋 <b>Preview Data</b> — tabel interaktif lengkap
        </p>
    </div>
    """, unsafe_allow_html=True)

else:
    # ── Load ──────────────────────────────────────────────────────────────────
    try:
        df = load_data(uploaded_file)
    except Exception as e:
        st.error(f"❌ Gagal memuat file: {e}")
        st.stop()

    num_cols = get_num_cols(df)
    cat_cols = get_cat_cols(df)
    colors   = color_map(color_palette)

    # ══════════════════════════════════════════════════════════════
    # TAB LAYOUT
    # ══════════════════════════════════════════════════════════════
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋 Overview",
        "📊 Distribusi",
        "🔗 Korelasi",
        "🔍 Outlier",
        "🏷️ Kategorikal",
        "🗂️ Data Lengkap",
    ])

    # ══════════════════════════════════════════
    # TAB 1 — OVERVIEW
    # ══════════════════════════════════════════
    with tab1:
        st.markdown('<div class="section-header">📌 Ringkasan Dataset</div>', unsafe_allow_html=True)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("🗃️ Total Baris",   f"{df.shape[0]:,}")
        c2.metric("📐 Total Kolom",   df.shape[1])
        c3.metric("🔢 Kolom Numerik", len(num_cols))
        c4.metric("🏷️ Kolom Teks",   len(cat_cols))
        c5.metric("❓ Missing Values", int(df.isnull().sum().sum()))

        st.markdown('<div class="section-header">📊 Statistik Deskriptif</div>', unsafe_allow_html=True)
        if num_cols:
            desc = df[num_cols].describe().T
            desc["median"] = df[num_cols].median()
            desc["skewness"] = df[num_cols].skew()
            desc["kurtosis"] = df[num_cols].kurt()
            desc = desc[["count","mean","median","std","min","25%","50%","75%","max","skewness","kurtosis"]]
            desc.columns = ["Count","Mean","Median","Std","Min","Q1","Q2","Q3","Max","Skewness","Kurtosis"]
            st.dataframe(desc.style.format("{:.3f}").background_gradient(cmap="YlGnBu"), use_container_width=True)
        else:
            st.info("Tidak ada kolom numerik pada dataset ini.")

        st.markdown('<div class="section-header">🧩 Tipe Data & Missing Values</div>', unsafe_allow_html=True)
        dtype_df = pd.DataFrame({
            "Kolom":        df.columns,
            "Tipe Data":    df.dtypes.values.astype(str),
            "Non-Null":     df.notnull().sum().values,
            "Null":         df.isnull().sum().values,
            "Null (%)":     (df.isnull().sum().values / len(df) * 100).round(2),
            "Unique Values":df.nunique().values,
        })
        st.dataframe(dtype_df.set_index("Kolom"), use_container_width=True)

    # ══════════════════════════════════════════
    # TAB 2 — DISTRIBUSI
    # ══════════════════════════════════════════
    with tab2:
        if not num_cols:
            st.warning("Tidak ada kolom numerik untuk ditampilkan distribusinya.")
        else:
            st.markdown('<div class="section-header">📊 Histogram & Boxplot Kolom Numerik</div>', unsafe_allow_html=True)

            cols_per_row = st.radio("Jumlah chart per baris:", [1, 2, 3], index=1, horizontal=True)
            selected_cols = st.multiselect(
                "Pilih kolom yang ingin ditampilkan:", num_cols, default=num_cols[:min(6, len(num_cols))]
            )

            if selected_cols:
                rows = -(-len(selected_cols) // cols_per_row)  # ceiling division
                fig, axes = plt.subplots(
                    rows * 2, cols_per_row,
                    figsize=(6 * cols_per_row, chart_height / 100 * rows * 1.5),
                    facecolor="#f7f6f2"
                )
                axes = np.array(axes).reshape(rows * 2, cols_per_row)

                for idx, col in enumerate(selected_cols):
                    r, c = divmod(idx, cols_per_row)
                    color = colors[idx % len(colors)]

                    # Histogram
                    ax_hist = axes[r * 2][c]
                    ax_hist.set_facecolor("#f9f8f5")
                    data_clean = df[col].dropna()
                    ax_hist.hist(data_clean, bins=30, color=color, alpha=0.85, edgecolor="white")
                    ax_hist.axvline(data_clean.mean(),   color="red",    linestyle="--", linewidth=1.2, label=f"Mean: {data_clean.mean():.2f}")
                    ax_hist.axvline(data_clean.median(), color="orange", linestyle="--", linewidth=1.2, label=f"Median: {data_clean.median():.2f}")
                    ax_hist.set_title(f"Histogram: {col}", fontsize=10, fontweight="bold")
                    ax_hist.set_ylabel("Frekuensi", fontsize=8)
                    ax_hist.legend(fontsize=7, framealpha=0)
                    ax_hist.spines["top"].set_visible(False)
                    ax_hist.spines["right"].set_visible(False)

                    # Boxplot
                    ax_box = axes[r * 2 + 1][c]
                    ax_box.set_facecolor("#f9f8f5")
                    bp = ax_box.boxplot(data_clean, vert=False, patch_artist=True,
                                        boxprops=dict(facecolor=color, alpha=0.7),
                                        medianprops=dict(color="red", linewidth=2),
                                        flierprops=dict(marker="o", markerfacecolor=color, markersize=4, alpha=0.5))
                    ax_box.set_title(f"Boxplot: {col}", fontsize=10, fontweight="bold")
                    ax_box.set_xlabel(col, fontsize=8)
                    ax_box.spines["top"].set_visible(False)
                    ax_box.spines["right"].set_visible(False)

                # Sembunyikan axes kosong
                for idx in range(len(selected_cols), rows * cols_per_row):
                    r, c = divmod(idx, cols_per_row)
                    axes[r * 2][c].set_visible(False)
                    axes[r * 2 + 1][c].set_visible(False)

                plt.tight_layout(pad=2.0)
                st.pyplot(fig)
                plt.close()

    # ══════════════════════════════════════════
    # TAB 3 — KORELASI
    # ══════════════════════════════════════════
    with tab3:
        if len(num_cols) < 2:
            st.warning("Minimal 2 kolom numerik diperlukan untuk analisis korelasi.")
        else:
            st.markdown('<div class="section-header">🔗 Heatmap Korelasi Pearson</div>', unsafe_allow_html=True)

            corr_method = st.radio("Metode korelasi:", ["pearson", "spearman", "kendall"], horizontal=True)
            corr_matrix = df[num_cols].corr(method=corr_method)

            fig, ax = plt.subplots(figsize=(max(8, len(num_cols) * 0.9), max(6, len(num_cols) * 0.8)),
                                    facecolor="#f7f6f2")
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
            sns.heatmap(
                corr_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, vmin=-1, vmax=1, linewidths=0.5,
                ax=ax, square=True, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 9}
            )
            ax.set_title(f"Korelasi {corr_method.capitalize()} antar Kolom Numerik",
                          fontsize=13, fontweight="bold", pad=15)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Top korelasi
            st.markdown('<div class="section-header">🏆 Top 10 Pasangan Korelasi Tertinggi</div>', unsafe_allow_html=True)
            corr_pairs = (
                corr_matrix.where(np.tril(np.ones(corr_matrix.shape), k=-1).astype(bool))
                .stack()
                .reset_index()
            )
            corr_pairs.columns = ["Kolom A", "Kolom B", "Korelasi"]
            corr_pairs["|Korelasi|"] = corr_pairs["Korelasi"].abs()
            top_corr = corr_pairs.sort_values("|Korelasi|", ascending=False).head(10)
            st.dataframe(
                top_corr.drop(columns="|Korelasi|").style.format({"Korelasi": "{:.4f}"})
                    .background_gradient(subset=["Korelasi"], cmap="RdYlGn", vmin=-1, vmax=1),
                use_container_width=True
            )

            # Scatter plot dua kolom
            st.markdown('<div class="section-header">🔵 Scatter Plot Dua Kolom</div>', unsafe_allow_html=True)
            sc1, sc2 = st.columns(2)
            with sc1:
                x_col = st.selectbox("Sumbu X:", num_cols, key="scatter_x")
            with sc2:
                y_col = st.selectbox("Sumbu Y:", [c for c in num_cols if c != x_col], key="scatter_y")

            hue_col = st.selectbox("Warna berdasarkan (opsional):", ["—"] + cat_cols, key="scatter_hue")
            fig2, ax2 = plt.subplots(figsize=(9, 5), facecolor="#f7f6f2")
            if hue_col != "—":
                for i, (grp, sub) in enumerate(df.groupby(hue_col)):
                    ax2.scatter(sub[x_col], sub[y_col], label=str(grp),
                                color=colors[i % len(colors)], alpha=0.7, s=40, edgecolors="white", linewidth=0.3)
                ax2.legend(title=hue_col, fontsize=8, framealpha=0.5)
            else:
                ax2.scatter(df[x_col], df[y_col], color=colors[0], alpha=0.65, s=40,
                            edgecolors="white", linewidth=0.3)
            m, b = np.polyfit(df[x_col].fillna(0), df[y_col].fillna(0), 1)
            xs = np.linspace(df[x_col].min(), df[x_col].max(), 100)
            ax2.plot(xs, m * xs + b, color="red", linestyle="--", linewidth=1.5, label="Tren Linear")
            ax2.set_xlabel(x_col, fontsize=10)
            ax2.set_ylabel(y_col, fontsize=10)
            ax2.set_title(f"Scatter Plot: {x_col} vs {y_col}", fontsize=12, fontweight="bold")
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

    # ══════════════════════════════════════════
    # TAB 4 — OUTLIER
    # ══════════════════════════════════════════
    with tab4:
        if not num_cols:
            st.warning("Tidak ada kolom numerik untuk deteksi outlier.")
        else:
            st.markdown('<div class="section-header">🔍 Deteksi Outlier — Metode IQR</div>', unsafe_allow_html=True)
            
            outlier_summary = []
            for col in num_cols:
                q1  = df[col].quantile(0.25)
                q3  = df[col].quantile(0.75)
                iqr = q3 - q1
                lb  = q1 - 1.5 * iqr
                ub  = q3 + 1.5 * iqr
                n_out = ((df[col] < lb) | (df[col] > ub)).sum()
                outlier_summary.append({
                    "Kolom": col,
                    "Q1": round(q1, 3),
                    "Q3": round(q3, 3),
                    "IQR": round(iqr, 3),
                    "Lower Bound": round(lb, 3),
                    "Upper Bound": round(ub, 3),
                    "Jumlah Outlier": n_out,
                    "Outlier (%)": round(n_out / len(df) * 100, 2),
                })
            
            out_df = pd.DataFrame(outlier_summary).set_index("Kolom")
            st.dataframe(
                out_df.style.format("{:.3f}", subset=["Q1","Q3","IQR","Lower Bound","Upper Bound"])
                      .format("{:.2f}", subset=["Outlier (%)"])
                      .background_gradient(subset=["Outlier (%)"], cmap="Reds"),
                use_container_width=True
            )

            # Box plot perbandingan
            st.markdown('<div class="section-header">📦 Boxplot Perbandingan (semua kolom numerik)</div>', unsafe_allow_html=True)
            fig3, ax3 = plt.subplots(figsize=(max(10, len(num_cols) * 1.2), 5), facecolor="#f7f6f2")
            ax3.set_facecolor("#f9f8f5")
            data_to_plot = [df[c].dropna().values for c in num_cols]
            bp = ax3.boxplot(data_to_plot, labels=num_cols, patch_artist=True,
                              medianprops=dict(color="red", linewidth=2),
                              flierprops=dict(marker="o", markersize=3, alpha=0.4))
            for patch, color in zip(bp["boxes"], colors * (len(num_cols) // len(colors) + 1)):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax3.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=9)
            ax3.set_title("Boxplot Semua Kolom Numerik", fontsize=12, fontweight="bold")
            ax3.spines["top"].set_visible(False)
            ax3.spines["right"].set_visible(False)
            ax3.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close()

    # ══════════════════════════════════════════
    # TAB 5 — KATEGORIKAL
    # ══════════════════════════════════════════
    with tab5:
        if not cat_cols:
            st.warning("Tidak ada kolom kategorikal pada dataset ini.")
        else:
            st.markdown('<div class="section-header">🏷️ Distribusi Kolom Kategorikal</div>', unsafe_allow_html=True)

            top_n = st.slider("Tampilkan top-N nilai:", 3, 20, 10)
            n_cat_cols = len(cat_cols)
            cols_cat = min(2, n_cat_cols)
            rows_cat = -(-n_cat_cols // cols_cat)

            fig4, axes4 = plt.subplots(rows_cat, cols_cat,
                                        figsize=(8 * cols_cat, 4.5 * rows_cat),
                                        facecolor="#f7f6f2")
            axes4 = np.array(axes4).flatten()

            for idx, col in enumerate(cat_cols):
                ax = axes4[idx]
                ax.set_facecolor("#f9f8f5")
                vc = df[col].value_counts().head(top_n)
                bars = ax.barh(vc.index.astype(str), vc.values,
                                color=colors[idx % len(colors)], alpha=0.85)
                ax.set_title(f"{col}  (top {top_n})", fontsize=11, fontweight="bold")
                ax.set_xlabel("Frekuensi", fontsize=9)
                for bar, val in zip(bars, vc.values):
                    ax.text(val + vc.values.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                            f"{val:,}", va="center", fontsize=8)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(axis="x", alpha=0.3)

            for idx in range(n_cat_cols, len(axes4)):
                axes4[idx].set_visible(False)

            plt.tight_layout(pad=2.5)
            st.pyplot(fig4)
            plt.close()

    # ══════════════════════════════════════════
    # TAB 6 — DATA LENGKAP
    # ══════════════════════════════════════════
    with tab6:
        st.markdown('<div class="section-header">🗂️ Preview Data Lengkap</div>', unsafe_allow_html=True)

        search_val = st.text_input("🔎 Cari nilai (filter semua kolom):", "")
        if search_val:
            mask = df.astype(str).apply(lambda col: col.str.contains(search_val, case=False, na=False)).any(axis=1)
            filtered = df[mask]
            st.caption(f"Ditemukan {len(filtered):,} baris dari {len(df):,} baris.")
        else:
            filtered = df

        st.dataframe(filtered, use_container_width=True, height=500)

        # Download
        st.markdown("---")
        csv_buf = io.StringIO()
        filtered.to_csv(csv_buf, index=False)
        st.download_button(
            label="⬇️ Download sebagai CSV",
            data=csv_buf.getvalue(),
            file_name="data_filtered.csv",
            mime="text/csv"
        )
