import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

# -----------------------------
# Page config (UI)
# -----------------------------
st.set_page_config(
    page_title="EDA Time Series — COVID-19 Indonesia",
    page_icon="📈",
    layout="wide"
)

st.title("📈 EDA Journal Time Series (COVID-19 Indonesia)")
st.caption("Aplikasi ini menampilkan proses EDA Time Series: Cleaning → Visual → Decompose → Stationarity (ADF).")

# -----------------------------
# Helpers
# -----------------------------
def find_csv_files():
    return sorted(glob.glob("*.csv"))

def detect_date_col(df: pd.DataFrame) -> str:
    candidates = []
    for c in df.columns:
        cl = c.lower()
        if cl in {"date", "tanggal", "datetime", "date_time", "time"} or "date" in cl or "tanggal" in cl:
            candidates.append(c)
    if not candidates:
        return df.columns[0]
    return sorted(candidates, key=len)[0]

def pick_target_col(df: pd.DataFrame, mode: str) -> str | None:
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}
    lower_cols = [c.lower() for c in cols]

    confirmed_keys = ["new cases", "kasus baru", "new_confirmed", "confirmed", "positif", "cases"]
    recovered_keys = ["new recovered", "sembuh", "new_recovered", "recovered"]
    deaths_keys    = ["new deaths", "meninggal", "new_deaths", "deaths", "death"]

    def find_by_keywords(keys):
        hits = []
        for k in keys:
            kk = k.replace(" ", "")
            for c in lower_cols:
                if kk in c.replace(" ", ""):
                    hits.append(lower_map[c])
        # remove duplicates, prioritize shortest
        hits = list(dict.fromkeys(hits))
        hits = sorted(hits, key=lambda x: (len(x), x))
        return hits

    if mode == "confirmed":
        hits = find_by_keywords(confirmed_keys)
    elif mode == "recovered":
        hits = find_by_keywords(recovered_keys)
    elif mode == "deaths":
        hits = find_by_keywords(deaths_keys)
    else:
        hits = (
            find_by_keywords(["new cases", "kasus baru", "new_confirmed", "confirmed"])
            + find_by_keywords(["new recovered", "sembuh", "new_recovered", "recovered"])
            + find_by_keywords(["new deaths", "meninggal", "new_deaths", "deaths"])
        )
        hits = list(dict.fromkeys(hits))

    return hits[0] if hits else None

def prepare_series(df_raw: pd.DataFrame, date_col: str, target_col: str) -> pd.Series:
    df = df_raw.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.set_index(date_col).sort_index()

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

    # aggregate duplicate dates
    if df.index.duplicated().any():
        df = df.groupby(df.index).sum(numeric_only=True)

    # build daily full range and impute
    full_range = pd.date_range(df.index.min(), df.index.max(), freq="D")
    s = df.reindex(full_range)[target_col]

    s = s.interpolate(method="time")
    s = s.fillna(method="ffill").fillna(0)
    s.index.name = "date"
    return s

def plot_series(s: pd.Series, title: str):
    fig = plt.figure(figsize=(12, 4.5))
    plt.plot(s.index, s.values)
    plt.title(title)
    plt.xlabel("Tanggal")
    plt.ylabel("Nilai")
    plt.grid(True)
    plt.tight_layout()
    st.pyplot(fig)

def plot_overlay(daily: pd.Series, resampled: pd.Series, resample_rule: str):
    fig = plt.figure(figsize=(12, 4.5))
    plt.plot(daily.index, daily.values, alpha=0.6, label="Harian")
    plt.plot(resampled.index, resampled.values, linewidth=2.5, label=f"Resample {resample_rule}")
    plt.title("Perbandingan Harian vs Resampled")
    plt.xlabel("Tanggal")
    plt.ylabel("Nilai")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig)

def plot_rolling(ts: pd.Series, window: int):
    roll_mean = ts.rolling(window=window).mean()
    roll_std  = ts.rolling(window=window).std()

    fig = plt.figure(figsize=(12, 4.5))
    plt.plot(ts.index, ts.values, label="Resampled series")
    plt.plot(roll_mean.index, roll_mean.values, label=f"Rolling Mean (window={window})")
    plt.plot(roll_std.index, roll_std.values, label=f"Rolling Std (window={window})")
    plt.title("Rolling Mean & Rolling Std")
    plt.xlabel("Tanggal")
    plt.ylabel("Nilai")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig)

def adf_test(ts: pd.Series):
    res = adfuller(ts.dropna())
    return {
        "adf_stat": res[0],
        "p_value": res[1],
        "crit": res[4],
    }

def decompose(ts: pd.Series, rule: str):
    ts = ts.dropna()

    if rule.upper().startswith("W"):
        period = 52
    elif rule.upper().startswith("M"):
        period = 12
    else:
        period = 7

    d = seasonal_decompose(ts, model="additive", period=period, extrapolate_trend="freq")
    fig = d.plot()
    fig.set_size_inches(12, 7)
    plt.tight_layout()
    st.pyplot(fig)
    return period

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.header("⚙️ Pengaturan")

csv_files = find_csv_files()
if not csv_files:
    st.error("Tidak ada file .csv di folder ini. Pastikan dataset kamu ada di folder proyek.")
    st.stop()

selected_file = st.sidebar.selectbox("Pilih file dataset (CSV)", csv_files)

mode = st.sidebar.selectbox("Pilih variabel (TARGET_MODE)", ["auto", "confirmed", "recovered", "deaths"], index=0)

resample_rule = st.sidebar.selectbox("Resampling", ["D", "W", "M"], index=1)
rolling_window = st.sidebar.slider("Rolling window", min_value=4, max_value=30, value=12)

st.sidebar.divider()
show_table = st.sidebar.checkbox("Tampilkan 20 baris pertama dataset", value=False)

# -----------------------------
# Load data
# -----------------------------
df_raw = pd.read_csv(selected_file)
date_col = detect_date_col(df_raw)
target_col = pick_target_col(df_raw, mode)

if target_col is None:
    st.warning("Kolom target tidak terdeteksi otomatis. Pilih manual di bawah.")
    numeric_cols = [c for c in df_raw.columns if pd.api.types.is_numeric_dtype(df_raw[c]) or c.lower() != date_col.lower()]
    target_col = st.sidebar.selectbox("Pilih kolom target manual", df_raw.columns)

st.success(f"✅ File: {selected_file} | Date col: `{date_col}` | Target col: `{target_col}`")

if show_table:
    st.dataframe(df_raw.head(20), use_container_width=True)

# -----------------------------
# PART 1 — Setup & Cleaning
# -----------------------------
st.subheader("🧼 Part 1 — Setup & Cleaning")

daily = prepare_series(df_raw, date_col, target_col)

c1, c2, c3 = st.columns(3)
c1.metric("Rentang tanggal", f"{daily.index.min().date()} → {daily.index.max().date()}")
c2.metric("Jumlah hari", f"{len(daily):,}")
c3.metric("Missing setelah imputasi", f"{int(pd.isna(daily).sum())}")

with st.expander("Narasi Part 1"):
    st.write(
        "Saya mengonversi kolom tanggal menjadi format `datetime` lalu menjadikannya sebagai index dan mengurutkannya. "
        "Selanjutnya saya memeriksa adanya gap tanggal serta nilai kosong pada variabel target. "
        "Untuk menjaga konsistensi deret waktu harian, saya melakukan imputasi menggunakan interpolasi berbasis waktu "
        "dan forward-fill untuk sisa nilai yang kosong."
    )

# -----------------------------
# PART 2 — Visual Inspection
# -----------------------------
st.subheader("👀 Part 2 — Visual Inspection")

plot_series(daily, f"COVID-19 Indonesia — {target_col} (Harian)")

resampled = daily.resample(resample_rule).mean()
plot_series(resampled, f"COVID-19 Indonesia — {target_col} (Resample: {resample_rule}, mean)")
plot_overlay(daily, resampled, resample_rule)

with st.expander("Narasi Part 2"):
    st.write(
        "Grafik harian terlihat noisy karena fluktuasi pelaporan kasus dari hari ke hari. "
        "Saya melakukan resampling untuk menghaluskan noise sehingga pola gelombang utama lebih mudah diamati. "
        "Pada hasil resampling, terlihat gelombang kenaikan dan penurunan yang menandakan fase outbreak dan fase penurunan kasus."
    )

# -----------------------------
# PART 3 — Decomposing the Pattern
# -----------------------------
st.subheader("🧩 Part 3 — Decomposing the Pattern")

period_used = decompose(resampled, resample_rule)

with st.expander("Narasi Part 3"):
    st.write(
        "Hasil dekomposisi menunjukkan komponen Trend menangkap gelombang besar pandemi (fase naik dan turun). "
        "Komponen Seasonal memperlihatkan pola berulang yang lebih kecil, sedangkan Residual berisi fluktuasi acak "
        "yang tidak dapat dijelaskan oleh tren maupun musiman."
    )
st.caption(f"Period dekomposisi yang dipakai: {period_used}")

# -----------------------------
# PART 4 — Statistical Health Check
# -----------------------------
st.subheader("🩺 Part 4 — Statistical Health Check (Rolling & ADF)")

plot_rolling(resampled.dropna(), rolling_window)

adf = adf_test(resampled.dropna())
st.write("**Hasil ADF Test**")
st.code(
    f"ADF Statistic: {adf['adf_stat']}\n"
    f"p-value: {adf['p_value']}\n"
    f"Critical Values: {adf['crit']}",
    language="text",
)

is_stationary = adf["p_value"] < 0.05
st.info("Kesimpulan: " + ("**STASIONER** (tolak H0) pada α=0.05" if is_stationary else "**TIDAK STASIONER** (gagal tolak H0) pada α=0.05"))

with st.expander("Narasi Part 4"):
    if is_stationary:
        st.write(
            f"Dari rolling mean dan rolling std, nilai rata-rata dan variasi berubah mengikuti fase gelombang kasus. "
            f"Uji ADF menghasilkan p-value = {adf['p_value']:.2e} (< 0.05), sehingga H0 ditolak dan deret waktu dinyatakan stasioner. "
            "Artinya, secara statistik seri pada skala resampling yang dipilih cukup stabil meskipun terdapat lonjakan pada periode tertentu."
        )
    else:
        st.write(
            f"Dari rolling mean dan rolling std, rata-rata bergerak terlihat berubah signifikan. "
            f"Uji ADF menghasilkan p-value = {adf['p_value']:.2e} (≥ 0.05), sehingga deret waktu cenderung tidak stasioner. "
            "Artinya, rata-rata sistem berubah seiring waktu sehingga perlu transformasi/differencing bila ingin pemodelan statistik lanjutan."
        )

st.divider()
st.caption("TA 12 - Inka Aqila N.")
