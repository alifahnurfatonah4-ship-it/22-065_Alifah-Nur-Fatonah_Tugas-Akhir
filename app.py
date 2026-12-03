import io
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

st.set_page_config(
    page_title="Peramalan Pengunjung Pantai Ria Kenjeran - Random Forest",
    page_icon="🌊",
    layout="wide"
)

BULAN_MAP = {
    "Januari": 1, "Februari": 2, "Maret": 3, "April": 4,
    "Mei": 5, "Juni": 6, "Juli": 7, "Agustus": 8,
    "September": 9, "Oktober": 10, "November": 11, "Desember": 12
}
FITUR = ["tahun", "bulan_num", "wisnus"]
TARGET = "total_pengunjung"

KANDIDAT_FILE = [
    "Data_Pantai_Ria_Kenjeran.xlsx",
    "Data_Pantai_Ria_Kenjeran (3).xlsx",
    "Data_Pantai_Ria_Kenjeran_Selaras.xlsx",
    "Data_Pantai_Ria_Kenjeran_Selaras_2.xlsx",
]


def kategori_mape(mape_val: float) -> str:
    if mape_val < 10:
        return "Level A (Sangat Akurat)"
    elif mape_val < 20:
        return "Level B (Baik)"
    elif mape_val < 50:
        return "Level C (Layak)"
    return "Level D (Buruk)"


def siapkan_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    col_bulan = "Bulan" if "Bulan" in df.columns else "nama_bulan"
    df["Bulan"] = df[col_bulan].astype(str).str.strip()
    df["bulan_num"] = df["Bulan"].map(BULAN_MAP)
    df["tahun"] = pd.to_numeric(df["tahun"], errors="coerce")
    df["wisman"] = pd.to_numeric(df.get("wisman", 0), errors="coerce").fillna(0)
    df["wisnus"] = pd.to_numeric(df["wisnus"], errors="coerce").fillna(0)

    if TARGET in df.columns:
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    else:
        df[TARGET] = df["wisman"] + df["wisnus"]

    df = df.dropna(subset=["tahun", "bulan_num"]).reset_index(drop=True)
    df["tahun"] = df["tahun"].astype(int)
    df["bulan_num"] = df["bulan_num"].astype(int)
    return df


@st.cache_data
def muat_data_bawaan() -> pd.DataFrame | None:
    for path in KANDIDAT_FILE:
        if os.path.exists(path):
            xls = pd.ExcelFile(path)
            sheet = "Pantai Ria Kenjeran" if "Pantai Ria Kenjeran" in xls.sheet_names else xls.sheet_names[0]
            raw = pd.read_excel(xls, sheet_name=sheet)
            return siapkan_dataframe(raw)
    return None


@st.cache_resource
def latih_pipeline(data_input: pd.DataFrame, nama_skenario: str, rasio_latih: float = 0.8, n_splits_cv: int = 4):
    data = data_input.copy().reset_index(drop=True)

    # 1. Split kronologis di awal (mencegah data leakage)
    idx_split = int(len(data) * rasio_latih)
    train_df = data.iloc[:idx_split].copy()
    test_df = data.iloc[idx_split:].copy()

    # 2. Imputasi median berbasis data latih
    for col in FITUR + [TARGET]:
        if train_df[col].isna().any():
            med = train_df[col].median()
            train_df[col] = train_df[col].fillna(med)
            test_df[col] = test_df[col].fillna(med)

    # 3. Winsorization berbasis IQR (fit hanya pada data latih)
    q1 = train_df[TARGET].quantile(0.25)
    q3 = train_df[TARGET].quantile(0.75)
    iqr = q3 - q1
    batas_bawah = q1 - 1.5 * iqr
    batas_atas = q3 + 1.5 * iqr

    train_df["y_winsorized"] = train_df[TARGET].clip(lower=batas_bawah, upper=batas_atas)
    test_df["y_winsorized"] = test_df[TARGET].clip(lower=batas_bawah, upper=batas_atas)

    # 4. Normalisasi Min-Max (fit hanya pada data latih)
    scaler_X = MinMaxScaler()
    X_train_norm = scaler_X.fit_transform(train_df[FITUR])
    X_test_norm = scaler_X.transform(test_df[FITUR])

    scaler_y = MinMaxScaler()
    y_train_norm = scaler_y.fit_transform(train_df[["y_winsorized"]]).ravel()

    # 5. GridSearchCV + TimeSeriesSplit
    param_grid = {
        "n_estimators": [20, 50, 100],
        "max_depth": [3, 5, 8],
        "min_samples_split": [2, 4, 6],
        "min_samples_leaf": [1, 2, 3],
    }

    tscv = TimeSeriesSplit(n_splits=n_splits_cv)
    rf = RandomForestRegressor(random_state=42)

    grid = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=tscv,
        scoring="neg_mean_absolute_percentage_error",
        n_jobs=1,
    )
    grid.fit(X_train_norm, y_train_norm)
    best_model = grid.best_estimator_

    # 6. Evaluasi murni pada data uji
    y_pred_norm = best_model.predict(X_test_norm)
    y_pred = scaler_y.inverse_transform(y_pred_norm.reshape(-1, 1)).ravel()
    y_aktual = test_df["y_winsorized"].values

    mae = mean_absolute_error(y_aktual, y_pred)
    rmse = root_mean_squared_error(y_aktual, y_pred)
    mape = float(
        np.mean(np.abs((y_aktual - y_pred) / np.where(y_aktual == 0, 1, y_aktual))) * 100
    )
    kat = kategori_mape(mape)

    tabel_uji = test_df[["tahun", "Bulan", "wisnus", "y_winsorized"]].copy()
    tabel_uji["Prediksi_RF"] = np.round(y_pred, 2)
    tabel_uji["Selisih_Absolut"] = np.round(np.abs(y_aktual - y_pred), 2)
    tabel_uji["APE_%"] = np.round(
        np.abs((y_aktual - y_pred) / np.where(y_aktual == 0, 1, y_aktual)) * 100, 2
    )

    ringkasan = {
        "Skenario": nama_skenario,
        "Data_Latih": len(train_df),
        "Data_Uji": len(test_df),
        "Q1": round(float(q1), 2),
        "Q3": round(float(q3), 2),
        "IQR": round(float(iqr), 2),
        "Batas_Bawah": round(float(batas_bawah), 2),
        "Batas_Atas": round(float(batas_atas), 2),
        "Best_Params": str(grid.best_params_),
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "MAPE_%": round(float(mape), 2),
        "Akurasi_%": round(float(100 - mape), 2),
        "Kategori_MAPE": kat,
    }

    artefak_joblib = {
        "nama_skenario": nama_skenario,
        "fitur": FITUR,
        "model": best_model,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "batas_bawah": float(batas_bawah),
        "batas_atas": float(batas_atas),
        "best_params": grid.best_params_,
    }

    return {
        "model": best_model,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "ringkasan": ringkasan,
        "tabel_uji": tabel_uji,
        "artefak_joblib": artefak_joblib,
    }


st.title("🌊 Sistem Peramalan Jumlah Pengunjung Pantai Ria Kenjeran")
st.caption("Implementasi Random Forest Regressor dengan Winsorization (IQR), Min-Max Normalization, dan GridSearchCV (TimeSeriesSplit)")

df_default = muat_data_bawaan()
uploaded_dataset = st.sidebar.file_uploader("Upload Dataset Excel/CSV (Opsional)", type=["xlsx", "csv"])

if uploaded_dataset is not None:
    if uploaded_dataset.name.endswith(".csv"):
        df_utama = siapkan_dataframe(pd.read_csv(uploaded_dataset))
    else:
        xls_up = pd.ExcelFile(uploaded_dataset)
        sh = "Pantai Ria Kenjeran" if "Pantai Ria Kenjeran" in xls_up.sheet_names else xls_up.sheet_names[0]
        df_utama = siapkan_dataframe(pd.read_excel(xls_up, sheet_name=sh))
elif df_default is not None:
    df_utama = df_default
else:
    st.error("File dataset tidak ditemukan. Silakan upload file Excel/CSV dataset melalui sidebar.")
    st.stop()

pilihan_skenario = st.sidebar.selectbox(
    "Pilih Skenario Model",
    ["Skenario Data 1 (2020–2025)", "Skenario Data 2 (2023–2025)"]
)

with st.spinner("Melatih model Random Forest sesuai skenario..."):
    if "2020–2025" in pilihan_skenario:
        aktif_res = latih_pipeline(df_utama, "Skenario Data 1 (2020–2025)", rasio_latih=0.8, n_splits_cv=4)
    else:
        df_aktif = df_utama[df_utama["tahun"] >= 2023].copy()
        aktif_res = latih_pipeline(df_aktif, "Skenario Data 2 (2023–2025)", rasio_latih=0.8, n_splits_cv=3)
r = aktif_res["ringkasan"]

# Tombol download model .joblib di sidebar
buf_model = io.BytesIO()
joblib.dump(aktif_res["artefak_joblib"], buf_model)
buf_model.seek(0)
nama_file_model = "model_rf_skenario_1.joblib" if "2020–2025" in pilihan_skenario else "model_rf_skenario_2.joblib"
st.sidebar.download_button(
    label=f"💾 Download Model ({nama_file_model})",
    data=buf_model,
    file_name=nama_file_model,
    mime="application/octet-stream"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("MAE", f"{r['MAE']:,.2f}")
c2.metric("RMSE", f"{r['RMSE']:,.2f}")
c3.metric("MAPE", f"{r['MAPE_%']:.2f}%")
c4.metric("Akurasi", f"{r['Akurasi_%']:.2f}%")
st.info(
    f"**Skenario Aktif:** {r['Skenario']} | **Latih : Uji:** {r['Data_Latih']} : {r['Data_Uji']} | "
    f"**Batas Winsorized (Train):** [{r['Batas_Bawah']:,.2f}, {r['Batas_Atas']:,.2f}] | "
    f"**Kategori:** {r['Kategori_MAPE']} | **Best Params:** `{r['Best_Params']}`"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Evaluasi Data Uji",
    "🔮 Prediksi Manual (Satuan)",
    "📁 Prediksi Batch (File)",
    "📑 Perbandingan 2 Skenario",
    "🧮 Simulasi Manual"
])

with tab1:
    st.subheader(f"Rincian Data Uji — {r['Skenario']}")
    st.dataframe(aktif_res["tabel_uji"], use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    periode_label = aktif_res["tabel_uji"]["tahun"].astype(str) + "-" + aktif_res["tabel_uji"]["Bulan"].str[:3]
    ax.plot(periode_label, aktif_res["tabel_uji"]["y_winsorized"], marker="o", label="Aktual (Winsorized)")
    ax.plot(periode_label, aktif_res["tabel_uji"]["Prediksi_RF"], marker="s", label="Prediksi Random Forest")
    ax.set_title(f"Perbandingan Nilai Aktual vs Prediksi ({r['Skenario']})")
    ax.set_xlabel("Periode Uji")
    ax.set_ylabel("Jumlah Pengunjung")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.xticks(rotation=35)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    st.subheader("Prediksi Jumlah Pengunjung per Bulan")
    col_in1, col_in2, col_in3 = st.columns(3)
    in_tahun = col_in1.number_input("Tahun", min_value=2020, max_value=2035, value=2026, step=1)
    in_bulan_nama = col_in2.selectbox("Bulan", list(BULAN_MAP.keys()))
    in_wisnus = col_in3.number_input("Perkiraan Jumlah Wisnus", min_value=0, value=15000, step=100)

    if st.button("Hitung Prediksi", type="primary"):
        X_in = pd.DataFrame([{
            "tahun": int(in_tahun),
            "bulan_num": int(BULAN_MAP[in_bulan_nama]),
            "wisnus": float(in_wisnus)
        }])
        X_in_norm = aktif_res["scaler_X"].transform(X_in[FITUR])
        y_pred_norm = aktif_res["model"].predict(X_in_norm)
        hasil_pred = float(aktif_res["scaler_y"].inverse_transform(y_pred_norm.reshape(-1, 1)).ravel()[0])
        st.success(f"Hasil Prediksi Total Pengunjung ({in_bulan_nama} {int(in_tahun)}): **{hasil_pred:,.2f} pengunjung**")

with tab3:
    st.subheader("Prediksi Massal dari File (.xlsx / .csv)")
    st.write("Format kolom wajib: `tahun`, `Bulan` (atau `bulan_num`), dan `wisnus`.")
    batch_file = st.file_uploader("Upload file data untuk diprediksi", type=["xlsx", "csv"], key="batch_uploader")

    if batch_file is not None:
        df_b = pd.read_csv(batch_file) if batch_file.name.endswith(".csv") else pd.read_excel(batch_file)
        df_b.columns = [str(c).strip() for c in df_b.columns]
        if "bulan_num" not in df_b.columns and "Bulan" in df_b.columns:
            df_b["bulan_num"] = df_b["Bulan"].astype(str).str.strip().map(BULAN_MAP)

        X_b_norm = aktif_res["scaler_X"].transform(df_b[FITUR])
        y_b_norm = aktif_res["model"].predict(X_b_norm)
        df_b["Prediksi_RF"] = np.round(
            aktif_res["scaler_y"].inverse_transform(y_b_norm.reshape(-1, 1)).ravel(), 2
        )
        st.dataframe(df_b, use_container_width=True)
        st.download_button(
            "Download Hasil Prediksi (CSV)",
            data=df_b.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_pantai_ria_kenjeran.csv",
            mime="text/csv"
        )

with tab4:
    st.subheader("Ringkasan Perbandingan Skenario Data 1 & Skenario Data 2")
    with st.spinner("Menghitung ringkasan kedua skenario..."):
        s1_cmp = latih_pipeline(df_utama, "Skenario Data 1 (2020–2025)", rasio_latih=0.8, n_splits_cv=4)["ringkasan"]
        df_aktif_cmp = df_utama[df_utama["tahun"] >= 2023].copy()
        s2_cmp = latih_pipeline(df_aktif_cmp, "Skenario Data 2 (2023–2025)", rasio_latih=0.8, n_splits_cv=3)["ringkasan"]
    st.dataframe(pd.DataFrame([s1_cmp, s2_cmp]), use_container_width=True)

with tab5:
    st.subheader("Simulasi Perhitungan Manual Random Forest")
    st.write(
        "Simulasi ilustratif menggunakan **2 pohon keputusan (B = 2)** pada 5 data sampel pertama tahun 2020 "
        "dengan ambang batas atas Winsorization Skenario Data 1 sebesar **40.601,62**."
    )
    df_sim = pd.DataFrame([
        {"No": 1, "Tahun": 2020, "Bulan": "Januari", "Wisnus": 61250, "Total Pengunjung": 61250, "Total Winsorized": 40601.62},
        {"No": 2, "Tahun": 2020, "Bulan": "Februari", "Wisnus": 55200, "Total Pengunjung": 55200, "Total Winsorized": 40601.62},
        {"No": 3, "Tahun": 2020, "Bulan": "Maret", "Wisnus": 51100, "Total Pengunjung": 51100, "Total Winsorized": 40601.62},
        {"No": 4, "Tahun": 2020, "Bulan": "April", "Wisnus": 30200, "Total Pengunjung": 30200, "Total Winsorized": 30200.00},
        {"No": 5, "Tahun": 2020, "Bulan": "Mei", "Wisnus": 25150, "Total Pengunjung": 25150, "Total Winsorized": 25150.00},
    ])
    st.dataframe(df_sim, use_container_width=True)

    col_s1, col_s2 = st.columns(2)
    wisnus_uji = col_s1.number_input("Input Wisnus Uji (Default: Agustus 2020)", min_value=0, value=28100, step=100)
    aktual_uji = col_s2.number_input("Target Aktual Uji", min_value=1, value=28100, step=100)

    t1 = 30200.0 if wisnus_uji <= 35000 else 40601.62
    t2 = 25150.0 if wisnus_uji <= 28000 else 40601.62
    y_hat_sim = (t1 + t2) / 2.0
    err_sim = abs(aktual_uji - y_hat_sim)
    mape_sim = (err_sim / aktual_uji) * 100.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Prediksi Tree 1", f"{t1:,.2f}")
    m2.metric("Prediksi Tree 2", f"{t2:,.2f}")
    m3.metric("Agregasi Akhir (Y_pred)", f"{y_hat_sim:,.2f}")
    m4.metric("MAPE Simulasi", f"{mape_sim:.3f}%")
