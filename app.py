import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import streamlit as st

from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    davies_bouldin_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


st.set_page_config(
    page_title="Dashboard Penyakit Kronis Anak — Tema 2",
    page_icon="🩺",
    layout="wide",
)

DISEASE_COLS = [
    "Asthma_Prevalence_pct",
    "Pneumonia_Prevalence_pct",
    "Anemia_Prevalence_pct",
]
DISEASE_LABELS = {
    "Asthma_Prevalence_pct": "Asma (%)",
    "Pneumonia_Prevalence_pct": "Pneumonia (%)",
    "Anemia_Prevalence_pct": "Anemia (%)",
}
CLUSTER_NAMES = {
    0: "Cluster 0 — Asma & Anemia Tinggi (Jabar, Jateng)",
    1: "Cluster 1 — Risiko Tinggi Pneumonia (Sumsel)",
    2: "Cluster 2 — Prevalensi Relatif Terkendali (Jatim)",
}


def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("prov_ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["Province"]),
            ("num_scaler", StandardScaler(), DISEASE_COLS),
        ]
    )


@st.cache_data
def load_and_clean_data(csv_path: str):
    """Membaca dataset dan membersihkan baris kosong total."""
    df_raw = pd.read_csv(csv_path)
    n_raw = len(df_raw)
    n_empty = int(df_raw.isna().all(axis=1).sum())

    df_clean = df_raw.dropna(how="all").copy()
    df_clean["Year"] = df_clean["Year"].astype(int)
    for col in DISEASE_COLS:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="raise")

    q3 = df_clean[DISEASE_COLS].quantile(0.75).to_dict()
    return df_clean, n_raw, n_empty, q3


@st.cache_resource
def train_models(df_clean: pd.DataFrame):
    """Melatih dan membandingkan model Unsupervised dan Supervised."""
    # --- 1. Unsupervised: Hierarchical Clustering vs K-Means ---
    scaler_unsup = StandardScaler()
    X_unsup_scaled = scaler_unsup.fit_transform(df_clean[DISEASE_COLS])

    k_eval = []
    for k in [2, 3, 4, 5]:
        labels_hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_unsup_scaled)
        labels_km = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_unsup_scaled)
        k_eval.append(
            {
                "k": k,
                "HC Silhouette": silhouette_score(X_unsup_scaled, labels_hc),
                "K-Means Silhouette": silhouette_score(X_unsup_scaled, labels_km),
                "HC Davies-Bouldin": davies_bouldin_score(X_unsup_scaled, labels_hc),
                "K-Means Davies-Bouldin": davies_bouldin_score(X_unsup_scaled, labels_km),
            }
        )
    df_k_eval = pd.DataFrame(k_eval)

    hc_model = AgglomerativeClustering(n_clusters=3, linkage="ward")
    clusters = hc_model.fit_predict(X_unsup_scaled)

    df_clustered = df_clean.copy()
    df_clustered["Cluster"] = clusters
    df_clustered["Cluster_Label"] = df_clustered["Cluster"].map(CLUSTER_NAMES)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_unsup_scaled)
    df_clustered["PCA1"] = X_pca[:, 0]
    df_clustered["PCA2"] = X_pca[:, 1]
    pca_var = pca.explained_variance_ratio_ * 100

    centroids_df = (
        pd.DataFrame(X_unsup_scaled, columns=DISEASE_COLS)
        .assign(Cluster=clusters)
        .groupby("Cluster")
        .mean()
    )

    # --- 2. Supervised: Baseline, DecisionTree vs RandomForest (lag-1: t -> t+1) ---
    df_sorted = df_clean.sort_values(["Province", "Year"]).copy()
    target_cols = [f"Next_{c}" for c in DISEASE_COLS]
    for col, t_col in zip(DISEASE_COLS, target_cols):
        df_sorted[t_col] = df_sorted.groupby("Province")[col].shift(-1)
    df_sorted["Next_Year"] = df_sorted.groupby("Province")["Year"].shift(-1)

    df_reg = df_sorted.dropna(subset=target_cols).sort_values(["Year", "Province"]).reset_index(drop=True)
    df_reg["Next_Year"] = df_reg["Next_Year"].astype(int)

    train_df = df_reg[df_reg["Year"] <= 2020].copy()
    test_df = df_reg[df_reg["Year"] >= 2021].copy()
    feature_cols = ["Province"] + DISEASE_COLS

    mean_base = DummyRegressor(strategy="mean").fit(train_df[DISEASE_COLS], train_df[target_cols])
    dt_pipeline = Pipeline(
        steps=[("preprocessor", make_preprocessor()), ("model", DecisionTreeRegressor(max_depth=4, random_state=42))]
    ).fit(train_df[feature_cols], train_df[target_cols])
    rf_pipeline = Pipeline(
        steps=[("preprocessor", make_preprocessor()), ("model", RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42))]
    ).fit(train_df[feature_cols], train_df[target_cols])

    y_test_true = test_df[target_cols].values
    preds_map = {
        "Baseline: Mean Train": mean_base.predict(test_df[DISEASE_COLS]),
        "Baseline: Naive (y_t+1 = y_t)": test_df[DISEASE_COLS].values,
        "Pembanding: DecisionTree (d=4)": dt_pipeline.predict(test_df[feature_cols]),
        "Utama: RandomForest (n=100, d=4)": rf_pipeline.predict(test_df[feature_cols]),
    }

    comp_rows = []
    for name, yp in preds_map.items():
        comp_rows.append(
            {
                "Model": name,
                "MAE (%)": mean_absolute_error(y_test_true, yp),
                "RMSE (%)": root_mean_squared_error(y_test_true, yp),
                "MAPE (%)": float(np.mean(np.abs((y_test_true - yp) / y_test_true)) * 100),
                "R2": r2_score(y_test_true, yp),
            }
        )
    df_sup_comp = pd.DataFrame(comp_rows)

    # TimeSeriesSplit (3 fold kronologis tanpa shuffle)
    tscv = TimeSeriesSplit(n_splits=3)
    tscv_rows = []
    for name, fn in [
        ("Baseline: Mean Train", lambda tr, va: DummyRegressor(strategy="mean").fit(tr[DISEASE_COLS], tr[target_cols]).predict(va[DISEASE_COLS])),
        ("Baseline: Naive (y_t+1 = y_t)", lambda tr, va: va[DISEASE_COLS].values),
        ("Pembanding: DecisionTree (d=4)", lambda tr, va: Pipeline([("pre", make_preprocessor()), ("m", DecisionTreeRegressor(max_depth=4, random_state=42))]).fit(tr[feature_cols], tr[target_cols]).predict(va[feature_cols])),
        ("Utama: RandomForest (n=100, d=4)", lambda tr, va: Pipeline([("pre", make_preprocessor()), ("m", RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42))]).fit(tr[feature_cols], tr[target_cols]).predict(va[feature_cols])),
    ]:
        maes, rmses = [], []
        for tr_i, va_i in tscv.split(df_reg):
            tr_f, va_f = df_reg.iloc[tr_i], df_reg.iloc[va_i]
            p = fn(tr_f, va_f)
            maes.append(mean_absolute_error(va_f[target_cols].values, p))
            rmses.append(root_mean_squared_error(va_f[target_cols].values, p))
        tscv_rows.append({"Model": name, "TSCV Mean MAE (%)": float(np.mean(maes)), "TSCV Mean RMSE (%)": float(np.mean(rmses))})
    df_tscv = pd.DataFrame(tscv_rows)

    y_test_pred = preds_map["Utama: RandomForest (n=100, d=4)"]
    sup_metrics = df_sup_comp.loc[df_sup_comp["Model"] == "Utama: RandomForest (n=100, d=4)"].iloc[0].to_dict()

    ohe_names = rf_pipeline.named_steps["preprocessor"].named_transformers_["prov_ohe"].get_feature_names_out(["Province"])
    feat_names = list(ohe_names) + DISEASE_COLS
    feat_imp = pd.Series(rf_pipeline.named_steps["model"].feature_importances_, index=feat_names).sort_values(ascending=True)

    # Refit RandomForest pada seluruh 26 pasangan historis untuk proyeksi SPK
    rf_final_full = Pipeline(
        steps=[("preprocessor", make_preprocessor()), ("model", RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42))]
    ).fit(df_reg[feature_cols], df_reg[target_cols])

    return {
        "scaler_unsup": scaler_unsup,
        "df_k_eval": df_k_eval,
        "df_clustered": df_clustered,
        "pca_var": pca_var,
        "centroids_df": centroids_df,
        "rf_final_full": rf_final_full,
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "test_df": test_df,
        "y_test_pred": y_test_pred,
        "sup_metrics": sup_metrics,
        "df_sup_comp": df_sup_comp,
        "df_tscv": df_tscv,
        "feat_imp": feat_imp,
    }


def evaluate_dss(rf_final_full, scaler_unsup, centroids_df, feature_cols, q3, province, asthma, pneumonia, anemia):
    """Menjalankan prediksi ML, pencocokan cluster, dan aturan prioritas Q3 aktual."""
    in_df = pd.DataFrame(
        [
            {
                "Province": province,
                "Asthma_Prevalence_pct": float(asthma),
                "Pneumonia_Prevalence_pct": float(pneumonia),
                "Anemia_Prevalence_pct": float(anemia),
            }
        ]
    )
    pred = rf_final_full.predict(in_df[feature_cols])[0]
    pred_asma, pred_pneu, pred_anem = float(pred[0]), float(pred[1]), float(pred[2])

    x_scaled = scaler_unsup.transform(in_df[DISEASE_COLS])[0]
    dists = {cid: float(np.linalg.norm(x_scaled - centroids_df.loc[cid].values)) for cid in centroids_df.index}
    cluster_id = min(dists, key=dists.get)

    q3_asma = float(q3["Asthma_Prevalence_pct"])
    q3_pneu = float(q3["Pneumonia_Prevalence_pct"])
    q3_anem = float(q3["Anemia_Prevalence_pct"])

    recs = []
    if asthma >= q3_asma or pred_asma >= q3_asma:
        recs.append((f"Asma (>= Q3 {q3_asma:.2f}%)", "Tingkatkan edukasi rumah bebas asap rokok, pemantauan polusi, dan ketersediaan pelega napas di Puskesmas."))
    if pneumonia >= q3_pneu or pred_pneu >= q3_pneu:
        recs.append((f"Pneumonia (>= Q3 {q3_pneu:.2f}%)", "Percepat cakupan imunisasi PCV, skrining dini napas cepat anak di Posyandu, dan perbaikan ventilasi rumah."))
    if anemia >= q3_anem or pred_anem >= q3_anem:
        recs.append((f"Anemia (>= Q3 {q3_anem:.2f}%)", "Jalankan suplementasi zat besi, PMT tinggi protein/zat besi, serta pemeriksaan Hb berkala."))
    if not recs:
        recs.append(("Pemeliharaan", "Angka saat ini dan proyeksi di bawah ambang Q3; pertahankan surveilans rutin dan edukasi gizi seimbang."))

    n_alerts = sum(
        [
            asthma >= q3_asma or pred_asma >= q3_asma,
            pneumonia >= q3_pneu or pred_pneu >= q3_pneu,
            anemia >= q3_anem or pred_anem >= q3_anem,
        ]
    )
    if n_alerts >= 2:
        status = "TINGGI (Intervensi Multi-Fokus)"
    elif n_alerts == 1:
        status = "SEDANG (Intervensi Terarah)"
    else:
        status = "TERKENDALI"

    return {
        "cluster_id": cluster_id,
        "cluster_name": CLUSTER_NAMES[cluster_id],
        "status": status,
        "pred_asma": pred_asma,
        "pred_pneu": pred_pneu,
        "pred_anem": pred_anem,
        "recommendations": recs,
    }


def main():
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chronic_disease_children_trend.csv")
    if not os.path.exists(csv_path):
        st.error("File `chronic_disease_children_trend.csv` tidak ditemukan di folder yang sama dengan `app.py`.")
        st.stop()

    df_clean, n_raw, n_empty, q3 = load_and_clean_data(csv_path)
    artifacts = train_models(df_clean)
    df_clustered = artifacts["df_clustered"]

    st.title("Dashboard Analitik Penyakit Kronis Anak di Indonesia (Tema 2)")
    st.caption(
        "Perbandingan Hierarchical Clustering vs K-Means & Random Forest vs Decision Tree + Baseline "
        "pada dataset `chronic_disease_children_trend.csv`"
    )

    # Sidebar filter
    st.sidebar.header("Filter Data Eksplorasi")
    all_provs = sorted(df_clean["Province"].unique().tolist())
    selected_provs = st.sidebar.multiselect("Pilih Provinsi", options=all_provs, default=all_provs)
    year_min, year_max = int(df_clean["Year"].min()), int(df_clean["Year"].max())
    selected_years = st.sidebar.slider("Rentang Tahun", min_value=year_min, max_value=year_max, value=(year_min, year_max))

    df_view = df_clustered[
        (df_clustered["Province"].isin(selected_provs))
        & (df_clustered["Year"].between(selected_years[0], selected_years[1]))
    ]

    # Ringkasan KPI
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris Valid / Mentah", f"{len(df_clean)} / {n_raw}", f"-{n_empty} baris kosong")
    c2.metric("Rata-rata Asma", f"{df_view['Asthma_Prevalence_pct'].mean():.2f}%" if len(df_view) else "-")
    c3.metric("Rata-rata Pneumonia", f"{df_view['Pneumonia_Prevalence_pct'].mean():.2f}%" if len(df_view) else "-")
    c4.metric("Rata-rata Anemia", f"{df_view['Anemia_Prevalence_pct'].mean():.2f}%" if len(df_view) else "-")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Eksplorasi Tren Data",
            "2. Clustering Provinsi",
            "3. Prediksi Tren (Supervised)",
            "4. Sistem Pendukung Keputusan (SPK)",
        ]
    )

    # --- TAB 1: EKSPLORASI ---
    with tab1:
        st.subheader("Tren Prevalensi Penyakit Kronis per Provinsi")
        if df_view.empty:
            st.warning("Tidak ada data pada filter yang dipilih.")
        else:
            penyakit_pilihan = st.selectbox(
                "Pilih indikator penyakit untuk grafik tren:",
                options=DISEASE_COLS,
                format_func=lambda x: DISEASE_LABELS[x],
            )
            fig_trend = px.line(
                df_view.sort_values("Year"),
                x="Year",
                y=penyakit_pilihan,
                color="Province",
                markers=True,
                title=f"Tren {DISEASE_LABELS[penyakit_pilihan]}",
                labels={"Year": "Tahun", penyakit_pilihan: "Prevalensi (%)", "Province": "Provinsi"},
            )
            st.plotly_chart(fig_trend, width="stretch")

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Ringkasan Statistik per Provinsi**")
                summary_tbl = df_view.groupby("Province")[DISEASE_COLS].mean().round(2)
                summary_tbl.columns = ["Asma (%)", "Pneumonia (%)", "Anemia (%)"]
                st.dataframe(summary_tbl, width="stretch")
            with col_b:
                st.markdown("**Tabel Data Bersih**")
                show_tbl = df_view[["Province", "Year"] + DISEASE_COLS].sort_values(["Province", "Year"]).copy()
                show_tbl.columns = ["Provinsi", "Tahun", "Asma (%)", "Pneumonia (%)", "Anemia (%)"]
                st.dataframe(show_tbl, width="stretch", height=250)

    # --- TAB 2: CLUSTERING ---
    with tab2:
        st.subheader("Perbandingan Hierarchical Clustering (Ward) vs K-Means (k = 3)")
        row_k3 = artifacts["df_k_eval"].loc[artifacts["df_k_eval"]["k"] == 3].iloc[0]

        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah Cluster Optimal", "k = 3")
        m2.metric("Silhouette (HC vs K-Means)", f"{row_k3['HC Silhouette']:.4f}", f"{row_k3['HC Silhouette'] - row_k3['K-Means Silhouette']:+.4f} vs K-Means")
        m3.metric("DBI (HC vs K-Means)", f"{row_k3['HC Davies-Bouldin']:.4f}", f"{row_k3['HC Davies-Bouldin'] - row_k3['K-Means Davies-Bouldin']:+.4f} vs K-Means", delta_color="inverse")

        col_l, col_r = st.columns([1.25, 1])
        with col_l:
            pca_var = artifacts["pca_var"]
            fig_pca = px.scatter(
                df_clustered,
                x="PCA1",
                y="PCA2",
                color="Cluster_Label",
                symbol="Province",
                hover_data=["Province", "Year"] + DISEASE_COLS,
                title=f"Proyeksi PCA 2D Cluster Hierarchical (Total Variansi: {pca_var.sum():.1f}%)",
                labels={
                    "PCA1": f"PCA 1 ({pca_var[0]:.1f}%)",
                    "PCA2": f"PCA 2 ({pca_var[1]:.1f}%)",
                    "Cluster_Label": "Cluster",
                },
            )
            fig_pca.update_traces(marker=dict(size=11))
            st.plotly_chart(fig_pca, width="stretch")

        with col_r:
            st.markdown("**Dendrogram Profil Rata-rata Provinsi**")
            prov_profile = df_clean.groupby("Province")[DISEASE_COLS].mean()
            X_prov_scaled = StandardScaler().fit_transform(prov_profile)
            Z_prov = linkage(X_prov_scaled, method="ward")
            fig_den, ax_den = plt.subplots(figsize=(5.5, 4.0))
            dendrogram(Z_prov, labels=prov_profile.index, ax=ax_den, leaf_rotation=15, color_threshold=2.0)
            ax_den.set_ylabel("Jarak Ward")
            ax_den.set_title("Kedekatan Antarprovinsi")
            plt.tight_layout()
            st.pyplot(fig_den)
            plt.close(fig_den)

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown("**Perbandingan Metrik HC vs K-Means (k = 2..5)**")
            st.dataframe(artifacts["df_k_eval"].round(4), width="stretch", hide_index=True)
        with col_b2:
            st.markdown("**Rata-rata Profil Penyakit per Cluster (Hierarchical)**")
            cl_prof = df_clustered.groupby("Cluster_Label")[DISEASE_COLS].mean().round(2)
            cl_prof.columns = ["Asma (%)", "Pneumonia (%)", "Anemia (%)"]
            st.dataframe(cl_prof, width="stretch")

    # --- TAB 3: SUPERVISED ---
    with tab3:
        st.subheader("Perbandingan Prediksi Tren (Baseline vs Decision Tree vs Random Forest)")
        sm = artifacts["sup_metrics"]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("MAE RF (Test 2022–2023)", f"{sm['MAE (%)']:.4f}%")
        s2.metric("RMSE RF (Test 2022–2023)", f"{sm['RMSE (%)']:.4f}%")
        s3.metric("MAPE RF (Test 2022–2023)", f"{sm['MAPE (%)']:.2f}%")
        s4.metric("R² RF (Test 2022–2023)", f"{sm['R2']:.4f}")

        c_t1, c_t2 = st.columns(2)
        with c_t1:
            st.markdown("**Evaluasi Test Set Kronologis (2022–2023)**")
            st.dataframe(artifacts["df_sup_comp"].round(4), width="stretch", hide_index=True)
        with c_t2:
            st.markdown("**Validasi TimeSeriesSplit (3 Fold Kronologis, Tanpa Shuffle)**")
            st.dataframe(artifacts["df_tscv"].round(4), width="stretch", hide_index=True)

        test_df = artifacts["test_df"].copy()
        y_pred = artifacts["y_test_pred"]
        target_cols = artifacts["target_cols"]

        pred_tbl = test_df[["Province", "Year", "Next_Year"]].copy()
        for i, short in enumerate(["Asma", "Pneumonia", "Anemia"]):
            pred_tbl[f"Aktual {short} (%)"] = test_df[target_cols[i]].values
            pred_tbl[f"Prediksi RF {short} (%)"] = np.round(y_pred[:, i], 2)

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            scatter_rows = []
            for i, short in enumerate(["Asma", "Pneumonia", "Anemia"]):
                for yt, yp in zip(test_df[target_cols[i]].values, y_pred[:, i]):
                    scatter_rows.append({"Penyakit": short, "Aktual (%)": yt, "Prediksi (%)": yp})
            df_sc = pd.DataFrame(scatter_rows)
            fig_ap = px.scatter(
                df_sc,
                x="Aktual (%)",
                y="Prediksi (%)",
                color="Penyakit",
                title="Aktual vs Prediksi Random Forest (Data Uji 2022–2023)",
            )
            min_v = min(df_sc["Aktual (%)"].min(), df_sc["Prediksi (%)"].min()) - 1
            max_v = max(df_sc["Aktual (%)"].max(), df_sc["Prediksi (%)"].max()) + 1
            fig_ap.add_trace(
                go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode="lines", name="Garis Ideal", line=dict(dash="dash", color="black"))
            )
            st.plotly_chart(fig_ap, width="stretch")

        with col_s2:
            feat_df = artifacts["feat_imp"].reset_index()
            feat_df.columns = ["Fitur", "Kepentingan"]
            fig_fi = px.bar(
                feat_df,
                x="Kepentingan",
                y="Fitur",
                orientation="h",
                title="Feature Importance (Random Forest)",
            )
            st.plotly_chart(fig_fi, width="stretch")

        st.markdown("**Tabel Perbandingan Aktual vs Prediksi Random Forest pada Data Uji**")
        st.dataframe(pred_tbl.reset_index(drop=True), width="stretch", hide_index=True)

    # --- TAB 4: SPK ---
    with tab4:
        st.subheader("Sistem Pendukung Keputusan (SPK) Berbasis Rule Q3 & ML")
        st.write(
            "Proyeksi menggunakan Random Forest yang dilatih ulang pada seluruh pasangan historis (2015–2022) "
            "dengan aturan ambang batas kuartil atas (Q3) aktual dataset."
        )

        col_in1, col_in2 = st.columns([1, 1.3])
        with col_in1:
            prov_in = st.selectbox("Provinsi", options=all_provs, index=0)
            latest_row = df_clean[df_clean["Province"] == prov_in].sort_values("Year").iloc[-1]

            year_in = st.number_input("Tahun Basis Data", min_value=2015, max_value=2030, value=int(latest_row["Year"]), step=1, key=f"year_{prov_in}")
            asma_in = st.slider("Prevalensi Asma Saat Ini (%)", 0.0, 25.0, float(latest_row["Asthma_Prevalence_pct"]), 0.1, key=f"asma_{prov_in}")
            pneu_in = st.slider("Prevalensi Pneumonia Saat Ini (%)", 0.0, 20.0, float(latest_row["Pneumonia_Prevalence_pct"]), 0.1, key=f"pneu_{prov_in}")
            anem_in = st.slider("Prevalensi Anemia Saat Ini (%)", 0.0, 50.0, float(latest_row["Anemia_Prevalence_pct"]), 0.1, key=f"anem_{prov_in}")

        res = evaluate_dss(
            artifacts["rf_final_full"],
            artifacts["scaler_unsup"],
            artifacts["centroids_df"],
            artifacts["feature_cols"],
            q3,
            prov_in,
            asma_in,
            pneu_in,
            anem_in,
        )

        with col_in2:
            st.markdown(f"**Profil Wilayah:** {res['cluster_name']}")
            st.markdown(f"**Status Kewaspadaan:** `{res['status']}`")

            p1, p2, p3 = st.columns(3)
            p1.metric(f"Prediksi Asma ({int(year_in)+1})", f"{res['pred_asma']:.2f}%", f"{res['pred_asma'] - asma_in:+.2f}%")
            p2.metric(f"Prediksi Pneumonia ({int(year_in)+1})", f"{res['pred_pneu']:.2f}%", f"{res['pred_pneu'] - pneu_in:+.2f}%")
            p3.metric(f"Prediksi Anemia ({int(year_in)+1})", f"{res['pred_anem']:.2f}%", f"{res['pred_anem'] - anem_in:+.2f}%")

            st.markdown(
                f"**Rekomendasi Intervensi (Ambang Q3 Aktual: Asma >= {q3['Asthma_Prevalence_pct']:.2f}%, "
                f"Pneumonia >= {q3['Pneumonia_Prevalence_pct']:.2f}%, Anemia >= {q3['Anemia_Prevalence_pct']:.2f}%)**"
            )
            for title_rec, desc_rec in res["recommendations"]:
                if "Pemeliharaan" in title_rec:
                    st.success(f"**{title_rec}:** {desc_rec}")
                else:
                    st.warning(f"**{title_rec}:** {desc_rec}")


if __name__ == "__main__":
    main()
