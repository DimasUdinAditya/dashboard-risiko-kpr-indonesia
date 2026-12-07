"""
Dashboard Streamlit - Klasifikasi Risiko KPR Indonesia (+ Estimasi Harga Rumah)
Jalankan:  streamlit run app.py
File data: indonesia_pasar_properti_kpr_enriched.csv (taruh satu folder dengan app.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error,
                             mean_absolute_percentage_error, precision_recall_fscore_support,
                             r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = Path(__file__).parent / "indonesia_pasar_properti_kpr_enriched.csv"
TARGET = "kpr_default_risk_tier"
TIER_ORDER = [
    "Tier 1 - Prime Low Risk",
    "Tier 2 - Moderate Solvency",
    "Tier 3 - Stretched Financial Buffer",
    "Tier 4 - High Default Vulnerability",
]
TIER_COLORS = dict(zip(TIER_ORDER, ["#2e7d32", "#9ccc65", "#ffa726", "#d32f2f"]))

# Fitur yang bisa diisi user di form. Rasio (cicilan, DSR, PIR) dihitung otomatis.
# Kolom yang TIDAK dipakai: ID, teks rationale, confidence_score, friction factor,
# affordability index, DP burden, TOD score -> tidak bisa diisi user / hasil turunan label.
CAT_FEATURES = ["province", "city_tier", "property_type", "bank_lender_type",
                "buyer_age_generation", "employment_type"]
NUM_FEATURES = ["building_area_sqm", "land_area_sqm", "property_price_idr", "down_payment_idr",
                "loan_amount_kpr_idr", "kpr_tenor_years", "interest_rate_pct",
                "buyer_monthly_income_idr", "distance_to_transit_hub_km",
                "monthly_installment_kpr_idr", "debt_to_income_ratio", "price_to_income_ratio"]

# Regresi harga: hanya karakteristik rumah (tanpa DP/KPR/cicilan yang dihitung dari harga)
PRICE_CAT = ["province", "city_tier", "property_type"]
PRICE_NUM = ["building_area_sqm", "land_area_sqm", "distance_to_transit_hub_km"]


# ----------------------------------------------------------------- helper hitung
def hitung_cicilan(plafon, bunga_pct, tenor_tahun):
    """Cicilan anuitas bulanan (rumus yang sama dengan dataset)."""
    r = bunga_pct / 1200
    n = tenor_tahun * 12
    if r == 0:
        return plafon / n
    return plafon * r / (1 - (1 + r) ** -n)


def rupiah(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


# ----------------------------------------------------------------- data & model
@st.cache_data
def load_data(src):
    df = pd.read_csv(src)
    df.columns = df.columns.str.strip().str.lower()
    return df.drop_duplicates().reset_index(drop=True)


@st.cache_resource
def train_classifiers(df):
    X, y = df[CAT_FEATURES + NUM_FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    results, fitted = [], {}
    for name, m in models.items():
        pipe = Pipeline([("pre", pre), ("clf", m)]).fit(X_tr, y_tr)
        fitted[name] = pipe
        for split, Xs, ys in [("Train", X_tr, y_tr), ("Test", X_te, y_te)]:
            pred = pipe.predict(Xs)
            p, r, f, _ = precision_recall_fscore_support(ys, pred, average="macro", zero_division=0)
            r4 = precision_recall_fscore_support(ys, pred, labels=[TIER_ORDER[3]],
                                                 average=None, zero_division=0)[1][0]
            results.append({"Model": name, "Data": split,
                            "Akurasi (%)": accuracy_score(ys, pred) * 100,
                            "Presisi (%)": p * 100, "Recall (%)": r * 100, "F1 (%)": f * 100,
                            "Recall Tier 4 (%)": r4 * 100})
    return fitted, pd.DataFrame(results).round(2), X_te, y_te


@st.cache_resource
def train_price_model(df):
    X, y = df[PRICE_CAT + PRICE_NUM], np.log1p(df["property_price_idr"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), PRICE_CAT)],
                            remainder="passthrough", sparse_threshold=0)
    pipe = Pipeline([("pre", pre), ("reg", HistGradientBoostingRegressor(random_state=42))])
    pipe.fit(X_tr, y_tr)
    actual, pred = np.expm1(y_te), np.expm1(pipe.predict(X_te))
    metrics = {"R²": r2_score(actual, pred),
               "MAE": mean_absolute_error(actual, pred),
               "MAPE (%)": mean_absolute_percentage_error(actual, pred) * 100}
    return pipe, metrics, actual, pred


# ----------------------------------------------------------------- halaman
def page_overview(df):
    st.header("Ringkasan Pasar Properti & KPR")
    c = st.columns(4)
    c[0].metric("Jumlah transaksi", f"{len(df):,}".replace(",", "."))
    c[1].metric("Median harga", rupiah(df.property_price_idr.median()))
    c[2].metric("Median DSR", f"{df.debt_to_income_ratio.median():.2f}%")
    c[3].metric("Risiko tinggi (Tier 4)", f"{(df[TARGET] == TIER_ORDER[3]).mean() * 100:.1f}%")

    left, right = st.columns(2)
    tier = df[TARGET].value_counts().reindex(TIER_ORDER).reset_index()
    tier.columns = ["Tier", "Jumlah"]
    left.plotly_chart(px.bar(tier, x="Jumlah", y="Tier", orientation="h", color="Tier",
                             color_discrete_map=TIER_COLORS, title="Distribusi tier risiko KPR")
                      .update_layout(showlegend=False, yaxis_title=""), use_container_width=True)

    prov = (df.groupby("province")
              .agg(transaksi=("province", "size"),
                   median_harga_juta=("property_price_idr", lambda s: s.median() / 1e6),
                   pct_tier4=(TARGET, lambda s: (s == TIER_ORDER[3]).mean() * 100))
              .reset_index())
    metric = right.selectbox("Bandingkan provinsi berdasarkan",
                             ["median_harga_juta", "pct_tier4", "transaksi"],
                             format_func={"median_harga_juta": "Median harga (Rp juta)",
                                          "pct_tier4": "% Tier 4",
                                          "transaksi": "Jumlah transaksi"}.get)
    top = prov.sort_values(metric, ascending=False).head(15)
    right.plotly_chart(px.bar(top, x=metric, y="province", orientation="h", title="15 provinsi teratas")
                       .update_layout(yaxis={"categoryorder": "total ascending"}, yaxis_title=""),
                       use_container_width=True)
    st.subheader("Contoh data")
    st.dataframe(df.drop(columns=["cot_housing_affordability_rationale"], errors="ignore").head(100))


def page_eda(df):
    st.header("Eksplorasi Data (EDA)")
    eda = df.copy()
    labels = {"property_price_idr": "Harga properti (Rp juta)",
              "buyer_monthly_income_idr": "Pendapatan bulanan (Rp juta)",
              "monthly_installment_kpr_idr": "Cicilan bulanan (Rp juta)",
              "debt_to_income_ratio": "DSR (%)", "price_to_income_ratio": "PIR (kali)",
              "housing_affordability_index": "Indeks keterjangkauan"}
    for c in [c for c in labels if c.endswith("_idr")]:
        eda[c] = eda[c] / 1e6

    t1, t2, t3, t4 = st.tabs(["Distribusi numerik", "Kategori", "Bivariat", "Korelasi"])
    with t1:
        col = st.selectbox("Variabel", list(labels), format_func=labels.get)
        st.plotly_chart(px.histogram(eda, x=col, nbins=40, marginal="box",
                                     labels={col: labels[col]}), use_container_width=True)
    with t2:
        cats = ["property_type", "city_tier", "bank_lender_type", "buyer_age_generation",
                "employment_type", "primary_kpr_friction_factor", "province"]
        col = st.selectbox("Kolom kategori", cats)
        vc = df[col].value_counts().head(15).reset_index()
        vc.columns = [col, "jumlah"]
        st.plotly_chart(px.bar(vc, x="jumlah", y=col, orientation="h", text="jumlah")
                        .update_layout(yaxis={"categoryorder": "total ascending"}),
                        use_container_width=True)
    with t3:
        st.plotly_chart(px.box(eda, x="property_price_idr", y="property_type",
                               labels={"property_price_idr": labels["property_price_idr"],
                                       "property_type": ""},
                               title="Harga berdasarkan tipe properti"), use_container_width=True)
        sample = eda.sample(min(3000, len(eda)), random_state=42)
        st.plotly_chart(px.scatter(sample, x="buyer_monthly_income_idr",
                                   y="monthly_installment_kpr_idr", color=TARGET,
                                   category_orders={TARGET: TIER_ORDER},
                                   color_discrete_map=TIER_COLORS, opacity=0.5,
                                   labels={"buyer_monthly_income_idr": labels["buyer_monthly_income_idr"],
                                           "monthly_installment_kpr_idr": labels["monthly_installment_kpr_idr"]},
                                   title="Pendapatan vs cicilan per tier risiko (sampel 3.000)"),
                        use_container_width=True)
        risk = (pd.crosstab(df.employment_type, df[TARGET], normalize="index") * 100)
        risk = risk.reindex(columns=TIER_ORDER).reset_index().melt(id_vars="employment_type",
                                                                   var_name="Tier", value_name="%")
        st.plotly_chart(px.bar(risk, x="%", y="employment_type", color="Tier", orientation="h",
                               color_discrete_map=TIER_COLORS,
                               title="Komposisi risiko berdasarkan pekerjaan")
                        .update_layout(yaxis_title=""), use_container_width=True)
    with t4:
        corr = df.select_dtypes("number").corr().round(2)
        st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                                  zmin=-1, zmax=1, aspect="auto", height=700),
                        use_container_width=True)


def page_model(df):
    st.header("Performa Model Klasifikasi Risiko")
    with st.spinner("Melatih 3 model (hanya sekali, lalu di-cache)..."):
        fitted, res, X_te, y_te = train_classifiers(df)
    st.dataframe(res, use_container_width=True, hide_index=True)
    st.info("Recall Tier 4 paling penting: debitur berisiko tinggi yang lolos (false negative) "
            "lebih mahal dibanding salah tuduh.")
    st.warning("Akurasi mendekati 100% terjadi karena tier di dataset (sintetis) ditentukan "
               "dari aturan DSR/PIR, pekerjaan dan jenis bank. Model pada dasarnya mempelajari "
               "ulang aturan tersebut.")

    name = st.selectbox("Pilih model", list(fitted), index=2)
    pred = fitted[name].predict(X_te)
    cm = confusion_matrix(y_te, pred, labels=TIER_ORDER)
    short = [t.split(" - ")[0] for t in TIER_ORDER]
    st.plotly_chart(px.imshow(cm, x=short, y=short, text_auto=True, color_continuous_scale="Blues",
                              labels={"x": "Prediksi", "y": "Aktual"},
                              title=f"Confusion matrix - {name} (data uji)"),
                    use_container_width=True)

    clf = fitted[name].named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        names = fitted[name].named_steps["pre"].get_feature_names_out()
        imp = (pd.Series(clf.feature_importances_, index=names)
                 .rename(lambda s: s.split("__", 1)[1]).sort_values().tail(15).reset_index())
        imp.columns = ["fitur", "importance"]
        st.plotly_chart(px.bar(imp, x="importance", y="fitur", orientation="h",
                               title="15 fitur paling berpengaruh"), use_container_width=True)


def page_predict_risk(df):
    st.header("Prediksi Risiko KPR")
    with st.spinner("Menyiapkan model..."):
        fitted, res, _, _ = train_classifiers(df)
    best = res[res.Data == "Test"].sort_values(["Recall Tier 4 (%)", "Akurasi (%)"]).iloc[-1]["Model"]
    model_name = st.sidebar.selectbox("Model prediksi", list(fitted), index=list(fitted).index(best))

    opts = {c: sorted(df[c].unique()) for c in CAT_FEATURES}
    with st.form("form_kpr"):
        st.subheader("Data properti")
        a, b, c = st.columns(3)
        province = a.selectbox("Provinsi", opts["province"])
        city_tier = b.selectbox("City tier", opts["city_tier"])
        property_type = c.selectbox("Tipe properti", opts["property_type"])
        building = a.number_input("Luas bangunan (m²)", 15, 500, 45)
        land = b.number_input("Luas tanah (m²)", 0, 500, 72, help="Isi 0 untuk apartemen")
        distance = c.number_input("Jarak ke transit (km)", 0.0, 50.0, 5.0, step=0.5)

        st.subheader("Data pinjaman")
        a, b, c = st.columns(3)
        price = a.number_input("Harga properti (Rp)", 50_000_000, 5_000_000_000, 500_000_000,
                               step=10_000_000)
        dp = b.number_input("Uang muka / DP (Rp)", 0, 5_000_000_000, 50_000_000, step=5_000_000)
        bank = c.selectbox("Jenis bank", opts["bank_lender_type"])
        tenor = a.slider("Tenor (tahun)", 5, 30, 20)
        rate = b.number_input("Suku bunga (% per tahun)", 0.0, 20.0, 7.5, step=0.25)

        st.subheader("Data pembeli")
        a, b, c = st.columns(3)
        income = a.number_input("Pendapatan bulanan (Rp)", 1_000_000, 200_000_000, 12_000_000,
                                step=500_000)
        age = b.selectbox("Kelompok usia", opts["buyer_age_generation"])
        job = c.selectbox("Jenis pekerjaan", opts["employment_type"])
        submitted = st.form_submit_button("Prediksi risiko", type="primary")

    if not submitted:
        return
    if dp >= price:
        st.error("DP harus lebih kecil dari harga properti.")
        return

    loan = price - dp
    inst = hitung_cicilan(loan, rate, tenor)
    dsr = inst / income * 100
    pir = price / (income * 12)
    row = pd.DataFrame([{
        "province": province, "city_tier": city_tier, "property_type": property_type,
        "bank_lender_type": bank, "buyer_age_generation": age, "employment_type": job,
        "building_area_sqm": building, "land_area_sqm": land, "property_price_idr": price,
        "down_payment_idr": dp, "loan_amount_kpr_idr": loan, "kpr_tenor_years": tenor,
        "interest_rate_pct": rate, "buyer_monthly_income_idr": income,
        "distance_to_transit_hub_km": distance, "monthly_installment_kpr_idr": inst,
        "debt_to_income_ratio": dsr, "price_to_income_ratio": pir,
    }])

    pipe = fitted[model_name]
    proba = pd.Series(pipe.predict_proba(row)[0], index=pipe.classes_).reindex(TIER_ORDER)
    tier = proba.idxmax()

    c = st.columns(4)
    c[0].metric("Plafon KPR", rupiah(loan))
    c[1].metric("Cicilan / bulan", rupiah(inst))
    c[2].metric("DSR", f"{dsr:.1f}%", help="Cicilan ÷ pendapatan. Umumnya aman ≤ 30–35%.")
    c[3].metric("PIR", f"{pir:.2f}x", help="Harga ÷ pendapatan tahunan.")

    color = TIER_COLORS[tier]
    st.markdown(f"<div style='padding:1rem;border-radius:.5rem;background:{color}22;"
                f"border-left:6px solid {color}'><b>Hasil prediksi ({model_name}):</b><br>"
                f"<span style='font-size:1.5rem'>{tier}</span><br>"
                f"Keyakinan model: {proba.max() * 100:.1f}%</div>", unsafe_allow_html=True)
    fig = go.Figure(go.Bar(x=proba.values * 100, y=[t.split(" - ")[0] for t in TIER_ORDER],
                           orientation="h", marker_color=[TIER_COLORS[t] for t in TIER_ORDER],
                           text=[f"{v * 100:.1f}%" for v in proba.values]))
    fig.update_layout(title="Probabilitas per tier", xaxis_title="%", yaxis={"autorange": "reversed"})
    st.plotly_chart(fig, use_container_width=True)
    if dsr > 35:
        st.warning(f"DSR {dsr:.1f}% di atas batas umum bank (± 30–35%). Pertimbangkan DP lebih "
                   "besar, tenor lebih panjang, atau properti lebih murah.")


def page_predict_price(df):
    st.header("Estimasi Harga Rumah (Regresi)")
    with st.spinner("Melatih model harga..."):
        pipe, m, actual, pred = train_price_model(df)
    c = st.columns(3)
    c[0].metric("R² (data uji)", f"{m['R²']:.3f}")
    c[1].metric("MAE", rupiah(m["MAE"]))
    c[2].metric("MAPE", f"{m['MAPE (%)']:.1f}%")

    opts = {col: sorted(df[col].unique()) for col in PRICE_CAT}
    with st.form("form_harga"):
        a, b, c = st.columns(3)
        province = a.selectbox("Provinsi", opts["province"])
        city_tier = b.selectbox("City tier", opts["city_tier"])
        property_type = c.selectbox("Tipe properti", opts["property_type"])
        building = a.number_input("Luas bangunan (m²)", 15, 500, 45)
        land = b.number_input("Luas tanah (m²)", 0, 500, 72)
        distance = c.number_input("Jarak ke transit (km)", 0.0, 50.0, 5.0, step=0.5)
        ok = st.form_submit_button("Estimasi harga", type="primary")
    if ok:
        row = pd.DataFrame([{"province": province, "city_tier": city_tier,
                             "property_type": property_type, "building_area_sqm": building,
                             "land_area_sqm": land, "distance_to_transit_hub_km": distance}])
        est = float(np.expm1(pipe.predict(row)[0]))
        st.success(f"Estimasi harga: **{rupiah(est)}**  (rentang kira-kira "
                   f"{rupiah(est - m['MAE'])} – {rupiah(est + m['MAE'])})")

    sc = pd.DataFrame({"Aktual (Rp juta)": actual / 1e6, "Prediksi (Rp juta)": pred / 1e6})
    fig = px.scatter(sc, x="Aktual (Rp juta)", y="Prediksi (Rp juta)", opacity=0.4,
                     title="Aktual vs prediksi (data uji)")
    mx = sc.max().max()
    fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line={"dash": "dash"})
    st.plotly_chart(fig, use_container_width=True)


# ----------------------------------------------------------------- main
def main():
    st.set_page_config(page_title="Dashboard Risiko KPR Indonesia", page_icon="🏠", layout="wide")
    st.sidebar.title("🏠 Risiko KPR Indonesia")

    if DATA_FILE.exists():
        df = load_data(DATA_FILE)
    else:
        up = st.sidebar.file_uploader("Upload indonesia_pasar_properti_kpr_enriched.csv", type="csv")
        if up is None:
            st.info("Upload file CSV dataset di sidebar untuk memulai.")
            st.stop()
        df = load_data(up)

    page = st.sidebar.radio("Halaman", ["Ringkasan", "Eksplorasi Data", "Performa Model",
                                        "Prediksi Risiko KPR", "Estimasi Harga Rumah"])

    if page in ("Ringkasan", "Eksplorasi Data"):
        st.sidebar.markdown("**Filter data**")
        for col, label in [("property_type", "Tipe properti"), ("city_tier", "City tier"),
                           ("bank_lender_type", "Jenis bank")]:
            pick = st.sidebar.multiselect(label, sorted(df[col].unique()))
            if pick:
                df = df[df[col].isin(pick)]
        if df.empty:
            st.warning("Tidak ada data untuk filter ini.")
            st.stop()

    {"Ringkasan": page_overview, "Eksplorasi Data": page_eda, "Performa Model": page_model,
     "Prediksi Risiko KPR": page_predict_risk, "Estimasi Harga Rumah": page_predict_price}[page](df)
    st.sidebar.caption("Catatan: dataset bersifat sintetis; hasil tidak mewakili pasar riil.")


if __name__ == "__main__":
    main()
