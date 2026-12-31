from io import StringIO
from pathlib import Path
import time

import imblearn
import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import streamlit as st
import xgboost

MODEL_DIR = Path(__file__).parent / "model_diabetes"
MODEL_SPECS = {
    "Random Forest": "best_rf_model.joblib",
    "XGBoost": "best_xgb_model.joblib",
}

FEATURE_COLUMNS = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]
NUMERIC_COLUMNS = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "hypertension",
    "heart_disease",
]
BINARY_COLUMNS = ["hypertension", "heart_disease"]
CATEGORICAL_COLUMNS = ["gender", "smoking_history"]

GENDER_LABELS = {
    "Female": "Perempuan (Female)",
    "Male": "Laki-laki (Male)",
}
SMOKING_LABELS = {
    "non_smoker": "Tidak merokok (non_smoker)",
    "past_smoker": "Mantan perokok (past_smoker)",
    "current_smoker": "Perokok aktif (current_smoker)",
    "unknown": "Tidak diketahui (unknown)",
}


@st.cache_resource(show_spinner="Memuat kedua model...")
def load_models() -> tuple[dict, list[str]]:
    models = {}
    errors = []
    for label, filename in MODEL_SPECS.items():
        path = MODEL_DIR / filename
        if not path.exists():
            errors.append(f"{label}: file tidak ditemukan di `{path}`.")
            continue
        try:
            models[label] = joblib.load(path)
        except Exception as exc:
            errors.append(f"{label}: gagal memuat `{filename}` ({exc}).")
    return models, errors


def get_encoder_categories(model) -> dict[str, list[str]]:
    """Ambil kategori valid langsung dari OneHotEncoder di dalam pipeline."""
    prep = model.named_steps["preprocessor"]
    for name, transformer, cols in prep.transformers_:
        if name == "cat":
            return {col: list(cats) for col, cats in zip(cols, transformer.categories_)}
    return {}


def get_scaler_stats(model) -> pd.DataFrame:
    prep = model.named_steps["preprocessor"]
    for name, transformer, cols in prep.transformers_:
        if name == "num":
            return pd.DataFrame(
                {
                    "Fitur": list(cols),
                    "Rata-rata": [round(float(v), 3) for v in transformer.mean_],
                    "Simpangan baku": [round(float(v), 3) for v in transformer.scale_],
                }
            )
    return pd.DataFrame()


def run_inference(model, df: pd.DataFrame, threshold: float) -> tuple[list[float], list[int], float]:
    # Pakai urutan kolom yang sama dengan feature_names_in_ saat training.
    ordered = df[FEATURE_COLUMNS]
    start = time.perf_counter()
    probs = model.predict_proba(ordered)[:, 1]
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    preds = (probs >= threshold).astype(int)
    return probs.tolist(), preds.tolist(), elapsed_ms


def validate_batch_df(df: pd.DataFrame, known_categories: dict[str, list[str]]) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    errors = []
    warnings = []

    if df.empty:
        return None, ["Berkas CSV tidak berisi baris data."], warnings

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        return None, [f"Kolom wajib belum ada: {', '.join(missing)}."], warnings

    cleaned = df.copy()
    for col in NUMERIC_COLUMNS:
        numeric_series = pd.to_numeric(cleaned[col], errors="coerce")
        invalid_count = int(numeric_series.isna().sum())
        if invalid_count > 0:
            errors.append(f"Kolom `{col}` memiliki {invalid_count} nilai kosong atau bukan angka.")
        cleaned[col] = numeric_series

    for col in BINARY_COLUMNS:
        if cleaned[col].notna().any():
            bad_vals = sorted(set(cleaned[col].dropna().unique()) - {0, 1})
            if bad_vals:
                errors.append(f"Kolom `{col}` hanya menerima nilai 0 atau 1. Ditemukan: {bad_vals}.")

    for col in CATEGORICAL_COLUMNS:
        if cleaned[col].isna().any():
            errors.append(f"Kolom `{col}` memiliki {int(cleaned[col].isna().sum())} nilai kosong.")
        cleaned[col] = cleaned[col].astype(str).str.strip()
        allowed = known_categories.get(col, [])
        if allowed:
            unknown = sorted(set(cleaned[col].unique()) - set(allowed))
            if unknown:
                # OneHotEncoder memakai drop='first' dan handle_unknown='ignore',
                # sehingga kategori asing terenkode sama seperti kategori referensi pertama.
                warnings.append(
                    f"Kolom `{col}` memuat kategori yang tidak dikenal model: {', '.join(unknown)}. "
                    f"Kategori tersebut akan dikodekan sebagai nol (sama seperti `{allowed[0]}`). "
                    f"Nilai valid: {', '.join(allowed)}."
                )

    if errors:
        return None, errors, warnings
    return cleaned, errors, warnings


def extract_valid_labels(df: pd.DataFrame) -> pd.Series | None:
    if "diabetes" not in df.columns:
        return None
    series = pd.to_numeric(df["diabetes"], errors="coerce")
    if series.isna().any():
        return None
    if not set(series.unique()).issubset({0, 1}):
        return None
    return series.astype(int)


def compute_metrics(y_true: pd.Series, y_pred: list[int]) -> dict[str, float]:
    return {
        "Akurasi": accuracy_score(y_true, y_pred),
        "Presisi": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
    }


def format_class(label: int) -> str:
    return "Positif diabetes (1)" if label == 1 else "Negatif diabetes (0)"


def render_single_tab(models: dict, known_categories: dict[str, list[str]], threshold: float) -> None:
    gender_options = known_categories.get("gender", list(GENDER_LABELS.keys()))
    smoking_options = known_categories.get("smoking_history", list(SMOKING_LABELS.keys()))

    with st.form("single_input_form"):
        col_left, col_right = st.columns(2)
        with col_left:
            gender = st.selectbox(
                "Jenis kelamin",
                options=gender_options,
                format_func=lambda v: GENDER_LABELS.get(v, v),
                help="Kolom model: gender",
            )
            age = st.number_input(
                "Usia (tahun)",
                min_value=0.0,
                max_value=120.0,
                value=42.0,
                step=1.0,
                help="Kolom model: age",
            )
            hypertension = st.radio(
                "Riwayat hipertensi",
                options=[0, 1],
                format_func=lambda v: "Ya (1)" if v == 1 else "Tidak (0)",
                horizontal=True,
                help="Kolom model: hypertension",
            )
            heart_disease = st.radio(
                "Riwayat penyakit jantung",
                options=[0, 1],
                format_func=lambda v: "Ya (1)" if v == 1 else "Tidak (0)",
                horizontal=True,
                help="Kolom model: heart_disease",
            )

        with col_right:
            smoking_history = st.selectbox(
                "Riwayat merokok",
                options=smoking_options,
                format_func=lambda v: SMOKING_LABELS.get(v, v),
                help="Kolom model: smoking_history",
            )
            bmi = st.number_input(
                "Indeks massa tubuh (BMI)",
                min_value=10.0,
                max_value=95.0,
                value=27.3,
                step=0.1,
                format="%.2f",
                help="Kolom model: bmi",
            )
            hba1c = st.number_input(
                "Kadar HbA1c (%)",
                min_value=3.0,
                max_value=15.0,
                value=5.5,
                step=0.1,
                format="%.1f",
                help="Kolom model: HbA1c_level",
            )
            glucose = st.number_input(
                "Kadar gula darah (mg/dL)",
                min_value=50,
                max_value=400,
                value=138,
                step=1,
                help="Kolom model: blood_glucose_level",
            )

        st.caption("Nilai awal fitur numerik dibulatkan dari rata-rata scaler di dalam model.")
        submitted = st.form_submit_button("Jalankan prediksi", type="primary")

    if submitted:
        st.session_state["last_single_input"] = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "age": float(age),
                    "hypertension": int(hypertension),
                    "heart_disease": int(heart_disease),
                    "smoking_history": smoking_history,
                    "bmi": float(bmi),
                    "HbA1c_level": float(hba1c),
                    "blood_glucose_level": float(glucose),
                }
            ]
        )

    input_df = st.session_state.get("last_single_input")
    if input_df is None:
        st.info("Isi kedelapan fitur di atas, lalu tekan Jalankan prediksi untuk melihat hasil kedua model.")
        return

    st.subheader("Hasil perbandingan")
    results = {}
    cols = st.columns(len(models))
    for col, (name, model) in zip(cols, models.items()):
        probs, preds, elapsed_ms = run_inference(model, input_df, threshold)
        prob = probs[0]
        pred = preds[0]
        results[name] = (prob, pred, elapsed_ms)

        with col:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.markdown(f"### {format_class(pred)}")
                st.progress(min(max(prob, 0.0), 1.0))
                st.metric("Probabilitas kelas 1", f"{prob * 100:.2f}%")
                st.caption(f"Ambang keputusan: {threshold:.2f} | Waktu inferensi: {elapsed_ms:.2f} ms")

    labels = [val[1] for val in results.values()]
    probs_only = [val[0] for val in results.values()]
    diff_pp = abs(probs_only[0] - probs_only[1]) * 100.0
    if len(set(labels)) == 1:
        st.success(f"Kedua model sepakat: {format_class(labels[0])}. Selisih probabilitas: {diff_pp:.2f} poin persen.")
    else:
        st.warning(f"Hasil kedua model berbeda pada ambang {threshold:.2f}. Selisih probabilitas: {diff_pp:.2f} poin persen.")

    with st.expander("Lihat input yang diuji"):
        st.dataframe(input_df, width="stretch", hide_index=True)

    st.caption("Hasil ini hanya untuk pengujian model dan bukan diagnosis medis.")


def render_batch_tab(models: dict, known_categories: dict[str, list[str]], threshold: float) -> None:
    st.write("Unggah berkas CSV yang memuat 8 kolom fitur berikut. Kolom `diabetes` (0 atau 1) bersifat opsional untuk menghitung metrik evaluasi.")

    template_buf = StringIO()
    pd.DataFrame(columns=FEATURE_COLUMNS).to_csv(template_buf, index=False)
    st.download_button(
        label="Unduh template CSV",
        data=template_buf.getvalue(),
        file_name="template_uji_diabetes.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Unggah berkas CSV", type=["csv"])
    if uploaded is None:
        st.info(
            "Belum ada berkas yang diunggah. Pastikan CSV berisi kolom: "
            + ", ".join(f"`{c}`" for c in FEATURE_COLUMNS)
            + ". Nilai valid `gender`: "
            + ", ".join(f"`{v}`" for v in known_categories.get("gender", []))
            + ". Nilai valid `smoking_history`: "
            + ", ".join(f"`{v}`" for v in known_categories.get("smoking_history", []))
            + "."
        )
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Gagal membaca berkas CSV: {exc}. Pastikan format dan pemisah kolom sudah benar.")
        return

    cleaned_df, errors, warnings = validate_batch_df(raw_df, known_categories)
    for msg in warnings:
        st.warning(msg)
    if errors:
        for msg in errors:
            st.error(msg)
        return

    with st.spinner("Menjalankan inferensi kedua model pada data CSV..."):
        output_df = cleaned_df[FEATURE_COLUMNS].copy()
        y_true = extract_valid_labels(raw_df)
        if y_true is not None:
            output_df["diabetes"] = y_true.values

        summary_rows = []
        metric_rows = []
        pred_columns = {}
        for name, model in models.items():
            short = "rf" if "Random Forest" in name else "xgb"
            probs, preds, elapsed_ms = run_inference(model, cleaned_df, threshold)
            output_df[f"prob_{short}"] = [round(p, 6) for p in probs]
            output_df[f"pred_{short}"] = preds
            pred_columns[name] = preds

            pos_count = sum(preds)
            summary_rows.append(
                {
                    "Model": name,
                    "Prediksi positif (1)": pos_count,
                    "Prediksi negatif (0)": len(preds) - pos_count,
                    "Waktu inferensi (ms)": round(elapsed_ms, 2),
                }
            )
            if y_true is not None:
                metrics = compute_metrics(y_true, preds)
                metric_rows.append({"Model": name, **{k: round(v, 4) for k, v in metrics.items()}})

    pred_lists = list(pred_columns.values())
    agree_series = [int(a == b) for a, b in zip(pred_lists[0], pred_lists[1])]
    output_df["sepakat"] = ["Ya" if flag == 1 else "Tidak" for flag in agree_series]

    st.subheader(f"Ringkasan ({len(output_df)} baris)")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
    st.write(f"Kesepakatan kedua model: {sum(agree_series)} dari {len(agree_series)} baris ({sum(agree_series) / len(agree_series) * 100:.1f}%).")

    if metric_rows:
        st.subheader("Evaluasi terhadap kolom label diabetes")
        st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)
    elif "diabetes" in raw_df.columns:
        st.caption("Kolom `diabetes` ditemukan, tetapi berisi nilai di luar 0/1 atau kosong sehingga metrik evaluasi tidak dihitung.")

    st.subheader("Pratinjau hasil")
    st.dataframe(output_df.head(50), width="stretch", hide_index=True)
    if len(output_df) > 50:
        st.caption("Pratinjau dibatasi 50 baris pertama. Seluruh baris tersedia di file unduhan.")

    result_buf = StringIO()
    output_df.to_csv(result_buf, index=False)
    st.download_button(
        label="Unduh hasil CSV",
        data=result_buf.getvalue(),
        file_name="hasil_inferensi_diabetes.csv",
        mime="text/csv",
        type="primary",
    )


def render_model_details(models: dict, known_categories: dict[str, list[str]]) -> None:
    st.write("Informasi di bawah dibaca langsung dari kedua file `.joblib` dan lingkungan Python yang berjalan.")

    overview_rows = []
    for name, model in models.items():
        filename = MODEL_SPECS[name]
        size_mb = (MODEL_DIR / filename).stat().st_size / (1024 * 1024)
        step_summary = " -> ".join(f"{step_name} ({type(step_obj).__name__})" for step_name, step_obj in model.steps)
        est = model.steps[-1][1]
        params = est.get_params()
        key_params = {
            k: params[k]
            for k in ["n_estimators", "max_depth", "learning_rate"]
            if k in params and params[k] is not None
        }
        overview_rows.append(
            {
                "Model": name,
                "Berkas": filename,
                "Ukuran (MB)": round(size_mb, 2),
                "Langkah pipeline": step_summary,
                "Parameter utama": ", ".join(f"{k}={v}" for k, v in key_params.items()),
            }
        )
    st.dataframe(pd.DataFrame(overview_rows), width="stretch", hide_index=True)

    first_model = next(iter(models.values()))
    col_num, col_cat = st.columns(2)
    with col_num:
        st.subheader("Statistik StandardScaler")
        st.dataframe(get_scaler_stats(first_model), width="stretch", hide_index=True)
    with col_cat:
        st.subheader("Kategori valid OneHotEncoder")
        cat_rows = [
            {"Fitur": col, "Nilai yang dikenali": ", ".join(vals)}
            for col, vals in known_categories.items()
        ]
        st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)

    st.caption(
        f"Versi pustaka aktif: scikit-learn {sklearn.__version__}, "
        f"imbalanced-learn {imblearn.__version__}, xgboost {xgboost.__version__}."
    )


def main() -> None:
    st.set_page_config(
        page_title="Pengujian Model Prediksi Diabetes",
        layout="centered",
    )

    st.title("Pengujian Model Prediksi Diabetes")
    st.write("Bandingkan keluaran model Random Forest dan XGBoost untuk satu data atau satu berkas CSV.")

    models, load_errors = load_models()
    if load_errors:
        for err in load_errors:
            st.error(err)
        st.stop()

    known_categories = get_encoder_categories(next(iter(models.values())))

    threshold = st.slider(
        "Ambang keputusan kelas positif (diabetes = 1)",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Probabilitas kelas 1 di atas atau sama dengan nilai ini diklasifikasikan sebagai positif diabetes (1).",
    )

    tab_single, tab_batch, tab_info = st.tabs(["Input tunggal", "Batch CSV", "Detail model"])
    with tab_single:
        render_single_tab(models, known_categories, threshold)
    with tab_batch:
        render_batch_tab(models, known_categories, threshold)
    with tab_info:
        render_model_details(models, known_categories)


if __name__ == "__main__":
    main()
