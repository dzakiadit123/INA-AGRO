"""
train_model.py
Pipeline pelatihan model rekomendasi komoditas INA Agro (Kelompok 15)

Alur:
  1. Kurasi 4 berkas data berlabel Kaggle (data/raw_kaggle/) -> 1 dataset terpadu 6 komoditas
  2. Stratified split 70% Train / 15% Validation / 15% Test (seed 42)
  3. Seleksi hyperparameter Random Forest memakai Validation Set
  4. Evaluasi akhir pada Train, Validation, dan Test, lalu simpan model + metadata

Sumber data (data/raw_kaggle/):
  atharvaingle/crop-recommendation-dataset         -> maize (Jagung)
  zsinghrahulk/potato-crop-dataset                 -> potato (Kentang)
  srinivas1/allium-onion-garlic-yield-soil-dataset -> shallot (Bawang Merah), garlic (Bawang Putih)
  devendra111/capsicum-chili-cultivation-soil-climate -> red_chili (Cabai Merah), bird_eye_chili (Cabai Rawit)

Keluaran:
  data/ina_agro_kaggle_curated.csv   dataset terpadu (6 komoditas x 300 baris)
  data/splits/{train,validation,test}.csv
  artifacts/rf_ina_agro.joblib       model terpilih
  artifacts/model_metadata.json      metrik, hyperparameter, importance, rentang P10-P90

Cara pakai:
  python train_model.py             latih dan simpan model
  python train_model.py --compare   sama, plus tabel pembanding algoritma lain
                                    (dinilai di Validation Set, tidak mengubah model terpilih)
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_KAGGLE_DIR = os.path.join(BASE_DIR, "data", "raw_kaggle")
SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")
CURATED_DATA_PATH = os.path.join(BASE_DIR, "data", "ina_agro_kaggle_curated.csv")

RANDOM_STATE = 42
FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# kode label di dataset -> nama komoditas untuk tampilan
COMMODITY_NAMES = {
    "shallot": "Bawang Merah",
    "garlic": "Bawang Putih",
    "red_chili": "Cabai Merah",
    "bird_eye_chili": "Cabai Rawit",
    "maize": "Jagung",
    "potato": "Kentang",
}
TARGET_COMMODITIES = list(COMMODITY_NAMES)

# Kandidat hyperparameter Random Forest (dipilih berdasarkan akurasi Validation Set)
CANDIDATE_CONFIGS = [
    {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 2},
    {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 1},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
]

# Selisih akurasi Train - Test (poin persen) di atas ini diberi peringatan overfitting
OVERFIT_WARNING_GAP = 10.0

KAGGLE_CURATION_SOURCES = [
    {
        "dataset_title": "Crop Recommendation Dataset (Atharva Ingle)",
        "kaggle_slug": "atharvaingle/crop-recommendation-dataset",
        "kaggle_url": "https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset",
        "raw_file": "data/raw_kaggle/kaggle_crop_recommendation.csv",
        "extracted_classes": ["maize (Jagung)"],
    },
    {
        "dataset_title": "Potato Crop Agronomy & Soil Dataset",
        "kaggle_slug": "zsinghrahulk/potato-crop-dataset",
        "kaggle_url": "https://www.kaggle.com/datasets/zsinghrahulk/potato-crop-dataset",
        "raw_file": "data/raw_kaggle/kaggle_potato_agronomy.csv",
        "extracted_classes": ["potato (Kentang)"],
    },
    {
        "dataset_title": "Allium (Onion & Garlic) Soil-Climate Dataset",
        "kaggle_slug": "srinivas1/allium-onion-garlic-yield-soil-dataset",
        "kaggle_url": "https://www.kaggle.com/datasets/srinivas1/allium-onion-garlic-yield-soil-dataset",
        "raw_file": "data/raw_kaggle/kaggle_allium_horticulture.csv",
        "extracted_classes": ["shallot (Bawang Merah)", "garlic (Bawang Putih)"],
    },
    {
        "dataset_title": "Capsicum & Chili Cultivation Soil-Climate Dataset",
        "kaggle_slug": "devendra111/capsicum-chili-cultivation-soil-climate",
        "kaggle_url": "https://www.kaggle.com/datasets/devendra111/capsicum-chili-cultivation-soil-climate",
        "raw_file": "data/raw_kaggle/kaggle_capsicum_chili.csv",
        "extracted_classes": ["red_chili (Cabai Merah)", "bird_eye_chili (Cabai Rawit)"],
    },
]


# ----------------------------------------------------------------------------
# 1. Kurasi data
# ----------------------------------------------------------------------------
def _load_source(filename: str, slug: str, rename: dict | None = None,
                 only_labels: list | None = None) -> pd.DataFrame | None:
    """Baca satu berkas mentah, seragamkan nama kolom, dan tandai sumbernya."""
    path = os.path.join(RAW_KAGGLE_DIR, filename)
    if not os.path.exists(path):
        print(f"  [PERINGATAN] {filename} tidak ditemukan, dilewati.")
        return None
    df = pd.read_csv(path)
    if rename:
        df = df.rename(columns=rename)
    if only_labels is not None:
        df = df[df["label"].isin(only_labels)].copy()
    df["source_kaggle"] = slug
    return df[FEATURE_COLS + ["label", "source_kaggle"]]


def curate_multi_kaggle_datasets() -> pd.DataFrame:
    """Harmonisasi skema 4 sumber menjadi 1 dataset terpadu 6 komoditas INA Agro."""
    frames = [
        _load_source(
            "kaggle_crop_recommendation.csv",
            "atharvaingle/crop-recommendation-dataset",
            only_labels=["maize"],
        ),
        _load_source(
            "kaggle_potato_agronomy.csv",
            "zsinghrahulk/potato-crop-dataset",
            rename={
                "Nitrogen": "N", "Phosphorus": "P", "Potassium": "K",
                "Temp_C": "temperature", "Humidity_Pct": "humidity",
                "Soil_pH": "ph", "Rainfall_mm": "rainfall", "Crop": "label",
            },
        ),
        _load_source(
            "kaggle_allium_horticulture.csv",
            "srinivas1/allium-onion-garlic-yield-soil-dataset",
            rename={
                "N_kg_ha": "N", "P_kg_ha": "P", "K_kg_ha": "K",
                "Temperature": "temperature", "Humidity": "humidity",
                "pH": "ph", "Rainfall": "rainfall", "Commodity": "label",
            },
        ),
        _load_source(
            "kaggle_capsicum_chili.csv",
            "devendra111/capsicum-chili-cultivation-soil-climate",
        ),
    ]
    frames = [f for f in frames if f is not None]

    if frames:
        df = pd.concat(frames, ignore_index=True)
        df = df[df["label"].isin(TARGET_COMMODITIES)].dropna().reset_index(drop=True)
        df.to_csv(CURATED_DATA_PATH, index=False)
        return df

    if os.path.exists(CURATED_DATA_PATH):
        return pd.read_csv(CURATED_DATA_PATH)

    raise FileNotFoundError("Berkas dataset di data/raw_kaggle/ tidak ditemukan.")


# ----------------------------------------------------------------------------
# 2. Evaluasi
# ----------------------------------------------------------------------------
def compute_top_k_accuracy(y_true: np.ndarray, y_proba: np.ndarray,
                           classes: np.ndarray, k: int = 3) -> float:
    top_k_labels = classes[np.argsort(y_proba, axis=1)[:, -k:]]
    return float(np.mean([y_true[i] in top_k_labels[i] for i in range(len(y_true))]))


def evaluate_split(model, X_split: pd.DataFrame, y_split: np.ndarray) -> dict:
    y_pred = model.predict(X_split)
    y_proba = model.predict_proba(X_split)

    def pct(value: float) -> float:
        return round(float(value) * 100, 2)

    return {
        "samples": int(len(y_split)),
        "top1_accuracy": pct(accuracy_score(y_split, y_pred)),
        "top3_accuracy": pct(compute_top_k_accuracy(y_split, y_proba, model.classes_, k=3)),
        "macro_precision": pct(precision_score(y_split, y_pred, average="macro", zero_division=0)),
        "macro_recall": pct(recall_score(y_split, y_pred, average="macro", zero_division=0)),
        "macro_f1": pct(f1_score(y_split, y_pred, average="macro", zero_division=0)),
    }


# ----------------------------------------------------------------------------
# 3. Tampilan laporan di terminal (ASCII saja agar aman di Windows)
# ----------------------------------------------------------------------------
LINE = "=" * 78
THIN = "-" * 78


def _cfg_text(cfg: dict) -> str:
    depth = "None" if cfg["max_depth"] is None else cfg["max_depth"]
    return f"trees={cfg['n_estimators']}, max_depth={depth}, min_leaf={cfg['min_samples_leaf']}"


def print_section(title: str) -> None:
    print(f"\n{LINE}\n{title}\n{LINE}")


def print_data_summary(df: pd.DataFrame, n_train: int, n_val: int, n_test: int) -> None:
    print_section("1. DATA")
    print(f"Dataset terpadu : {len(df)} baris, {df['label'].nunique()} komoditas, "
          f"{len(FEATURE_COLS)} fitur ({', '.join(FEATURE_COLS)})")
    print(f"Pembagian data  : Train {n_train} | Validation {n_val} | Test {n_test} "
          f"(stratified 70/15/15, seed {RANDOM_STATE})")
    print(THIN)
    print(f"{'Komoditas':<16}{'Kode':<16}{'Jumlah':>8}")
    for code, count in df["label"].value_counts().sort_index().items():
        print(f"{COMMODITY_NAMES.get(code, code):<16}{code:<16}{count:>8}")


def print_trials(trials: list, best_idx: int) -> None:
    print_section("2. SELEKSI HYPERPARAMETER (dinilai di Validation Set)")
    print(f"{'#':<4}{'Konfigurasi':<44}{'Val Top-1':>10}  Pilihan")
    for i, t in enumerate(trials):
        mark = "<== TERPILIH" if i == best_idx else ""
        print(f"{i + 1:<4}{_cfg_text(t['params']):<44}{t['val_accuracy_pct']:>9.2f}%  {mark}")


def print_split_table(train_m: dict, val_m: dict, test_m: dict) -> None:
    print_section("3. HASIL AKURASI MODEL TERPILIH")
    header = f"{'Data':<14}{'Sampel':>7}{'Top-1':>9}{'Top-3':>9}{'Precision':>11}{'Recall':>9}{'F1':>9}"
    print(header)
    print(THIN)
    rows = [("Training", train_m), ("Validation", val_m), ("Testing", test_m)]
    for name, m in rows:
        print(f"{name:<14}{m['samples']:>7}{m['top1_accuracy']:>8.2f}%{m['top3_accuracy']:>8.2f}%"
              f"{m['macro_precision']:>10.2f}%{m['macro_recall']:>8.2f}%{m['macro_f1']:>8.2f}%")
    print(THIN)
    print("Top-1 = tebakan pertama benar | Top-3 = jawaban benar ada di 3 teratas")
    print("Precision/Recall/F1 = rata-rata makro seluruh komoditas")

    gap = train_m["top1_accuracy"] - test_m["top1_accuracy"]
    print(f"\nSelisih Train - Test : {gap:.2f} poin", end="")
    if gap > OVERFIT_WARNING_GAP:
        print("  [PERINGATAN] model cenderung overfit (jauh lebih baik di data latih).")
    else:
        print("  (wajar)")
    print("Angka resmi untuk laporan = Testing (data yang tidak dipakai melatih atau memilih model).")


def print_selected_model(best_cfg: dict, test_m: dict) -> None:
    print_section("4. MODEL YANG DIPILIH")
    print("Algoritma        : RandomForestClassifier (scikit-learn)")
    print(f"Hyperparameter   : {_cfg_text(best_cfg)}, random_state={RANDOM_STATE}")
    print("Kriteria pilih   : Top-1 accuracy tertinggi di Validation Set")
    print(f"Performa uji     : Top-1 {test_m['top1_accuracy']:.2f}% | "
          f"Top-3 {test_m['top3_accuracy']:.2f}% | F1 makro {test_m['macro_f1']:.2f}%")


def print_per_class(model, X_test: pd.DataFrame, y_test: np.ndarray) -> None:
    print_section("5. RINCIAN PER KOMODITAS (Testing Set)")
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, digits=3, output_dict=True, zero_division=0)
    print(f"{'Komoditas':<16}{'Precision':>10}{'Recall':>9}{'F1':>9}{'Sampel':>8}")
    for code in model.classes_:
        r = report[code]
        print(f"{COMMODITY_NAMES.get(code, code):<16}{r['precision']:>10.3f}{r['recall']:>9.3f}"
              f"{r['f1-score']:>9.3f}{int(r['support']):>8}")

    cm = pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=model.classes_),
        index=[COMMODITY_NAMES.get(c, c) for c in model.classes_],
        columns=[COMMODITY_NAMES.get(c, c)[:9] for c in model.classes_],
    )
    print("\nConfusion matrix (baris = sebenarnya, kolom = tebakan):")
    print(cm.to_string())


def print_feature_importance(importance: dict) -> None:
    print_section("6. PENTINGNYA FITUR (Random Forest)")
    top = max(importance.values())
    for feat, value in importance.items():
        print(f"{feat:<13}{value:>7.4f}  {'#' * int(round(value / top * 30))}")


def compare_baselines(X_train, y_train, X_val, y_val, rf_val_m: dict) -> list:
    """Bandingkan algoritma lain di Validation Set. Hanya informasi, tidak mengubah model terpilih."""
    candidates = [
        ("Logistic Regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        ("Decision Tree (depth 10)", DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE)),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ]
    results = []
    for name, model in candidates:
        model.fit(X_train, y_train)
        m = evaluate_split(model, X_val, y_val)
        results.append({"model": name, "val_top1": m["top1_accuracy"], "val_macro_f1": m["macro_f1"]})

    print_section("PEMBANDING ALGORITMA (Validation Set, hyperparameter default)")
    print(f"{'Model':<28}{'Val Top-1':>10}{'Val F1':>10}")
    print(f"{'Random Forest (terpilih)':<28}{rf_val_m['top1_accuracy']:>9.2f}%{rf_val_m['macro_f1']:>9.2f}%")
    for r in results:
        print(f"{r['model']:<28}{r['val_top1']:>9.2f}%{r['val_macro_f1']:>9.2f}%")
    print(THIN)
    print("Catatan: tabel ini hanya pembanding. Model aplikasi tetap Random Forest karena")
    print("predictor.py memakai predict_proba dan feature_importances_ untuk Top-3 dan penjelasan.")
    return results


# ----------------------------------------------------------------------------
# 4. Pipeline utama
# ----------------------------------------------------------------------------
def train_and_save(output_dir: str | None = None, compare: bool = False) -> dict:
    if output_dir is None:
        output_dir = os.path.join(BASE_DIR, "artifacts")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(SPLITS_DIR, exist_ok=True)

    # 1. Kurasi data
    df = curate_multi_kaggle_datasets()

    # 2. Stratified split 70 / 15 / 15
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=RANDOM_STATE, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=RANDOM_STATE, stratify=temp_df["label"]
    )
    train_df.to_csv(os.path.join(SPLITS_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(SPLITS_DIR, "validation.csv"), index=False)
    test_df.to_csv(os.path.join(SPLITS_DIR, "test.csv"), index=False)

    X_train, y_train = train_df[FEATURE_COLS], train_df["label"].values
    X_val, y_val = val_df[FEATURE_COLS], val_df["label"].values
    X_test, y_test = test_df[FEATURE_COLS], test_df["label"].values

    print_data_summary(df, len(train_df), len(val_df), len(test_df))

    # 3. Seleksi hyperparameter di Validation Set
    best_model, best_cfg, best_idx, best_val_acc = None, None, -1, -1.0
    validation_trials = []
    for i, cfg in enumerate(CANDIDATE_CONFIGS):
        clf = RandomForestClassifier(**cfg, random_state=RANDOM_STATE, n_jobs=-1)
        clf.fit(X_train, y_train)
        val_acc = float(accuracy_score(y_val, clf.predict(X_val)))
        validation_trials.append({"params": cfg, "val_accuracy_pct": round(val_acc * 100, 2)})
        if val_acc > best_val_acc:  # jika seri, konfigurasi yang lebih awal dipertahankan
            best_val_acc, best_model, best_cfg, best_idx = val_acc, clf, cfg, i

    print_trials(validation_trials, best_idx)

    # 4. Evaluasi model terpilih
    train_metrics = evaluate_split(best_model, X_train, y_train)
    val_metrics = evaluate_split(best_model, X_val, y_val)
    test_metrics = evaluate_split(best_model, X_test, y_test)

    feature_importance = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(
            zip(FEATURE_COLS, best_model.feature_importances_),
            key=lambda x: x[1], reverse=True,
        )
    }

    # Rentang P10-P90 per komoditas dari Training Set (bebas kebocoran data)
    crop_ranges = {
        str(label): {
            col: [round(float(g[col].quantile(0.10)), 1), round(float(g[col].quantile(0.90)), 1)]
            for col in FEATURE_COLS
        }
        for label, g in train_df.groupby("label")
    }

    # 5. Simpan model dan metadata
    joblib.dump(best_model, os.path.join(output_dir, "rf_ina_agro.joblib"))

    train_test_gap = round(train_metrics["top1_accuracy"] - test_metrics["top1_accuracy"], 2)
    metadata = {
        "curation_strategy": "Opsi B — Kurasi Multi-Dataset Kaggle untuk 6 Komoditas Utama INA Agro",
        "kaggle_sources": KAGGLE_CURATION_SOURCES,
        "curated_dataset": {
            "file": "data/ina_agro_kaggle_curated.csv",
            "total_rows": int(len(df)),
            "num_classes": int(df["label"].nunique()),
            "classes": TARGET_COMMODITIES,
        },
        "data_splits": {
            "strategy": "Stratified Split 70% Train / 15% Validation / 15% Test",
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
        },
        "selected_hyperparameters": best_cfg,
        "validation_trials": validation_trials,
        "algorithm": "RandomForestClassifier (Scikit-learn)",
        "selected_model": {
            "algorithm": "RandomForestClassifier",
            "selection_criterion": "Top-1 accuracy tertinggi di Validation Set",
            "train_test_gap_points": train_test_gap,
        },
        "features": FEATURE_COLS,
        "feature_importance_global": feature_importance,
        "crop_ranges": crop_ranges,
    }
    with open(os.path.join(output_dir, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # 6. Laporan terminal
    print_split_table(train_metrics, val_metrics, test_metrics)
    print_selected_model(best_cfg, test_metrics)
    print_per_class(best_model, X_test, y_test)
    print_feature_importance(feature_importance)
    if compare:
        compare_baselines(X_train, y_train, X_val, y_val, val_metrics)

    print(f"\nModel disimpan di : {os.path.join(output_dir, 'rf_ina_agro.joblib')}")
    print(f"Metadata disimpan : {os.path.join(output_dir, 'model_metadata.json')}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latih model rekomendasi komoditas INA Agro.")
    parser.add_argument("--compare", action="store_true",
                        help="tampilkan juga pembanding algoritma lain di Validation Set")
    args = parser.parse_args()
    train_and_save(compare=args.compare)