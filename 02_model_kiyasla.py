import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix
)
from autogluon.tabular import TabularPredictor
from tpot import TPOTClassifier

warnings.filterwarnings("ignore")
os.makedirs("grafikler", exist_ok=True)


def metrik_hesapla(model_adi, y_true, y_pred, y_prob, sure):
    return {
        "Model": model_adi,
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4) if y_prob is not None else np.nan,
        "Egitim_Suresi_sn": round(sure, 2)
    }


def main():
    print("1. Veri seti yükleniyor...")
    df = pd.read_csv("kc1_dataset.csv")
    target_col = df.columns[-1]

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Hatalı/Hatasız oranını korumak için stratify=y kullanıyoruz
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    sonuclar = []
    cm_dict = {}

    # ---------------------------------------------------------
    # MODEL 1: Klasik ML (Random Forest - Baseline)
    # ---------------------------------------------------------
    print("\n2. Klasik ML (Random Forest) eğitiliyor...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf.fit(X_train, y_train)
    rf_sure = time.time() - t0

    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    sonuclar.append(metrik_hesapla("Random Forest (Klasik ML)", y_test, rf_pred, rf_prob, rf_sure))
    cm_dict["Random Forest"] = confusion_matrix(y_test, rf_pred)

    # ---------------------------------------------------------
    # MODEL 2: AutoGluon (AutoML)
    # ---------------------------------------------------------
    print("\n3. AutoGluon eğitiliyor (maksimum 60 saniye)...")
    train_ag = pd.concat([X_train, y_train], axis=1)
    test_ag = pd.concat([X_test, y_test], axis=1)

    t0 = time.time()
    predictor = TabularPredictor(
        label=target_col,
        eval_metric="f1",
        path="autogluon_models",
        verbosity=1
    ).fit(train_ag, time_limit=60, presets="medium_quality")
    ag_sure = time.time() - t0

    ag_pred = predictor.predict(X_test)
    ag_prob = predictor.predict_proba(X_test)[1]
    sonuclar.append(metrik_hesapla("AutoGluon (AutoML)", y_test, ag_pred, ag_prob, ag_sure))
    cm_dict["AutoGluon"] = confusion_matrix(y_test, ag_pred)

    # Özellik önem derecelerini (Feature Importance) çıkar
    print("AutoGluon özellik önem dereceleri hesaplanıyor...")
    fi_df = predictor.feature_importance(test_ag).reset_index()
    fi_df.rename(columns={"index": "Metrik"}, inplace=True)

    # ---------------------------------------------------------
    # MODEL 3: TPOT (Genetik Programlama Tabanlı AutoML)
    # ---------------------------------------------------------
    print("\n4. TPOT eğitiliyor (Windows uyumlu tek çekirdek modunda, ~1-2 dk)...")
    t0 = time.time()
    tpot = TPOTClassifier(
        generations=3,
        population_size=15,
        random_state=42,
        n_jobs=1
    )
    tpot.fit(X_train, y_train)
    tpot_sure = time.time() - t0

    tpot_pred = tpot.predict(X_test)
    try:
        tpot_prob = tpot.predict_proba(X_test)[:, 1]
    except Exception:
        tpot_prob = None

    sonuclar.append(metrik_hesapla("TPOT (AutoML)", y_test, tpot_pred, tpot_prob, tpot_sure))
    cm_dict["TPOT"] = confusion_matrix(y_test, tpot_pred)

    # ---------------------------------------------------------
    # SONUÇ TABLOSU
    # ---------------------------------------------------------
    sonuc_df = pd.DataFrame(sonuclar)
    sonuc_df.to_csv("sonuclar_tablosu.csv", index=False)

    print("\n" + "=" * 70)
    print("KARŞILAŞTIRMALI PERFORMANS SONUÇLARI")
    print("=" * 70)
    print(sonuc_df.to_string(index=False))
    print("=" * 70)

    # ---------------------------------------------------------
    # GRAFİK 1: Model Performans Kıyaslaması
    # ---------------------------------------------------------
    sns.set_theme(style="whitegrid")
    metrikler = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    melted = sonuc_df.melt(id_vars="Model", value_vars=metrikler, var_name="Metrik", value_name="Skor")

    plt.figure(figsize=(11, 6))
    ax = sns.barplot(data=melted, x="Metrik", y="Skor", hue="Model", palette="viridis")
    plt.title("Yazılım Hata Tahminleme: Klasik ML vs AutoML Performans Kıyaslaması (NASA KC1)", fontsize=13, fontweight="bold")
    plt.ylim(0, 1.05)
    plt.ylabel("Skor")
    plt.xlabel("")
    plt.legend(title="Modeller", loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig("grafikler/01_model_kiyaslama.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # GRAFİK 2: Confusion Matrix Karşılaştırması
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (isim, cm) in zip(axes, cm_dict.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Temiz (0)", "Hatalı (1)"],
                    yticklabels=["Temiz (0)", "Hatalı (1)"])
        ax.set_title(isim, fontsize=12, fontweight="bold")
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek")
    plt.suptitle("Modellerin Hata Matrisleri (Confusion Matrix)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("grafikler/02_confusion_matrices.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # GRAFİK 3: En Önemli 10 Yazılım Metriği (AutoGluon)
    # ---------------------------------------------------------
    top10 = fi_df.head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top10, x="importance", y="Metrik", palette="magma")
    plt.title("Yazılım Hata Tahmininde En Etkili 10 Kod Metriği (AutoGluon)", fontsize=13, fontweight="bold")
    plt.xlabel("Önem Skoru (Permutation Importance)")
    plt.ylabel("Yazılım Metriği")
    plt.tight_layout()
    plt.savefig("grafikler/03_feature_importance.png", dpi=300)
    plt.close()

    print("\nTüm işlemler tamamlandı! Grafikler 'grafikler/' klasörüne, tablo 'sonuclar_tablosu.csv' dosyasına kaydedildi.")


if __name__ == "__main__":
    main()