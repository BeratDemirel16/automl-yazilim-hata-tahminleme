import os
import webbrowser
from threading import Timer
import pandas as pd
from flask import Flask, render_template, request, jsonify
from autogluon.tabular import TabularPredictor

app = Flask(__name__, static_folder="grafikler")

print("Veri seti ve eğitilmiş AutoGluon modeli yükleniyor...")
df = pd.read_csv("kc1_dataset.csv")
target_col = df.columns[-1]
feature_cols = [c for c in df.columns if c != target_col]

predictor = TabularPredictor.load("autogluon_models")
sonuclar_df = pd.read_csv("sonuclar_tablosu.csv")

# Hatası 0 olan ve satırı en az olan gerçek temiz modülü seçiyoruz
ornek_temiz = df[(df[target_col] == 0)].sort_values(by='loc').iloc[0][feature_cols].to_dict()
ornek_hatali = df[df[target_col] == 1].iloc[0][feature_cols].to_dict()


@app.route("/")
def index():
    return render_template(
        "index.html",
        feature_cols=feature_cols,
        sonuclar=sonuclar_df.to_dict(orient="records"),
        ornek_temiz=ornek_temiz,
        ornek_hatali=ornek_hatali
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    input_df = pd.DataFrame([data])
    for col in feature_cols:
        input_df[col] = float(input_df[col])

    pred = int(predictor.predict(input_df).iloc[0])
    probs = predictor.predict_proba(input_df)
    hata_olasiligi = round(float(probs[1].iloc[0]) * 100, 2)

    return jsonify({
        "tahmin": pred,
        "hata_olasiligi": hata_olasiligi,
        "durum": "YÜKSEK HATA RİSKİ (DEFECTIVE)" if pred == 1 else "TEMİZ MODÜL (CLEAN)"
    })


def tarayici_ac():
    webbrowser.open_new("http://127.0.0.1:5000")


if __name__ == "__main__":
    Timer(1.5, tarayici_ac).start()
    app.run(debug=False, port=5000)