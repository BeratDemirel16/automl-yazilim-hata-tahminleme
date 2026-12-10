import pandas as pd
from sklearn.datasets import fetch_openml

def veri_hazirla():
    print("NASA KC1 yazılım hata veri seti indiriliyor...")
    # OpenML üzerinden resmi NASA KC1 veri setini çekiyoruz
    dataset = fetch_openml(name="kc1", version=1, as_frame=True)
    df = dataset.frame

    # Hedef sütunu (defects) 1 (Hatalı) ve 0 (Hatasız) olarak düzenle
    target_col = df.columns[-1]
    df[target_col] = df[target_col].astype(str).str.lower().map({'true': 1, 'false': 0})

    # Eksik değer varsa temizle
    eksik_sayisi = df.isnull().sum().sum()
    if eksik_sayisi > 0:
        df = df.dropna()
        print(f"{eksik_sayisi} adet eksik değer temizlendi.")

    # CSV olarak kaydet
    df.to_csv("kc1_dataset.csv", index=False)
    
    print("\n--- VERİ SETİ ÖZETİ ---")
    print(f"Toplam Modül (Satır) Sayısı : {df.shape[0]}")
    print(f"Yazılım Metriği (Sütun)     : {df.shape[1] - 1}")
    print("\nHata Dağılımı (0: Temiz, 1: Hatalı):")
    print(df[target_col].value_counts())
    print("\nVeri seti 'kc1_dataset.csv' olarak kaydedildi!")

if __name__ == "__main__":
    veri_hazirla()