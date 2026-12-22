# U-Net Adım 1 - Veri hazırlama
# Ön işleme (yeşil kanal + CLAHE + normalizasyon) ve FOV içinden 64x64 yama (patch) çıkarma.
# Yamalar sayesinde 15 görüntüden binlerce eğitim örneği elde edilir.

import os
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

KLASOR = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.join(KLASOR, "data", "DRIVE", "training")
SONUC = os.path.join(KLASOR, "results", "unet")
YAMA = 64            # yama boyutu
YAMA_SAYISI = 1000   # görüntü başına yama


# data/bolme.txt -> eğitim ve test görüntü numaraları
def bolmeyi_oku():
    egitim, test = [], []
    with open(os.path.join(KLASOR, "data", "bolme.txt"), encoding="utf-8") as f:
        for satir in f:
            if satir.startswith("egitim:"):
                egitim = [int(x) for x in satir.split(":")[1].split()]
            elif satir.startswith("test:"):
                test = [int(x) for x in satir.split(":")[1].split()]
    return egitim, test


# Ön işleme: yeşil kanal -> CLAHE -> [0,1] aralığına ölçekleme (klasik yöntemle aynı)
def goruntu_hazirla(renkli_rgb):
    yesil = np.ascontiguousarray(renkli_rgb[:, :, 1])
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(yesil).astype(np.float32) / 255.0


# Görüntü, ikili etiket ve FOV maskesi (cv2 Türkçe karakterli yolu okuyamadığı için PIL)
def goruntu_yukle(no):
    renkli = np.array(Image.open(os.path.join(VERI, "images", f"{no}_training.tif")).convert("RGB"))
    etiket = np.array(Image.open(os.path.join(VERI, "1st_manual", f"{no}_manual1.gif"))) > 127
    alan = np.array(Image.open(os.path.join(VERI, "mask", f"{no}_training_mask.gif"))) > 127
    return goruntu_hazirla(renkli), etiket.astype(np.float32), alan


# FOV içinde rastgele konumlardan yama kesme (görüntü ve etiket aynı konumdan)
def yamalari_kes(goruntu, etiket, alan, adet, rng):
    h, w = goruntu.shape
    yarim = YAMA // 2
    ys, xs = np.where(alan[yarim:h - yarim, yarim:w - yarim])
    secim = rng.choice(len(ys), adet, replace=False)
    X, Y = [], []
    for i in secim:
        y, x = ys[i], xs[i]
        X.append(goruntu[y:y + YAMA, x:x + YAMA])
        Y.append(etiket[y:y + YAMA, x:x + YAMA])
    return np.array(X)[..., None], np.array(Y)[..., None]


def egitim_yamalari(numaralar, adet=YAMA_SAYISI, tohum=42):
    rng = np.random.default_rng(tohum)
    X, Y = [], []
    for no in numaralar:
        g, e, a = goruntu_yukle(no)
        x, y = yamalari_kes(g, e, a, adet, rng)
        X.append(x); Y.append(y)
    return np.concatenate(X), np.concatenate(Y)


if __name__ == "__main__":
    os.makedirs(SONUC, exist_ok=True)
    egitim, test = bolmeyi_oku()
    print("Eğitim görüntüleri:", egitim)
    print("Test görüntüleri  :", test, "(bu adımda kullanılmıyor)")

    X, Y = egitim_yamalari(egitim)
    print(f"\nToplam yama: {len(X)}  (her biri {YAMA}x{YAMA} piksel)")
    print(f"Yama dizisinin boyutu: {X.shape}")
    print(f"Piksel değerleri: en küçük {X.min():.2f}, en büyük {X.max():.2f}")
    print(f"Yamalardaki damar pikseli oranı: %{100 * Y.mean():.1f}")   # sınıf dengesizliği (~%12 damar)

    # Örnek yamalar ve etiketleri
    rng = np.random.default_rng(0)
    sec = rng.choice(len(X), 6, replace=False)
    fig, ax = plt.subplots(2, 6, figsize=(14, 5))
    for j, i in enumerate(sec):
        ax[0, j].imshow(X[i, ..., 0], cmap="gray"); ax[0, j].set_title(f"Yama {i}")
        ax[1, j].imshow(Y[i, ..., 0], cmap="gray"); ax[1, j].set_title("Damar etiketi")
        ax[0, j].axis("off"); ax[1, j].axis("off")
    plt.suptitle("Üst: modele gösterilecek yama   |   Alt: uzmanın çizdiği damarlar (beyaz)")
    plt.tight_layout()
    yol = os.path.join(SONUC, "unet_adim1_yamalar.png")
    plt.savefig(yol, dpi=100)
    print("\nÖrnek yamalar kaydedildi:", yol)
