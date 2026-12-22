# U-Net Adım 6 - STARE veri setinde genelleme testi (20 görüntü, farklı kamera)
# Klasik yöntem ve U-Net ayarları değiştirilmeden uygulanır.
# Referans etiket: 1. uzman (ah); 2. uzman (vk) gözlemciler arası uyum için.
# STARE'de FOV maskesi olmadığı için kırmızı kanaldan eşikleme + morfoloji ile üretilir.
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import csv
import gzip
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
from scipy import ndimage
from skimage.filters import frangi
from skimage.morphology import remove_small_objects
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet_adim1_veri import goruntu_hazirla, SONUC, KLASOR
from unet_adim2_model import bce_dice_kaybi, dice_katsayisi
from unet_adim4_test import tam_goruntu_tahmin, olc, hata_haritasi

STARE = os.path.join(KLASOR, "data", "STARE")
CIKTI = os.path.join(SONUC, "stare")
ESIK_UNET = 0.5


# Sıkıştırılmış PPM okuma (görüntü RGB, etiket gri seviye)
def ppm_gz_oku(yol):
    with gzip.open(yol, "rb") as f:
        return np.array(Image.open(f).convert("RGB") if "images" in yol else Image.open(f).convert("L"))


# FOV maskesi: kırmızı kanal eşikleme -> açma (opening) -> delik doldurma
# -> en büyük bağlı bileşen -> erozyon (parlak kenar halkasını dışarıda bırakır)
def fov_maskesi(foto):
    m = foto[:, :, 0] > 35
    m = ndimage.binary_opening(m, iterations=3)
    m = ndimage.binary_fill_holes(m)
    etiketler, n = ndimage.label(m)
    if n > 1:
        boy = ndimage.sum(m, etiketler, range(1, n + 1))
        m = etiketler == (np.argmax(boy) + 1)
    return ndimage.binary_erosion(m, iterations=3)


# Klasik yöntem (adim5_test_olcum.py ile aynı, sabit ayarlar)
def klasik_yontem(foto, maske, ESIK=0.03, MIN_BOY=30):
    yesil_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.ascontiguousarray(foto[:, :, 1]))
    ic_maske = cv2.erode(maske.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=6) > 0
    p = frangi(yesil_clahe.astype(float) / 255.0, sigmas=[1, 1.5, 2, 3, 4], black_ridges=True)
    p[~ic_maske] = 0
    p = p / p.max()
    return remove_small_objects(p > ESIK, max_size=MIN_BOY - 1)


if __name__ == "__main__":
    os.makedirs(CIKTI, exist_ok=True)
    model = tf.keras.models.load_model(
        os.path.join(SONUC, "unet_model.keras"),
        custom_objects={"bce_dice_kaybi": bce_dice_kaybi, "dice_katsayisi": dice_katsayisi})

    adlar = sorted(f.split(".")[0] for f in os.listdir(os.path.join(STARE, "images")))
    satirlar, gorseller = [], []
    for ad in adlar:
        foto = ppm_gz_oku(os.path.join(STARE, "images", f"{ad}.ppm.gz"))
        ah = ppm_gz_oku(os.path.join(STARE, "labels-ah", f"{ad}.ah.ppm.gz")) > 127
        vk = ppm_gz_oku(os.path.join(STARE, "labels-vk", f"{ad}.vk.ppm.gz")) > 127
        m = fov_maskesi(foto)

        k = klasik_yontem(foto, m)
        u = (tam_goruntu_tahmin(model, goruntu_hazirla(foto)) > ESIK_UNET) & m
        Image.fromarray((k * 255).astype(np.uint8)).save(os.path.join(CIKTI, f"{ad}_klasik.png"))
        Image.fromarray((u * 255).astype(np.uint8)).save(os.path.join(CIKTI, f"{ad}_unet.png"))
        Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(CIKTI, f"{ad}_fov.png"))

        ks, us, ik = olc(k, ah, m), olc(u, ah, m), olc(vk, ah, m)   # ik: iki uzman arası uyum
        satirlar.append({"goruntu": ad,
                         "klasik_Dice": ks["Dice"], "klasik_Duyarlilik": ks["Duyarlilik"], "klasik_Ozgulluk": ks["Ozgulluk"],
                         "unet_Dice": us["Dice"], "unet_Duyarlilik": us["Duyarlilik"], "unet_Ozgulluk": us["Ozgulluk"],
                         "uzman2_Dice": ik["Dice"]})
        gorseller.append((ad, foto, k, u, ah, m, ks["Dice"], us["Dice"]))
        print(f"{ad}: klasik Dice {ks['Dice']:.3f}   U-Net Dice {us['Dice']:.3f}   2. uzman {ik['Dice']:.3f}")

    anahtarlar = list(satirlar[0].keys())[1:]
    ort = {k: float(np.mean([s[k] for s in satirlar])) for k in anahtarlar}
    print("\nSTARE ortalaması (20 görüntü, 1. uzman = doğru cevap)")
    print(f"{'Ölçü':>11} {'Klasik':>8} {'U-Net':>8}")
    for k in ["Dice", "Duyarlilik", "Ozgulluk"]:
        print(f"{k:>11} {ort['klasik_' + k]:8.3f} {ort['unet_' + k]:8.3f}")
    print(f"2. uzmanın 1. uzmana göre Dice'ı (insan seviyesi): {ort['uzman2_Dice']:.3f}")
    print(f"U-Net'in klasikten iyi olduğu görüntü sayısı: "
          f"{sum(s['unet_Dice'] > s['klasik_Dice'] for s in satirlar)}/{len(satirlar)}")

    with open(os.path.join(CIKTI, "stare_metrikleri.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["goruntu"] + anahtarlar)
        w.writeheader(); w.writerows(satirlar)
        w.writerow({"goruntu": "ortalama", **{k: round(v, 4) for k, v in ort.items()}})

    # U-Net Dice'a göre en iyi 2 ve en kötü 2 görüntü
    sira = sorted(range(len(gorseller)), key=lambda i: gorseller[i][7])
    secim = sira[-2:][::-1] + sira[:2]
    fig, ax = plt.subplots(3, 4, figsize=(18, 13))
    for j, i in enumerate(secim):
        ad, foto, k, u, ah, m, kd, ud = gorseller[i]
        ax[0, j].imshow(foto); ax[0, j].set_title(f"STARE {ad}")
        ax[1, j].imshow(hata_haritasi(k, ah, m)); ax[1, j].set_title(f"Klasik  Dice {kd:.2f}")
        ax[2, j].imshow(hata_haritasi(u, ah, m)); ax[2, j].set_title(f"U-Net  Dice {ud:.2f}")
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("STARE: U-Net'in en iyi 2 ve en kötü 2 görüntüsü\n"
                 "Beyaz: doğru damar   Kırmızı: yanlış alarm   Mavi: kaçırılan damar", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(SONUC, "unet_adim6_stare.png"), dpi=75)
    print("\nKaydedildi:", CIKTI)
