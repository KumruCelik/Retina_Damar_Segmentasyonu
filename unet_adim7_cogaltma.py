# U-Net Adım 7 - Fotometrik veri artırma deneyi
# Geometrik artırmaya ek olarak parlaklık, kontrast, gamma düzeltmesi, Gauss bulanıklığı
# ve Gauss gürültüsü eklenir. Bu işlemler yalnızca görüntüye uygulanır, etiket değişmez.
# Aynı ayrımla yeniden eğitilip Adım 3 modeliyle DRIVE ve STARE'de karşılaştırılır.
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import csv
import time
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet_adim1_veri import egitim_yamalari, goruntu_hazirla, bolmeyi_oku, VERI, SONUC, KLASOR
from unet_adim2_model import unet_kur, bce_dice_kaybi, dice_katsayisi
from unet_adim3_egitim import OGRETME, ARA_SINAV, TUR, PAKET, cevir
from unet_adim4_test import tam_goruntu_tahmin, olc
from unet_adim6_stare import ppm_gz_oku, fov_maskesi

STARE = os.path.join(KLASOR, "data", "STARE")
YENI_MODEL = os.path.join(SONUC, "unet_model_cogaltma.keras")

# 5x5 Gauss çekirdeği (sigma = 1), toplamı 1 olacak şekilde normalize
_g = np.exp(-np.arange(-2, 3) ** 2 / 2.0)
_cekirdek = np.outer(_g, _g); _cekirdek /= _cekirdek.sum()
BULANIK = tf.constant(_cekirdek[:, :, None, None], tf.float32)


# Fotometrik veri artırma (yalnızca yoğunluk değerleri değişir)
def gorunus_degistir(x, y):
    x = x + tf.random.uniform([], -0.10, 0.10)                       # parlaklık kaydırma
    ort = tf.reduce_mean(x)
    x = (x - ort) * tf.random.uniform([], 0.75, 1.25) + ort          # kontrast germe/daraltma
    x = tf.clip_by_value(x, 0.0, 1.0)
    x = tf.pow(x + 1e-6, tf.random.uniform([], 0.7, 1.4))            # gamma düzeltmesi
    if tf.random.uniform([]) < 0.3:                                  # %30: Gauss bulanıklığı (konvolüsyon)
        x = tf.pad(x[None], [[0, 0], [2, 2], [2, 2], [0, 0]], mode="REFLECT")   # yansıtmalı dolgu
        x = tf.nn.conv2d(x, BULANIK, strides=1, padding="VALID")[0]
    if tf.random.uniform([]) < 0.3:                                  # %30: Gauss gürültüsü
        x = x + tf.random.normal(tf.shape(x), stddev=0.03)
    return tf.clip_by_value(x, 0.0, 1.0), y


def modeli_yukle(yol):
    return tf.keras.models.load_model(
        yol, custom_objects={"bce_dice_kaybi": bce_dice_kaybi, "dice_katsayisi": dice_katsayisi})


def drive_olc(model, numaralar):
    sonuc = []
    for no in numaralar:
        foto = np.array(Image.open(os.path.join(VERI, "images", f"{no}_training.tif")).convert("RGB"))
        e = np.array(Image.open(os.path.join(VERI, "1st_manual", f"{no}_manual1.gif"))) > 0
        m = np.array(Image.open(os.path.join(VERI, "mask", f"{no}_training_mask.gif"))) > 0
        sonuc.append(olc((tam_goruntu_tahmin(model, goruntu_hazirla(foto)) > 0.5) & m, e, m))
    return sonuc


def stare_olc(model):
    sonuc = []
    for ad in sorted(f.split(".")[0] for f in os.listdir(os.path.join(STARE, "images"))):
        foto = ppm_gz_oku(os.path.join(STARE, "images", f"{ad}.ppm.gz"))
        e = ppm_gz_oku(os.path.join(STARE, "labels-ah", f"{ad}.ah.ppm.gz")) > 127
        m = fov_maskesi(foto)
        sonuc.append(olc((tam_goruntu_tahmin(model, goruntu_hazirla(foto)) > 0.5) & m, e, m))
    return sonuc


def ortalama(liste):
    return {k: float(np.mean([s[k] for s in liste])) for k in ["Dice", "Duyarlilik", "Ozgulluk"]}


if __name__ == "__main__":
    # Eğitim
    tf.keras.utils.set_random_seed(42)
    X_e, Y_e = egitim_yamalari(OGRETME, tohum=42)
    X_d, Y_d = egitim_yamalari(ARA_SINAV, tohum=7)
    egitim = (tf.data.Dataset.from_tensor_slices((X_e, Y_e)).shuffle(len(X_e))
              .map(cevir).map(gorunus_degistir).batch(PAKET).prefetch(2))
    dogrulama = tf.data.Dataset.from_tensor_slices((X_d, Y_d)).batch(PAKET)

    # Bir yamanın 6 farklı artırılmış hali
    ornek_x, ornek_y = X_e[1234], Y_e[1234]
    fig, ax = plt.subplots(1, 7, figsize=(17, 3))
    ax[0].imshow(ornek_x[..., 0], cmap="gray", vmin=0, vmax=1); ax[0].set_title("Orijinal yama")
    for j in range(1, 7):
        xx, _ = gorunus_degistir(tf.constant(ornek_x), tf.constant(ornek_y))
        ax[j].imshow(xx.numpy()[..., 0], cmap="gray", vmin=0, vmax=1); ax[j].set_title(f"Çoğaltma {j}")
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(SONUC, "unet_adim7_cogaltma_ornek.png"), dpi=90); plt.close()

    model = unet_kur()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=bce_dice_kaybi, metrics=[dice_katsayisi])
    geri = [
        tf.keras.callbacks.ModelCheckpoint(YENI_MODEL, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        tf.keras.callbacks.CSVLogger(os.path.join(SONUC, "unet_cogaltma_egitim_kaydi.csv")),
    ]
    t = time.time()
    model.fit(egitim, validation_data=dogrulama, epochs=TUR, callbacks=geri, verbose=2)
    print(f"\nEğitim süresi: {(time.time() - t) / 60:.1f} dakika")

    # İki modelin doğrulama, DRIVE test ve STARE'de karşılaştırması
    _, TEST_NO = bolmeyi_oku()
    modeller = {"Eski (sadece çevirme)": modeli_yukle(os.path.join(SONUC, "unet_model.keras")),
                "Yeni (güçlü çoğaltma)": modeli_yukle(YENI_MODEL)}
    satirlar = []
    for ad, mdl in modeller.items():
        for sinav, sonuc in [("Ara sınav (34-35)", drive_olc(mdl, ARA_SINAV)),
                             ("DRIVE test (36-40)", drive_olc(mdl, TEST_NO)),
                             ("STARE (20)", stare_olc(mdl))]:
            o = ortalama(sonuc)
            satirlar.append({"model": ad, "sinav": sinav, **{k: round(v, 4) for k, v in o.items()},
                             "en_kotu_Dice": round(min(s["Dice"] for s in sonuc), 4)})
            print(f"{ad:24} {sinav:20} Dice {o['Dice']:.3f}  Duy {o['Duyarlilik']:.3f}  "
                  f"Özg {o['Ozgulluk']:.3f}  en kötü {satirlar[-1]['en_kotu_Dice']:.3f}")

    with open(os.path.join(SONUC, "unet_cogaltma_karsilastirma.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader(); w.writerows(satirlar)
    print("\nKaydedildi:", SONUC)
