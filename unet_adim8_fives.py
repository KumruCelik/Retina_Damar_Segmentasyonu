# U-Net Adım 8 - DRIVE + FIVES ile nihai U-Net (projede kullanılan model)
# FIVES (2048x2048) 560x560'a yeniden örneklenir; böylece damar kalınlığı DRIVE ile aynı ölçeğe gelir.
# Eğitim: DRIVE 21-33 + 560 FIVES, doğrulama: DRIVE 34-35 + 40 FIVES (her hastalık grubundan 10).
# Test: DRIVE 36-40, STARE 20, FIVES test 200 (hastalık gruplarına göre de); klasik yöntem de aynı görüntülerde.
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import csv
import glob
import time
import numpy as np
import tensorflow as tf
from PIL import Image

from unet_adim1_veri import goruntu_yukle, goruntu_hazirla, yamalari_kes, bolmeyi_oku, VERI, SONUC, KLASOR
from unet_adim2_model import unet_kur, bce_dice_kaybi, dice_katsayisi
from unet_adim3_egitim import cevir, PAKET
from unet_adim4_test import tam_goruntu_tahmin, olc
from unet_adim6_stare import ppm_gz_oku, fov_maskesi, klasik_yontem
from unet_adim7_cogaltma import gorunus_degistir, modeli_yukle

FIVES = os.path.join(KLASOR, "data", "FIVES")
FIVES_560 = os.path.join(KLASOR, "data", "FIVES_560")
STARE = os.path.join(KLASOR, "data", "STARE")
MODEL_YOLU = os.path.join(SONUC, "unet_model_fives.keras")
CIKTI = os.path.join(SONUC, "fives")
BOY = 560
TUR = 20
GRUPLAR = {"N": "Sağlıklı", "D": "Diyabetik retinopati", "G": "Glokom", "A": "Yaşa bağlı sarı nokta (AMD)"}


# Yeniden örnekleme: görüntü Lanczos ile, etiket bilineer küçültme + 127 eşiği ile (ikili kalır)
def fives_kucult():
    for bolum in ("train", "test"):
        os.makedirs(os.path.join(FIVES_560, bolum, "foto"), exist_ok=True)
        os.makedirs(os.path.join(FIVES_560, bolum, "etiket"), exist_ok=True)
        for yol in sorted(glob.glob(os.path.join(FIVES, bolum, "Original", "*.png"))):
            ad = os.path.basename(yol)
            hedef = os.path.join(FIVES_560, bolum, "foto", ad)
            if os.path.exists(hedef):
                continue
            Image.open(yol).convert("RGB").resize((BOY, BOY), Image.LANCZOS).save(hedef)
            e = np.array(Image.open(os.path.join(FIVES, bolum, "Ground truth", ad)).convert("L"), np.float32)
            e = np.array(Image.fromarray(e).resize((BOY, BOY), Image.BILINEAR)) > 127
            Image.fromarray((e * 255).astype(np.uint8)).save(os.path.join(FIVES_560, bolum, "etiket", ad))


# FIVES FOV maskesi: sabit daire (r = 278). Karanlık görüntülerde eşiklemeyle
# üretilen maske bozulduğu için geometrik maske kullanılıyor; etiketlerin %99.9'u içeride.
def fives_fov():
    yy, xx = np.mgrid[:BOY, :BOY]
    return np.hypot(yy - (BOY - 1) / 2, xx - (BOY - 1) / 2) <= 278


FIVES_FOV = fives_fov()


def fives_yukle(bolum, ad):
    foto = np.array(Image.open(os.path.join(FIVES_560, bolum, "foto", ad)))
    etiket = np.array(Image.open(os.path.join(FIVES_560, bolum, "etiket", ad))) > 127
    return foto, etiket, FIVES_FOV.copy()


def fives_adlari(bolum):
    return sorted(os.listdir(os.path.join(FIVES_560, bolum, "foto")))


# Dosya adındaki hastalık kodu: N sağlıklı, D diyabetik retinopati, G glokom, A AMD
def grup(ad):
    return ad.split("_")[1][0]


def ortalama(liste):
    return {k: float(np.mean([s[k] for s in liste])) for k in ["Dice", "Duyarlilik", "Ozgulluk", "Dogruluk"]}


# Aynı görüntü ve aynı FOV maskesiyle klasik yöntem ve U-Net
def iki_yontem(model, foto, etiket, maske):
    k = klasik_yontem(foto, maske)
    u = (tam_goruntu_tahmin(model, goruntu_hazirla(foto)) > 0.5) & maske
    return olc(k, etiket, maske), olc(u, etiket, maske), k, u


if __name__ == "__main__":
    os.makedirs(CIKTI, exist_ok=True)
    t0 = time.time()
    print("FIVES küçültülüyor (ilk seferde birkaç dakika sürer)...")
    fives_kucult()
    print(f"  bitti ({(time.time() - t0) / 60:.1f} dk)")

    # Doğrulama için her hastalık grubundan 10 FIVES eğitim görüntüsü ayrılır
    tf.keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)
    egitim_adlari = fives_adlari("train")
    ara_fives = []
    for k in GRUPLAR:
        ara_fives += list(rng.choice([a for a in egitim_adlari if grup(a) == k], 10, replace=False))
    ogret_fives = [a for a in egitim_adlari if a not in ara_fives]
    with open(os.path.join(CIKTI, "fives_ara_sinav_listesi.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(ara_fives)))

    # Yama çıkarma: DRIVE görüntü başına 1000, FIVES görüntü başına 50
    def yama_topla(drive_no, fives_ad, drive_adet, fives_adet, tohum):
        r = np.random.default_rng(tohum)
        X, Y = [], []
        for no in drive_no:
            g, e, a = goruntu_yukle(no)
            x, y = yamalari_kes(g, e, a, drive_adet, r); X.append(x); Y.append(y)
        for ad in fives_ad:
            foto, e, m = fives_yukle("train", ad)
            x, y = yamalari_kes(goruntu_hazirla(foto), e.astype(np.float32), m, fives_adet, r); X.append(x); Y.append(y)
        return np.concatenate(X), np.concatenate(Y)

    X_e, Y_e = yama_topla(range(21, 34), ogret_fives, 1000, 50, 42)
    X_d, Y_d = yama_topla([34, 35], ara_fives, 1000, 50, 7)
    print(f"Öğretme yaması: {len(X_e)}   Ara sınav yaması: {len(X_d)}")

    # Geometrik + fotometrik veri artırma
    egitim = (tf.data.Dataset.from_tensor_slices((X_e, Y_e)).shuffle(len(X_e))
              .map(cevir).map(gorunus_degistir).batch(PAKET).prefetch(2))
    dogrulama = tf.data.Dataset.from_tensor_slices((X_d, Y_d)).batch(PAKET)

    model = unet_kur()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=bce_dice_kaybi, metrics=[dice_katsayisi])
    geri = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_YOLU, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        tf.keras.callbacks.CSVLogger(os.path.join(SONUC, "unet_fives_egitim_kaydi.csv")),
    ]
    t = time.time()
    model.fit(egitim, validation_data=dogrulama, epochs=TUR, callbacks=geri, verbose=2)
    print(f"\nEğitim süresi: {(time.time() - t) / 60:.1f} dakika")
    model = modeli_yukle(MODEL_YOLU)

    # Test aşaması (eşik 0.5, metrikler FOV içinde)
    satirlar = []

    def kaydet(sinav, k_liste, u_liste):
            ko, uo = ortalama(k_liste), ortalama(u_liste)
            for yontem, o in (("klasik", ko), ("unet", uo)):
                satirlar.append({"sinav": sinav, "yontem": yontem, "n": len(k_liste),
                                 **{a: round(v, 4) for a, v in o.items()}})
            print(f"{sinav:32} n={len(k_liste):3}  Dice klasik {ko['Dice']:.3f}  U-Net {uo['Dice']:.3f}   "
                  f"Duy {ko['Duyarlilik']:.3f}/{uo['Duyarlilik']:.3f}  Özg {ko['Ozgulluk']:.3f}/{uo['Ozgulluk']:.3f}")

    # DRIVE test
    _, TEST_NO = bolmeyi_oku()
    kl, ul = [], []
    for no in TEST_NO:
        foto = np.array(Image.open(os.path.join(VERI, "images", f"{no}_training.tif")).convert("RGB"))
        e = np.array(Image.open(os.path.join(VERI, "1st_manual", f"{no}_manual1.gif"))) > 0
        m = np.array(Image.open(os.path.join(VERI, "mask", f"{no}_training_mask.gif"))) > 0
        ks, us, _, u = iki_yontem(model, foto, e, m)
        Image.fromarray((u * 255).astype(np.uint8)).save(os.path.join(SONUC, f"{no}_unet.png"))
        kl.append(ks); ul.append(us)
    kaydet("DRIVE test (36-40)", kl, ul)

    # STARE
    kl, ul = [], []
    for ad in sorted(f.split(".")[0] for f in os.listdir(os.path.join(STARE, "images"))):
        foto = ppm_gz_oku(os.path.join(STARE, "images", f"{ad}.ppm.gz"))
        e = ppm_gz_oku(os.path.join(STARE, "labels-ah", f"{ad}.ah.ppm.gz")) > 127
        ks, us, _, u = iki_yontem(model, foto, e, fov_maskesi(foto))
        Image.fromarray((u * 255).astype(np.uint8)).save(os.path.join(SONUC, "stare", f"{ad}_unet.png"))
        kl.append(ks); ul.append(us)
    kaydet("STARE (20)", kl, ul)

    # FIVES test: genel ve hastalık gruplarına göre
    goruntu_satirlari, gruplu = [], {k: ([], []) for k in GRUPLAR}
    for ad in fives_adlari("test"):
        foto, e, m = fives_yukle("test", ad)
        ks, us, _, u = iki_yontem(model, foto, e, m)
        Image.fromarray((u * 255).astype(np.uint8)).save(os.path.join(CIKTI, ad.replace(".png", "_unet.png")))
        gruplu[grup(ad)][0].append(ks); gruplu[grup(ad)][1].append(us)
        goruntu_satirlari.append({"goruntu": ad, "grup": grup(ad), "klasik_Dice": round(ks["Dice"], 4),
                                  "unet_Dice": round(us["Dice"], 4)})
    kaydet("FIVES test (200)", sum((v[0] for v in gruplu.values()), []), sum((v[1] for v in gruplu.values()), []))
    for k, ad in GRUPLAR.items():
        kaydet(f"  FIVES - {ad}", *gruplu[k])

    with open(os.path.join(SONUC, "unet_fives_sinavlar.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader(); w.writerows(satirlar)
    with open(os.path.join(CIKTI, "fives_test_goruntu_bazli.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(goruntu_satirlari[0].keys()))
        w.writeheader(); w.writerows(goruntu_satirlari)
    print(f"\nToplam süre: {(time.time() - t0) / 60:.1f} dakika. Kaydedildi: {SONUC}")
