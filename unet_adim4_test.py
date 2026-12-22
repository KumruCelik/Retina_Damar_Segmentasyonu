# U-Net Adım 4 - Test görüntülerinde (36-40) tahmin ve klasik yöntemle karşılaştırma
# Tam görüntü tahmini: örtüşen kayan pencere (64x64, adım 16), örtüşen bölgelerde ortalama.
# Olasılık haritası 0.5 ile eşiklenir; metrikler klasik yöntemle aynı şekilde FOV içinde hesaplanır.
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import csv
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet_adim1_veri import goruntu_hazirla, bolmeyi_oku, VERI, SONUC, KLASOR, YAMA
from unet_adim2_model import bce_dice_kaybi, dice_katsayisi

KAYMA = 16
ESIK = 0.5
KLASIK = os.path.join(KLASOR, "results", "klasik")


# Kayan pencere ile tam görüntü olasılık haritası
def tam_goruntu_tahmin(model, goruntu):
    h, w = goruntu.shape
    # Pencerelerin tam oturması için yansıtmalı dolgu (reflect padding)
    H = int(np.ceil((h - YAMA) / KAYMA)) * KAYMA + YAMA
    W = int(np.ceil((w - YAMA) / KAYMA)) * KAYMA + YAMA
    g = np.pad(goruntu, ((0, H - h), (0, W - w)), mode="reflect")
    konumlar = [(y, x) for y in range(0, H - YAMA + 1, KAYMA) for x in range(0, W - YAMA + 1, KAYMA)]
    kareler = np.array([g[y:y + YAMA, x:x + YAMA] for y, x in konumlar])[..., None]
    tahminler = model.predict(kareler, batch_size=256, verbose=0)[..., 0]
    # Her pikselin üstüne düşen pencere tahminlerinin ortalaması (blok kenarı izlerini azaltır)
    toplam = np.zeros((H, W), np.float32)
    sayac = np.zeros((H, W), np.float32)
    for (y, x), t in zip(konumlar, tahminler):
        toplam[y:y + YAMA, x:x + YAMA] += t
        sayac[y:y + YAMA, x:x + YAMA] += 1
    return (toplam / sayac)[:h, :w]


# Karışıklık matrisi ve metrikler (adim5_test_olcum.py ile aynı, FOV içinde)
def olc(tahmin, etiket, maske):
    t, e = tahmin[maske], etiket[maske]
    DP = int((t & e).sum()); YP = int((t & ~e).sum())
    YN = int((~t & e).sum()); DN = int((~t & ~e).sum())
    return {"Dice": 2 * DP / (2 * DP + YP + YN), "Duyarlilik": DP / (DP + YN),
            "Ozgulluk": DN / (DN + YP), "Dogruluk": (DP + DN) / (DP + YP + YN + DN),
            "DP": DP, "YP": YP, "YN": YN, "DN": DN}


# Renkli hata haritası
def hata_haritasi(t, e, m):
    renk = np.zeros(t.shape + (3,), dtype=np.uint8)
    renk[t & e] = (255, 255, 255)   # DP
    renk[t & ~e] = (255, 60, 60)    # YP
    renk[~t & e] = (60, 140, 255)   # YN
    renk[~m] = 0
    return renk


if __name__ == "__main__":
    _, TEST_NO = bolmeyi_oku()
    model = tf.keras.models.load_model(
        os.path.join(SONUC, "unet_model.keras"),
        custom_objects={"bce_dice_kaybi": bce_dice_kaybi, "dice_katsayisi": dice_katsayisi})

    satirlar, gorseller = [], []
    for no in TEST_NO:
        foto = np.array(Image.open(os.path.join(VERI, "images", f"{no}_training.tif")).convert("RGB"))
        etiket = np.array(Image.open(os.path.join(VERI, "1st_manual", f"{no}_manual1.gif"))) > 0
        maske = np.array(Image.open(os.path.join(VERI, "mask", f"{no}_training_mask.gif"))) > 0

        olasilik = tam_goruntu_tahmin(model, goruntu_hazirla(foto))
        olasilik[~maske] = 0
        tahmin = olasilik > ESIK   # eşikleme -> ikili damar haritası

        Image.fromarray((tahmin * 255).astype(np.uint8)).save(os.path.join(SONUC, f"{no}_unet.png"))
        Image.fromarray((olasilik * 255).astype(np.uint8)).save(os.path.join(SONUC, f"{no}_unet_olasilik.png"))

        m = olc(tahmin, etiket, maske)
        satirlar.append({"goruntu": no, **m})
        klasik = np.array(Image.open(os.path.join(KLASIK, f"{no}_klasik.png"))) > 0
        gorseller.append((no, foto, klasik, tahmin, etiket, maske))
        print(f"Görüntü {no}: Dice {m['Dice']:.3f}")

    anahtar = ["Dice", "Duyarlilik", "Ozgulluk", "Dogruluk"]
    ort = {k: float(np.mean([s[k] for s in satirlar])) for k in anahtar}
    with open(os.path.join(SONUC, "unet_test_metrikleri.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader(); w.writerows(satirlar)
        w.writerow({"goruntu": "ortalama", **{k: round(v, 4) for k, v in ort.items()}})

    # Klasik yöntemin kayıtlı maskeleri aynı fonksiyonla ölçülüp yan yana konur
    klasik_olcum = [olc(k, e, m) for (_, _, k, _, e, m) in gorseller]
    k_ort = {k: float(np.mean([s[k] for s in klasik_olcum])) for k in anahtar}
    print(f"\n{'Ölçü':>11} {'Klasik':>8} {'U-Net':>8}")
    for k in anahtar:
        print(f"{k:>11} {k_ort[k]:8.3f} {ort[k]:8.3f}")
    with open(os.path.join(SONUC, "unet_klasik_karsilastirma.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["goruntu", "yontem"] + anahtar)
        for (no, *_), ks, us in zip(gorseller, klasik_olcum, satirlar):
            w.writerow([no, "klasik"] + [round(ks[k], 4) for k in anahtar])
            w.writerow([no, "unet"] + [round(us[k], 4) for k in anahtar])
        w.writerow(["ortalama", "klasik"] + [round(k_ort[k], 4) for k in anahtar])
        w.writerow(["ortalama", "unet"] + [round(ort[k], 4) for k in anahtar])

    # Klasik ve U-Net hata haritaları
    fig, ax = plt.subplots(3, 5, figsize=(22, 13))
    for i, ((no, foto, k, u, e, m), ks, us) in enumerate(zip(gorseller, klasik_olcum, satirlar)):
        ax[0, i].imshow(foto); ax[0, i].set_title(f"Test görüntüsü {no}")
        ax[1, i].imshow(hata_haritasi(k, e, m)); ax[1, i].set_title(f"Klasik  Dice {ks['Dice']:.2f}")
        ax[2, i].imshow(hata_haritasi(u, e, m)); ax[2, i].set_title(f"U-Net  Dice {us['Dice']:.2f}")
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Beyaz: doğru bulunan damar   Kırmızı: yanlış alarm   Mavi: kaçırılan damar", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(SONUC, "unet_adim4_karsilastirma.png"), dpi=80)
    print("\nKaydedildi:", SONUC)
