# U-Net Adım 5 - Olasılık haritası için eşik seçimi
# Eşik yükseldikçe damar kenarları elenir (damar incelir, duyarlılık düşer).
# Eşik doğrulama görüntülerinde (34-35) seçilir, test görüntülerinde yalnızca uygulanır.
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import csv
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet_adim1_veri import goruntu_hazirla, bolmeyi_oku, VERI, SONUC
from unet_adim2_model import bce_dice_kaybi, dice_katsayisi
from unet_adim4_test import tam_goruntu_tahmin, olc, hata_haritasi

ARA_SINAV = [34, 35]
ESIKLER = np.round(np.arange(0.30, 0.91, 0.05), 2)


def yukle(no):
    foto = np.array(Image.open(os.path.join(VERI, "images", f"{no}_training.tif")).convert("RGB"))
    etiket = np.array(Image.open(os.path.join(VERI, "1st_manual", f"{no}_manual1.gif"))) > 0
    maske = np.array(Image.open(os.path.join(VERI, "mask", f"{no}_training_mask.gif"))) > 0
    return foto, etiket, maske


if __name__ == "__main__":
    model = tf.keras.models.load_model(
        os.path.join(SONUC, "unet_model.keras"),
        custom_objects={"bce_dice_kaybi": bce_dice_kaybi, "dice_katsayisi": dice_katsayisi})

    # Doğrulama görüntülerinde eşik taraması (0.30-0.90)
    ara = []
    for no in ARA_SINAV:
        foto, e, m = yukle(no)
        ara.append((tam_goruntu_tahmin(model, goruntu_hazirla(foto)), e, m))
    print("Ara sınav (34, 35) ortalaması:")
    print(f"{'Eşik':>6} {'Dice':>6} {'Duyarlılık':>11} {'Özgüllük':>9} {'Damar/uzman':>12}")
    tablo = []
    for esik in ESIKLER:
        sonuc = [olc(p > esik, e, m) for p, e, m in ara]
        d = {k: np.mean([s[k] for s in sonuc]) for k in ["Dice", "Duyarlilik", "Ozgulluk"]}
        # Tahmin edilen damar alanı / etiket damar alanı (>1 ise damarlar kalın)
        oran = np.mean([(s["DP"] + s["YP"]) / (s["DP"] + s["YN"]) for s in sonuc])
        tablo.append((esik, d["Dice"], d["Duyarlilik"], d["Ozgulluk"], oran))
        print(f"{esik:6.2f} {d['Dice']:6.3f} {d['Duyarlilik']:11.3f} {d['Ozgulluk']:9.3f} {oran:12.2f}")
    secilen = max(tablo, key=lambda r: r[1])[0]
    print(f"\nAra sınavda en yüksek Dice veren eşik: {secilen}")
    with open(os.path.join(SONUC, "unet_secilen_esik.txt"), "w", encoding="utf-8") as f:
        f.write(f"{secilen}\n")

    # Seçilen eşiği testteki kayıtlı olasılık haritalarına uygula
    _, TEST_NO = bolmeyi_oku()
    eski, yeni, gorsel = [], [], []
    for no in TEST_NO:
        foto, e, m = yukle(no)
        p = np.array(Image.open(os.path.join(SONUC, f"{no}_unet_olasilik.png"))).astype(np.float32) / 255
        t = (p > secilen) & m
        Image.fromarray((t * 255).astype(np.uint8)).save(os.path.join(SONUC, f"{no}_unet.png"))
        eski.append(olc((p > 0.5) & m, e, m)); yeni.append(olc(t, e, m))
        gorsel.append((no, (p > 0.5) & m, t, e, m))

    anahtar = ["Dice", "Duyarlilik", "Ozgulluk", "Dogruluk"]
    print(f"\nTest (36-40) ortalaması   eşik 0.5 -> eşik {secilen}")
    for k in anahtar:
        print(f"{k:>11}: {np.mean([s[k] for s in eski]):.3f} -> {np.mean([s[k] for s in yeni]):.3f}")

    with open(os.path.join(SONUC, "unet_test_metrikleri.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["goruntu"] + list(yeni[0].keys()))
        w.writeheader()
        for (no, *_), s in zip(gorsel, yeni):
            w.writerow({"goruntu": no, **s})
        w.writerow({"goruntu": "ortalama", **{k: round(float(np.mean([s[k] for s in yeni])), 4) for k in anahtar}})

    # Eşik eğrisi ve yakın plan karşılaştırma
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    t_ = np.array(tablo)
    ax[0].plot(t_[:, 0], t_[:, 1], "o-", label="Dice")
    ax[0].plot(t_[:, 0], t_[:, 2], "o-", label="Duyarlılık")
    ax[0].plot(t_[:, 0], t_[:, 3], "o-", label="Özgüllük")
    ax[0].axvline(secilen, color="gray", ls="--"); ax[0].set_xlabel("Eşik")
    ax[0].set_title("Ara sınavda (34, 35) eşik denemesi"); ax[0].legend()
    no, t05, ts, e, m = gorsel[0]
    kes = (slice(150, 400), slice(250, 500))
    ax[1].imshow(hata_haritasi(t05, e, m)[kes]); ax[1].set_title(f"Görüntü {no}, eşik 0.5 (yakın plan)")
    ax[2].imshow(hata_haritasi(ts, e, m)[kes]); ax[2].set_title(f"Görüntü {no}, eşik {secilen} (yakın plan)")
    ax[1].axis("off"); ax[2].axis("off")
    fig.suptitle("Beyaz: doğru damar   Kırmızı: yanlış alarm   Mavi: kaçırılan damar")
    plt.tight_layout()
    plt.savefig(os.path.join(SONUC, "unet_adim5_esik.png"), dpi=90)
    print("\nKaydedildi:", SONUC)
