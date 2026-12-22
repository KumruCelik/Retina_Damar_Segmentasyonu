# U-Net Adım 9 - Hiç görülmemiş veri: HRF (Erlangen, 3504x2336, CC BY 4.0)
# HRF eğitimde, doğrulamada ve ayar seçiminde kullanılmadı. Klasik yöntem ve U-Net
# ayarları değiştirilmeden uygulanır. Kaynak: https://www5.cs.fau.de/research/data/fundus-images/
# Görüntüler, FOV genişliği DRIVE ile aynı olacak şekilde (~0.164 ölçek) yeniden örneklenir.

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import csv
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet_adim1_veri import goruntu_hazirla, SONUC, KLASOR
from unet_adim4_test import olc, hata_haritasi
from unet_adim7_cogaltma import modeli_yukle
from unet_adim8_fives import iki_yontem

HRF = os.path.join(KLASOR, "data", "HRF")
HRF_KUCUK = os.path.join(KLASOR, "data", "HRF_kucuk")
CIKTI = os.path.join(KLASOR, "results", "hrf")
BOYUT = (575, 383)   # 3504x2336 * (535 / 3260): DRIVE FOV genişliği / HRF FOV genişliği
SECILEN = ["01_h", "02_h", "01_dr", "02_dr", "01_g", "02_g"]   # h sağlıklı, dr diyabetik retinopati, g glokom
GRUP = {"h": "Sağlıklı", "dr": "Diyabetik retinopati", "g": "Glokom"}


# Yeniden örnekleme: görüntü Lanczos, etiket ve maske bilineer + 127 eşiği (ikili kalır)
def hrf_hazirla(ad):
    os.makedirs(HRF_KUCUK, exist_ok=True)
    foto = Image.open(os.path.join(HRF, "images", f"{ad}.JPG")).convert("RGB").resize(BOYUT, Image.LANCZOS)
    etiket = Image.open(os.path.join(HRF, "manual1", f"{ad}.tif")).convert("L").resize(BOYUT, Image.BILINEAR)
    maske = Image.open(os.path.join(HRF, "mask", f"{ad}_mask.tif")).convert("L").resize(BOYUT, Image.BILINEAR)
    foto.save(os.path.join(HRF_KUCUK, f"{ad}.png"))
    etiket = np.array(etiket) > 127
    Image.fromarray((etiket * 255).astype(np.uint8)).save(os.path.join(HRF_KUCUK, f"{ad}_etiket.png"))
    return np.array(foto), etiket, np.array(maske) > 127


if __name__ == "__main__":
    os.makedirs(CIKTI, exist_ok=True)
    model = modeli_yukle(os.path.join(SONUC, "unet_model_fives.keras"))

    satirlar, gorseller = [], []
    for ad in SECILEN:
        foto, e, m = hrf_hazirla(ad)
        ks, us, k, u = iki_yontem(model, foto, e, m)
        Image.fromarray((k * 255).astype(np.uint8)).save(os.path.join(CIKTI, f"{ad}_klasik.png"))
        Image.fromarray((u * 255).astype(np.uint8)).save(os.path.join(CIKTI, f"{ad}_unet.png"))
        grup = GRUP[ad.split("_")[1]]
        satirlar.append({"goruntu": ad, "grup": grup,
                         **{f"klasik_{a}": round(ks[a], 4) for a in ["Dice", "Duyarlilik", "Ozgulluk"]},
                         **{f"unet_{a}": round(us[a], 4) for a in ["Dice", "Duyarlilik", "Ozgulluk"]}})
        gorseller.append((ad, grup, foto, k, u, e, m, ks["Dice"], us["Dice"]))
        print(f"{ad:6} {grup:22} klasik Dice {ks['Dice']:.3f}   U-Net Dice {us['Dice']:.3f}")

    anahtar = [k for k in satirlar[0] if k not in ("goruntu", "grup")]
    ort = {k: float(np.mean([s[k] for s in satirlar])) for k in anahtar}
    print(f"\nOrtalama: klasik Dice {ort['klasik_Dice']:.3f} (duy {ort['klasik_Duyarlilik']:.3f}, "
          f"özg {ort['klasik_Ozgulluk']:.3f})   U-Net Dice {ort['unet_Dice']:.3f} "
          f"(duy {ort['unet_Duyarlilik']:.3f}, özg {ort['unet_Ozgulluk']:.3f})")
    with open(os.path.join(CIKTI, "hrf_metrikleri.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader(); w.writerows(satirlar)
        w.writerow({"goruntu": "ortalama", "grup": "", **{k: round(v, 4) for k, v in ort.items()}})

    # Fotoğraf, klasik ve U-Net hata haritaları (beyaz DP, kırmızı YP, mavi YN)
    fig, ax = plt.subplots(3, len(gorseller), figsize=(4 * len(gorseller), 9))
    for j, (ad, grup, foto, k, u, e, m, kd, ud) in enumerate(gorseller):
        ax[0, j].imshow(foto); ax[0, j].set_title(f"HRF {ad} ({grup})")
        ax[1, j].imshow(hata_haritasi(k, e, m)); ax[1, j].set_title(f"Klasik  Dice {kd:.2f}")
        ax[2, j].imshow(hata_haritasi(u, e, m)); ax[2, j].set_title(f"U-Net  Dice {ud:.2f}")
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("HRF (eğitimde hiç kullanılmadı)   Beyaz: doğru damar   Kırmızı: yanlış alarm   Mavi: kaçırılan damar",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(CIKTI, "hrf_karsilastirma.png"), dpi=80)
    print("Kaydedildi:", CIKTI)
