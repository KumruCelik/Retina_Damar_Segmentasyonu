# Adım 2 - Kontrast iyileştirme: yeşil kanala CLAHE
# CLAHE (Contrast Limited Adaptive Histogram Equalization): görüntüyü bloklara bölüp
# her blokta histogram eşitleme yapar; clipLimit histogramı kırparak gürültünün büyümesini sınırlar.

from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

KOK = Path(__file__).parent
EGITIM = KOK / "data" / "DRIVE" / "training"
no = 21

foto = np.array(Image.open(EGITIM / "images" / f"{no}_training.tif"))
etiket = np.array(Image.open(EGITIM / "1st_manual" / f"{no}_manual1.gif")) > 0
gozde = np.array(Image.open(EGITIM / "mask" / f"{no}_training_mask.gif")) > 0

yesil = foto[:, :, 1]  # yeşil kanal (damar kontrastı en yüksek)

# clipLimit = kırpma sınırı, tileGridSize = 8x8 blok
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
yesil_clahe = clahe.apply(yesil)

# Damar-zemin ortalama yoğunluk farkı (kontrast ölçüsü)
def fark(kanal):
    k = kanal.astype(float)
    return k[~etiket & gozde].mean() - k[etiket & gozde].mean()

print(f"Yeşil kanal       : damar-zemin farkı {fark(yesil):5.1f}")
print(f"Yeşil kanal+CLAHE : damar-zemin farkı {fark(yesil_clahe):5.1f}")

# clipLimit karşılaştırması
for c in [1.0, 2.0, 3.0, 4.0]:
    sonuc = cv2.createCLAHE(clipLimit=c, tileGridSize=(8, 8)).apply(yesil)
    print(f"  clipLimit={c}: fark {fark(sonuc):5.1f}")

# cv2.imwrite Türkçe karakterli yolda çalışmadığı için PIL ile kaydediliyor
Image.fromarray(yesil_clahe).save(KOK / "results" / "adim2_yesil_clahe_21.png")

# Önce/sonra görüntü ve histogramlar (CLAHE sonrası histogram daha geniş yayılır)
fig, ax = plt.subplots(2, 2, figsize=(12, 11))
ax[0, 0].imshow(yesil, cmap="gray"); ax[0, 0].set_title("Önce: yeşil kanal")
ax[0, 1].imshow(yesil_clahe, cmap="gray"); ax[0, 1].set_title("Sonra: yeşil kanal + CLAHE")
ax[1, 0].hist(yesil[gozde].ravel(), bins=128, color="green")
ax[1, 0].set_title("Önce: parlaklık dağılımı (dar = düşük kontrast)")
ax[1, 1].hist(yesil_clahe[gozde].ravel(), bins=128, color="green")
ax[1, 1].set_title("Sonra: parlaklık dağılımı (yayılmış)")
for a in ax[0]:
    a.axis("off")
for a in ax[1]:
    a.set_xlim(0, 255); a.set_xlabel("parlaklık (0 siyah, 255 beyaz)"); a.set_ylabel("piksel sayısı")
plt.tight_layout()
cikti = KOK / "results" / "adim2_clahe.png"
plt.savefig(cikti, dpi=110)
print("Görsel kaydedildi:", cikti)
