# Adım 3 - Frangi damarlık (vesselness) filtresi
# Her pikselde Hessian matrisinin özdeğerlerine bakar: bir yönde küçük, diğer yönde büyük
# eğrilik = boru/çizgi benzeri yapı -> yüksek damarlık puanı. Farklı damar kalınlıkları için
# birden çok ölçekte (sigma) hesaplanır ve en yüksek yanıt alınır.

from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from skimage.filters import frangi
import matplotlib.pyplot as plt

KOK = Path(__file__).parent
EGITIM = KOK / "data" / "DRIVE" / "training"
no = 21

foto = np.array(Image.open(EGITIM / "images" / f"{no}_training.tif"))
etiket = np.array(Image.open(EGITIM / "1st_manual" / f"{no}_manual1.gif")) > 0
maske = np.array(Image.open(EGITIM / "mask" / f"{no}_training_mask.gif")) > 0

# Ön işleme: yeşil kanal + CLAHE
yesil_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(foto[:, :, 1])

# FOV kenarı da filtrede çizgi gibi yanıt verir; maskeyi erozyonla (3x3, 6 kez) içeri daraltıyoruz
ic_maske = cv2.erode(maske.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=6) > 0

# Çok ölçekli Frangi: sigma 1 kılcal, 4 kalın damarlar için
# black_ridges=True: damarlar zeminden koyu
goruntu = yesil_clahe.astype(float) / 255.0
damarlik = frangi(goruntu, sigmas=[1, 1.5, 2, 3, 4], black_ridges=True)
damarlik[~ic_maske] = 0
damarlik = damarlik / damarlik.max()  # 0-1 normalizasyon

# Damar ve zemin piksellerinin ortalama damarlık puanı
d = damarlik[etiket & ic_maske].mean()
z = damarlik[~etiket & ic_maske].mean()
print(f"Damar piksellerinin ortalama puanı : {d:.4f}")
print(f"Zemin piksellerinin ortalama puanı : {z:.4f}")
print(f"Damarlar zeminden {d / z:.0f} kat daha yüksek puan almış")

# Tek ölçekli yanıtlar (ölçeğin etkisini görmek için)
tekli = {}
for s in [1, 2, 4]:
    r = frangi(goruntu, sigmas=[s], black_ridges=True)
    r[~ic_maske] = 0
    tekli[s] = r / r.max()

np.save(KOK / "results" / "adim3_frangi_21.npy", damarlik)

fig, ax = plt.subplots(2, 3, figsize=(15, 10))
ax[0, 0].imshow(yesil_clahe, cmap="gray"); ax[0, 0].set_title("Girdi: yeşil kanal + CLAHE")
# Gösterimde karekök (gamma düzeltmesi): zayıf yanıtlar da görünsün
ax[0, 1].imshow(np.sqrt(damarlik), cmap="gray"); ax[0, 1].set_title("Frangi çıktısı (tüm sigmalar)")
ax[0, 2].imshow(etiket, cmap="gray"); ax[0, 2].set_title("Doktorun çizimi (doğru cevap)")
for i, s in enumerate([1, 2, 4]):
    ax[1, i].imshow(np.sqrt(tekli[s]), cmap="gray"); ax[1, i].set_title(f"Yalnızca sigma = {s}")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
cikti = KOK / "results" / "adim3_frangi.png"
plt.savefig(cikti, dpi=110)
print("Görsel kaydedildi:", cikti)
