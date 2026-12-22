# Adım 1 - Veri seti incelemesi (DRIVE)
# RGB fundus görüntüsünü kanallarına ayırıp damar/zemin kontrastını karşılaştırır.

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

KOK = Path(__file__).parent
EGITIM = KOK / "data" / "DRIVE" / "training"

# Etiketli görüntüler (21-40): ilk 15 eğitim, son 5 test
numaralar = list(range(21, 41))
egitim_no, test_no = numaralar[:15], numaralar[15:]
(KOK / "data" / "bolme.txt").write_text(
    "egitim: " + " ".join(map(str, egitim_no)) + "\n" +
    "test: " + " ".join(map(str, test_no)) + "\n", encoding="utf-8")
print("Eğitim görüntüleri:", egitim_no)
print("Test görüntüleri  :", test_no)

# Görüntü, uzman etiketi (ground truth) ve FOV maskesi
no = 21
foto = np.array(Image.open(EGITIM / "images" / f"{no}_training.tif"))      # RGB, 584x565
etiket = np.array(Image.open(EGITIM / "1st_manual" / f"{no}_manual1.gif"))  # ikili: 0 zemin, 255 damar
maske = np.array(Image.open(EGITIM / "mask" / f"{no}_training_mask.gif"))   # FOV: gözün dairesel alanı

print("\nFotoğraf boyutu (yükseklik, genişlik, kanal):", foto.shape)
print("Etiketteki farklı değerler:", np.unique(etiket), "-> 0 = arka plan, 255 = damar")
gozde = maske > 0
damar_orani = (etiket[gozde] > 0).mean() * 100
print(f"Göz alanındaki piksellerin %{damar_orani:.1f}'i damar")

# Kanal seçimi: her kanalda damar ve zemin piksellerinin ortalama yoğunluk farkı
# (en yüksek kontrast yeşil kanalda çıkıyor; sonraki adımlar yeşil kanalı kullanır)
for i, ad in enumerate(["Kırmızı", "Yeşil", "Mavi"]):
    kanal = foto[:, :, i].astype(float)
    damar_ort = kanal[(etiket > 0) & gozde].mean()
    zemin_ort = kanal[(etiket == 0) & gozde].mean()
    print(f"{ad:8s} kanal: damar ort. {damar_ort:5.1f}, zemin ort. {zemin_ort:5.1f}, fark {zemin_ort - damar_ort:5.1f}")

# Görselleştirme
fig, ax = plt.subplots(2, 3, figsize=(13, 9))
ax[0, 0].imshow(foto); ax[0, 0].set_title("Renkli fotoğraf")
ax[0, 1].imshow(etiket, cmap="gray"); ax[0, 1].set_title("Doktorun çizdiği damarlar (doğru cevap)")
ax[0, 2].imshow(maske, cmap="gray"); ax[0, 2].set_title("Maske (gözün görünen alanı)")
for i, ad in enumerate(["Kırmızı", "Yeşil", "Mavi"]):
    ax[1, i].imshow(foto[:, :, i], cmap="gray"); ax[1, i].set_title(f"{ad} kanal")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
cikti = KOK / "results" / "adim1_veri.png"
plt.savefig(cikti, dpi=110)
print("\nGörsel kaydedildi:", cikti)
