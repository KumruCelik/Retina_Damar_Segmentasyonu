# Adım 4 - Eşikleme ve morfolojik temizlik
# Frangi puan haritasını ikili (binary) damar haritasına çevirir.
# İki yöntem karşılaştırılır: Otsu (otomatik, histograma dayalı) ve
# eğitim görüntülerinde Dice'ı en yüksek yapan sabit eşik. Test görüntüleri burada kullanılmaz.

from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from skimage.filters import frangi, threshold_otsu
from skimage.morphology import remove_small_objects
import matplotlib.pyplot as plt

KOK = Path(__file__).parent
EGITIM = KOK / "data" / "DRIVE" / "training"
EGITIM_NO = list(range(21, 36))  # data/bolme.txt'teki eğitim görüntüleri


def yukle(no):
    foto = np.array(Image.open(EGITIM / "images" / f"{no}_training.tif"))
    etiket = np.array(Image.open(EGITIM / "1st_manual" / f"{no}_manual1.gif")) > 0
    maske = np.array(Image.open(EGITIM / "mask" / f"{no}_training_mask.gif")) > 0
    return foto, etiket, maske


# Yeşil kanal -> CLAHE -> Frangi (Adım 1-3), çıktı 0-1 arası damarlık haritası
def damar_puani(foto, maske):
    yesil_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(foto[:, :, 1])
    ic_maske = cv2.erode(maske.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=6) > 0
    p = frangi(yesil_clahe.astype(float) / 255.0, sigmas=[1, 1.5, 2, 3, 4], black_ridges=True)
    p[~ic_maske] = 0
    return p / p.max()


# Dice = 2|A∩B| / (|A|+|B|), FOV içinde
def dice(tahmin, etiket, maske):
    t, e = tahmin[maske], etiket[maske]
    return 2 * (t & e).sum() / (t.sum() + e.sum())


print("Eğitim görüntüleri işleniyor...")
veri = []
for no in EGITIM_NO:
    foto, etiket, maske = yukle(no)
    veri.append((no, damar_puani(foto, maske), etiket, maske))

# Otsu: sınıflar arası varyansı en büyük yapan eşik, her görüntüye ayrı
otsu_dice = []
for no, p, e, m in veri:
    esik = threshold_otsu(p[m])
    otsu_dice.append(dice(p > esik, e, m))
print(f"\nYol 1 - Otsu           : ortalama Dice {np.mean(otsu_dice):.3f}")

# Sabit eşik taraması (0.01-0.29), eğitim setinde ortalama Dice'a göre seçim
adaylar = np.round(np.arange(0.01, 0.30, 0.01), 2)
ort_dice = [np.mean([dice(p > t, e, m) for _, p, e, m in veri]) for t in adaylar]
en_iyi = adaylar[int(np.argmax(ort_dice))]
print(f"Yol 2 - Ayarlanmış eşik: eşik {en_iyi:.2f}, ortalama Dice {max(ort_dice):.3f}")

# Morfolojik temizlik: 30 pikselden küçük bağlı bileşenleri (gürültü lekeleri) sil
min_boy = 30
temiz_dice = [dice(remove_small_objects(p > en_iyi, max_size=min_boy - 1), e, m) for _, p, e, m in veri]
print(f"Yol 2 + küçük adacık temizliği (<{min_boy} piksel): ortalama Dice {np.mean(temiz_dice):.3f}")

# Seçilen ayarlar kaydedilir ve testte değiştirilmez
(KOK / "results" / "adim4_ayarlar.txt").write_text(
    f"esik={en_iyi}\nmin_boy={min_boy}\n", encoding="utf-8")

# Görselleştirme (görüntü 21)
no, p, e, m = veri[0]
otsu_harita = p > threshold_otsu(p[m])
esik_harita = p > en_iyi
temiz_harita = remove_small_objects(esik_harita, max_size=min_boy - 1)

fig = plt.figure(figsize=(15, 10))
ax = fig.add_subplot(2, 3, 1); ax.imshow(np.sqrt(p), cmap="gray"); ax.set_title("Girdi: Frangi puanı")
ax = fig.add_subplot(2, 3, 2); ax.imshow(otsu_harita, cmap="gray"); ax.set_title(f"Otsu (Dice {otsu_dice[0]:.2f})")
ax = fig.add_subplot(2, 3, 3); ax.imshow(esik_harita, cmap="gray"); ax.set_title(f"Ayarlanmış eşik {en_iyi:.2f}")
ax = fig.add_subplot(2, 3, 4); ax.imshow(temiz_harita, cmap="gray"); ax.set_title(f"+ adacık temizliği (Dice {temiz_dice[0]:.2f})")
ax = fig.add_subplot(2, 3, 5); ax.imshow(e, cmap="gray"); ax.set_title("Doktorun çizimi")
for a in fig.axes:
    a.axis("off")
ax = fig.add_subplot(2, 3, 6)
ax.plot(adaylar, ort_dice, marker="o")
ax.axvline(en_iyi, color="red", linestyle="--", label=f"en iyi = {en_iyi:.2f}")
ax.set_xlabel("eşik değeri"); ax.set_ylabel("ortalama Dice (15 eğitim görüntüsü)")
ax.set_title("Sınırı nereye koymalı?"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
cikti = KOK / "results" / "adim4_esikleme.png"
plt.savefig(cikti, dpi=110)
print("Görsel kaydedildi:", cikti)
