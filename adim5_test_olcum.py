# Adım 5 - Klasik yöntemin test görüntülerinde (36-40) ölçülmesi
# Ayarlar eğitim setinde seçildi ve sabit:
#   yeşil kanal -> CLAHE(2.0, 8x8) -> Frangi(sigma 1..4) -> eşik 0.03 -> <30 piksel bileşenleri sil

from pathlib import Path
import csv
import numpy as np
import cv2
from PIL import Image
from skimage.filters import frangi
from skimage.morphology import remove_small_objects
import matplotlib.pyplot as plt

KOK = Path(__file__).parent
VERI = KOK / "data" / "DRIVE" / "training"   # DRIVE'da etiketli görüntüler training klasöründe
TEST_NO = list(range(36, 41))
ESIK, MIN_BOY = 0.03, 30                     # results/adim4_ayarlar.txt
CIKTI = KOK / "results" / "klasik"
CIKTI.mkdir(parents=True, exist_ok=True)


# Klasik segmentasyon zinciri
def klasik_yontem(foto, maske):
    yesil_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(foto[:, :, 1])   # yeşil kanal + CLAHE
    ic_maske = cv2.erode(maske.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=6) > 0  # FOV kenarını at
    p = frangi(yesil_clahe.astype(float) / 255.0, sigmas=[1, 1.5, 2, 3, 4], black_ridges=True)  # damarlık
    p[~ic_maske] = 0
    p = p / p.max()
    return remove_small_objects(p > ESIK, max_size=MIN_BOY - 1)   # eşikleme + küçük bileşen temizliği


# Karışıklık matrisi (FOV içindeki pikseller) ve metrikler
def olc(tahmin, etiket, maske):
    t, e = tahmin[maske], etiket[maske]
    DP = int((t & e).sum())     # doğru pozitif
    YP = int((t & ~e).sum())    # yanlış pozitif
    YN = int((~t & e).sum())    # yanlış negatif
    DN = int((~t & ~e).sum())   # doğru negatif
    return {
        "Dice": 2 * DP / (2 * DP + YP + YN),
        "Duyarlilik": DP / (DP + YN),        # sensitivity
        "Ozgulluk": DN / (DN + YP),          # specificity
        "Dogruluk": (DP + DN) / (DP + YP + YN + DN),
        "DP": DP, "YP": YP, "YN": YN, "DN": DN,
    }


satirlar, gorseller = [], []
for no in TEST_NO:
    foto = np.array(Image.open(VERI / "images" / f"{no}_training.tif"))
    etiket = np.array(Image.open(VERI / "1st_manual" / f"{no}_manual1.gif")) > 0
    maske = np.array(Image.open(VERI / "mask" / f"{no}_training_mask.gif")) > 0
    tahmin = klasik_yontem(foto, maske)
    Image.fromarray((tahmin * 255).astype(np.uint8)).save(CIKTI / f"{no}_klasik.png")
    m = olc(tahmin, etiket, maske)
    satirlar.append({"goruntu": no, **m})
    gorseller.append((no, foto, tahmin, etiket, maske))

# Sonuç tablosu
print(f"{'Görüntü':>8} {'Dice':>7} {'Duyarlılık':>11} {'Özgüllük':>9} {'Doğruluk':>9}")
for s in satirlar:
    print(f"{s['goruntu']:>8} {s['Dice']:7.3f} {s['Duyarlilik']:11.3f} {s['Ozgulluk']:9.3f} {s['Dogruluk']:9.3f}")
ort = {k: np.mean([s[k] for s in satirlar]) for k in ["Dice", "Duyarlilik", "Ozgulluk", "Dogruluk"]}
std = {k: np.std([s[k] for s in satirlar]) for k in ort}
print(f"{'Ortalama':>8} {ort['Dice']:7.3f} {ort['Duyarlilik']:11.3f} {ort['Ozgulluk']:9.3f} {ort['Dogruluk']:9.3f}")
print(f"{'± sapma':>8} {std['Dice']:7.3f} {std['Duyarlilik']:11.3f} {std['Ozgulluk']:9.3f} {std['Dogruluk']:9.3f}")

with open(CIKTI / "klasik_test_metrikleri.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
    w.writeheader(); w.writerows(satirlar)
    w.writerow({"goruntu": "ortalama", **{k: round(v, 4) for k, v in ort.items()}})

# Hata haritası: beyaz DP, kırmızı YP, mavi YN
fig, ax = plt.subplots(2, 5, figsize=(22, 9))
for i, (no, foto, t, e, m) in enumerate(gorseller):
    renk = np.zeros(t.shape + (3,), dtype=np.uint8)
    renk[t & e] = (255, 255, 255)
    renk[t & ~e] = (255, 60, 60)
    renk[~t & e] = (60, 140, 255)
    renk[~m] = (0, 0, 0)
    ax[0, i].imshow(foto); ax[0, i].set_title(f"Test görüntüsü {no}")
    ax[1, i].imshow(renk); ax[1, i].set_title(f"Dice {satirlar[i]['Dice']:.2f}")
for a in ax.ravel():
    a.axis("off")
fig.suptitle("Beyaz: doğru bulunan damar   Kırmızı: yanlış alarm   Mavi: kaçırılan damar", fontsize=14)
plt.tight_layout()
plt.savefig(CIKTI / "adim5_test_hata_haritasi.png", dpi=90)
print("\nKaydedildi:", CIKTI)
