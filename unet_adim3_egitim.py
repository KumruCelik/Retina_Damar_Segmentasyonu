# U-Net Adım 3 - Eğitim (yalnızca DRIVE)
# Eğitim: 21-33, doğrulama: 34-35, test (36-40) kullanılmaz.
# Geometrik veri artırma (çevirme, 90° döndürme), erken durdurma ve en iyi modeli kaydetme.

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import time
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet_adim1_veri import egitim_yamalari, SONUC
from unet_adim2_model import unet_kur, bce_dice_kaybi, dice_katsayisi

OGRETME = list(range(21, 34))
ARA_SINAV = [34, 35]
TUR = 20
PAKET = 64                      # batch size


# Geometrik veri artırma: görüntü ve etiket birlikte aynalanır/döndürülür
def cevir(x, y):
    xy = tf.concat([x, y], axis=-1)
    xy = tf.image.random_flip_left_right(xy)
    xy = tf.image.random_flip_up_down(xy)
    xy = tf.image.rot90(xy, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    return xy[..., :1], xy[..., 1:]


if __name__ == "__main__":
    os.makedirs(SONUC, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    X_e, Y_e = egitim_yamalari(OGRETME, tohum=42)
    X_d, Y_d = egitim_yamalari(ARA_SINAV, tohum=7)
    print(f"Öğretme yaması: {len(X_e)}   Ara sınav yaması: {len(X_d)}")

    egitim = (tf.data.Dataset.from_tensor_slices((X_e, Y_e))
              .shuffle(len(X_e)).map(cevir).batch(PAKET).prefetch(2))
    dogrulama = tf.data.Dataset.from_tensor_slices((X_d, Y_d)).batch(PAKET)

    model = unet_kur()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=bce_dice_kaybi,
                  metrics=[dice_katsayisi])

    # En iyi doğrulama kaybındaki model kaydedilir; 5 tur iyileşme yoksa durdurulur
    model_yolu = os.path.join(SONUC, "unet_model.keras")
    geri_cagrilar = [
        tf.keras.callbacks.ModelCheckpoint(model_yolu, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        tf.keras.callbacks.CSVLogger(os.path.join(SONUC, "unet_egitim_kaydi.csv")),
    ]

    t = time.time()
    gecmis = model.fit(egitim, validation_data=dogrulama, epochs=TUR,
                       callbacks=geri_cagrilar, verbose=2)
    print(f"\nEğitim süresi: {(time.time() - t) / 60:.1f} dakika")

    g = gecmis.history
    en_iyi = int(np.argmin(g["val_loss"]))
    print(f"En iyi tur: {en_iyi + 1}  |  ara sınav Dice: {g['val_dice_katsayisi'][en_iyi]:.3f}")
    print("Model kaydedildi:", model_yolu)

    # Öğrenme eğrileri
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    turlar = range(1, len(g["loss"]) + 1)
    ax[0].plot(turlar, g["loss"], "o-", label="Öğretme")
    ax[0].plot(turlar, g["val_loss"], "o-", label="Ara sınav")
    ax[0].set_title("Hata (düşük = iyi)"); ax[0].set_xlabel("Tur"); ax[0].legend()
    ax[1].plot(turlar, g["dice_katsayisi"], "o-", label="Öğretme")
    ax[1].plot(turlar, g["val_dice_katsayisi"], "o-", label="Ara sınav")
    ax[1].set_title("Dice (yüksek = iyi)"); ax[1].set_xlabel("Tur"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SONUC, "unet_adim3_egitim_egrisi.png"), dpi=100)
    print("Eğitim eğrisi kaydedildi.")
