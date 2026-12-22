# U-Net Adım 2 - Model mimarisi ve kayıp fonksiyonu
# Kodlayıcı (encoder): evrişim + max pooling ile çözünürlük düşer, öznitelikler soyutlaşır.
# Çözücü (decoder): transpoz evrişim ile çözünürlük geri kazanılır.
# Atlamalı bağlantılar (skip connections): kodlayıcıdaki ince ayrıntıyı (kılcal damarlar) çözücüye taşır.
# Kayıp = BCE + (1 - Dice); Dice terimi damar/zemin dengesizliğini telafi eder.

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

YAMA = 64


# 2 x (3x3 evrişim -> batch normalizasyon -> ReLU)
def iki_evrisim(x, filtre):
    for _ in range(2):
        x = layers.Conv2D(filtre, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return x


def unet_kur(filtreler=(16, 32, 64, 128)):
    giris = layers.Input((YAMA, YAMA, 1))
    x, kopruler = giris, []
    # Kodlayıcı: 64 -> 32 -> 16 -> 8
    for f in filtreler[:-1]:
        x = iki_evrisim(x, f)
        kopruler.append(x)
        x = layers.MaxPooling2D(2)(x)
    # Darboğaz (bottleneck)
    x = iki_evrisim(x, filtreler[-1])
    x = layers.Dropout(0.2)(x)
    # Çözücü: 8 -> 16 -> 32 -> 64, her seviyede skip connection ile birleştirme
    for f, kopru in zip(reversed(filtreler[:-1]), reversed(kopruler)):
        x = layers.Conv2DTranspose(f, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, kopru])
        x = iki_evrisim(x, f)
    # 1x1 evrişim + sigmoid: piksel başına damar olasılığı
    cikis = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return Model(giris, cikis, name="unet")


# Yumuşak Dice katsayısı (olasılıklarla)
def dice_katsayisi(y_gercek, y_tahmin, yumusatma=1.0):
    kesisim = tf.reduce_sum(y_gercek * y_tahmin)
    return (2 * kesisim + yumusatma) / (tf.reduce_sum(y_gercek) + tf.reduce_sum(y_tahmin) + yumusatma)


def bce_dice_kaybi(y_gercek, y_tahmin):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_gercek, y_tahmin))
    return bce + (1 - dice_katsayisi(y_gercek, y_tahmin))


if __name__ == "__main__":
    model = unet_kur()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=bce_dice_kaybi,
                  metrics=[dice_katsayisi])
    print(f"Modeldeki öğrenilecek sayı (parametre) adedi: {model.count_params():,}")

    # Rastgele veriyle giriş/çıkış boyutu ve CPU'da adım süresi kontrolü
    X = np.random.rand(64, YAMA, YAMA, 1).astype("float32")
    Y = (np.random.rand(64, YAMA, YAMA, 1) > 0.88).astype("float32")
    cikis = model.predict(X, verbose=0)
    print("Giriş şekli :", X.shape, "  Çıkış şekli:", cikis.shape)
    print(f"Çıkış değerleri 0-1 arasında mı? {cikis.min():.2f} - {cikis.max():.2f}")

    model.train_on_batch(X, Y)
    t = time.time()
    for _ in range(5):
        model.train_on_batch(X, Y)
    sure = (time.time() - t) / 5
    tur = 15000 / 64 * sure
    print(f"\n64 yamalık bir eğitim adımı: {sure:.2f} saniye")
    print(f"15.000 yamanın hepsini bir kez görmek (1 tur / epoch): ~{tur / 60:.1f} dakika")
