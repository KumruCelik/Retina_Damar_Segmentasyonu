# Gradio arayüzü: yüklenen fundus görüntüsünde klasik yöntem ve U-Net sonuçlarını yan yana gösterir.
# Çalıştırma: python arayuz.py -> http://127.0.0.1:7860
# Klasik: yeşil kanal -> CLAHE -> Frangi -> eşik 0.03 -> küçük bileşen temizliği
# U-Net : unet_model_fives.keras, kayan pencere, eşik 0.5
# Etiket yüklenirse Dice, duyarlılık, özgüllük ve doğruluk hesaplanır.
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import gzip
import numpy as np
import gradio as gr
from PIL import Image

from unet_adim1_veri import goruntu_hazirla, SONUC, KLASOR
from unet_adim4_test import tam_goruntu_tahmin, olc, hata_haritasi
from unet_adim6_stare import fov_maskesi, klasik_yontem
from unet_adim7_cogaltma import modeli_yukle
from unet_adim8_fives import FIVES_FOV, FIVES_560, BOY

MODEL = modeli_yukle(os.path.join(SONUC, "unet_model_fives.keras"))


def dosya_ac(yol, renkli=True):
    if yol.lower().endswith(".gz"):
        with gzip.open(yol, "rb") as f:
            img = Image.open(f); img.load()
    else:
        img = Image.open(yol)
    img = img.convert("RGB" if renkli else "L")
    if img.size == (2048, 2048):   # orijinal FIVES -> 560x560 (eğitimdeki ölçek)
        img = img.resize((BOY, BOY), Image.LANCZOS if renkli else Image.BILINEAR)
    return np.array(img)


# FOV maskesi: FIVES için sabit daire, diğerleri için eşikleme + morfoloji
def goz_alani(foto):
    if foto.shape[:2] == (BOY, BOY):
        return FIVES_FOV.copy()
    return fov_maskesi(foto)


# Etiket varsa renkli hata haritası, yoksa ikili damar haritası
def renkli_harita(tahmin, etiket, maske):
    if etiket is None:
        return (tahmin * 255).astype(np.uint8)
    return hata_haritasi(tahmin, etiket, maske)


def calistir(foto_dosya, etiket_dosya):
    if foto_dosya is None:
        raise gr.Error("Önce bir göz dibi fotoğrafı yükle.")
    foto = dosya_ac(foto_dosya)
    maske = goz_alani(foto)
    etiket = None
    if etiket_dosya is not None:
        etiket = dosya_ac(etiket_dosya, renkli=False) > 127
        if etiket.shape != maske.shape:
            raise gr.Error(f"Etiketin boyutu {etiket.shape}, fotoğrafınki {maske.shape}. Aynı görüntüye ait olmalı.")

    klasik = klasik_yontem(foto, maske)                                          # klasik segmentasyon
    unet = (tam_goruntu_tahmin(MODEL, goruntu_hazirla(foto)) > 0.5) & maske      # U-Net + eşikleme

    if etiket is None:
        tablo = "Etiket yüklenmedi; ölçüm yapılmadı. Haritalarda beyaz = damar."
    else:
        k, u = olc(klasik, etiket, maske), olc(unet, etiket, maske)
        tablo = ("| Ölçü | Klasik | U-Net |\n|---|---|---|\n"
                 + "".join(f"| {ad} | {k[a]:.3f} | {u[a]:.3f} |\n"
                           for ad, a in [("Dice", "Dice"), ("Duyarlılık", "Duyarlilik"),
                                         ("Özgüllük", "Ozgulluk"), ("Doğruluk", "Dogruluk")])
                 + "\nBeyaz: doğru bulunan damar · Kırmızı: yanlış alarm · Mavi: kaçırılan damar")
    return foto, renkli_harita(klasik, etiket, maske), renkli_harita(unet, etiket, maske), tablo


# Hazır örnekler (test görüntüleri): DRIVE, STARE, her hastalık grubundan bir FIVES
DRIVE = os.path.join(KLASOR, "data", "DRIVE", "training")
STARE = os.path.join(KLASOR, "data", "STARE")
ornekler = [[os.path.join(DRIVE, "images", f"{n}_training.tif"),
             os.path.join(DRIVE, "1st_manual", f"{n}_manual1.gif")] for n in (36, 40)]
ornekler += [[os.path.join(STARE, "images", f"{a}.ppm.gz"),
              os.path.join(STARE, "labels-ah", f"{a}.ah.ppm.gz")] for a in ("im0255", "im0324")]
fives_test = os.path.join(FIVES_560, "test", "foto")
if os.path.isdir(fives_test):
    for grup in "NDGA":
        ad = sorted(f for f in os.listdir(fives_test) if f.endswith(f"_{grup}.png"))[0]
        ornekler.append([os.path.join(fives_test, ad), os.path.join(FIVES_560, "test", "etiket", ad)])
# HRF: eğitimde hiç kullanılmamış veri seti (unet_adim9_hrf.py ile küçültülmüş kopyalar)
HRF_KUCUK = os.path.join(KLASOR, "data", "HRF_kucuk")
ornekler += [[os.path.join(HRF_KUCUK, f"{a}.png"), os.path.join(HRF_KUCUK, f"{a}_etiket.png")]
             for a in ("01_h", "02_dr", "01_g")]
ornekler = [o for o in ornekler if all(os.path.exists(p) for p in o)]

with gr.Blocks(title="Retina Damar Segmentasyonu") as uygulama:
    gr.Markdown("# Retina damar segmentasyonu: Klasik yöntem ve U-Net\n"
                "Bir göz dibi fotoğrafı yükle; istersen uzman etiketini de ekle. "
                "İki yöntem aynı fotoğrafta yan yana çalışır.")
    with gr.Row():
        foto_g = gr.File(label="Göz dibi fotoğrafı", type="filepath")
        etiket_g = gr.File(label="Uzman etiketi (isteğe bağlı)", type="filepath")
    dugme = gr.Button("Damarları bul", variant="primary")
    with gr.Row():
        orijinal = gr.Image(label="Fotoğraf")
        klasik_c = gr.Image(label="Klasik yöntem (Frangi)")
        unet_c = gr.Image(label="U-Net")
    sonuc = gr.Markdown()
    if ornekler:
        gr.Examples(ornekler, inputs=[foto_g, etiket_g],
                    label="Hazır örnekler: DRIVE, STARE, FIVES (sağlıklı, diyabet, glokom, AMD), "
                          "HRF (sağlıklı, diyabet, glokom; eğitimde hiç kullanılmadı)")
    dugme.click(calistir, inputs=[foto_g, etiket_g], outputs=[orijinal, klasik_c, unet_c, sonuc])

if __name__ == "__main__":
    uygulama.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
