# Retina Damar Segmentasyonu

Göz dibi (fundus) fotoğraflarında kan damarlarını iki yöntemle ayırıp karşılaştıran görüntü işleme projesi:

- **Klasik yöntem:** yeşil kanal, CLAHE, Frangi filtresi, sabit eşik (0.03), küçük bileşen temizliği
- **U-Net:** yeşil kanal, CLAHE, 64x64 yamalarla eğitilmiş model, kayan pencere ile tahmin, eşik 0.5

## Sonuçlar

İki yöntem aynı test görüntülerinde, yalnızca gözün görünen alanı (FOV) içinde ölçüldü.

| Test verisi | Görüntü | Yöntem | Dice | Duyarlılık | Özgüllük |
|---|---|---|---|---|---|
| DRIVE (36-40) | 5 | Klasik | 0.689 | 0.559 | 0.991 |
| | | U-Net | 0.824 | 0.831 | 0.973 |
| STARE | 20 | Klasik | 0.665 | 0.593 | 0.980 |
| | | U-Net | 0.829 | 0.904 | 0.968 |
| FIVES test | 200 | Klasik | 0.444 | 0.323 | 0.994 |
| | | U-Net | 0.880 | 0.865 | 0.991 |

U-Net, DRIVE ve FIVES eğitim görüntüleriyle eğitildi; STARE eğitimde hiç kullanılmadı.
Klasik yöntemin eşiği yalnızca DRIVE eğitim görüntülerinde seçildi.
Ayrıntılı tablo: `results/unet/unet_fives_sinavlar.csv`

## Kurulum

Python 3.12 ile:

```
pip install -r requirements.txt
```

## Arayüz

```
python arayuz.py
```

Tarayıcıda http://127.0.0.1:7860 açılır. Yüklenen fotoğrafta iki yöntemin sonucu yan yana gösterilir.
Uzman etiketi de yüklenirse metrikler hesaplanır. Eğitilmiş model depoda olduğu için ayrıca veri seti indirmek gerekmez.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `adim1_veriyi_tani.py` | Veri incelemesi ve kanal seçimi |
| `adim2_clahe.py` | CLAHE ile kontrast iyileştirme |
| `adim3_frangi.py` | Frangi damarlık filtresi |
| `adim4_esikleme.py` | Eşik seçimi ve küçük bileşen temizliği |
| `adim5_test_olcum.py` | Klasik yöntemin test ölçümü |
| `unet_adim1_veri.py` | Yama çıkarma |
| `unet_adim2_model.py` | U-Net mimarisi ve kayıp fonksiyonu |
| `unet_adim3_egitim.py` | DRIVE ile eğitim |
| `unet_adim4_test.py` | Kayan pencere ile tahmin ve ölçüm |
| `unet_adim5_esik.py` | Olasılık eşiğinin seçimi |
| `unet_adim6_stare.py` | STARE üzerinde test |
| `unet_adim7_cogaltma.py` | Veri artırma |
| `unet_adim8_fives.py` | DRIVE + FIVES ile nihai eğitim ve bütün testler |
| `arayuz.py` | Gradio arayüzü |

## Veri setleri

FIVES (560x560'a küçültülmüş), CC BY 4.0 lisansıyla `data/FIVES_560` klasöründedir.
DRIVE ve STARE depoda yoktur; kendi kaynaklarından indirilip şu klasörlere konmalıdır:

```
data/DRIVE/training/{images,1st_manual,mask}
data/STARE/{images,labels-ah,labels-vk}
```

Kaynaklar, lisanslar ve atıflar: [data/README.md](data/README.md)

DRIVE'ın etiketli 20 görüntüsünün eğitim/test ayrımı `data/bolme.txt` dosyasındadır.
