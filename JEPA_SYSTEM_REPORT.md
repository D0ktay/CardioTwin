# JEPA Dünya Modeli — Tam Sistem Raporu (A'dan Z'ye)

> **Bu belgenin amacı:** Bu projedeki öğrenilmiş dünya modelinin (JEPA) her
> detayını — mimari, veri, kayıp fonksiyonları, eğitim, değerlendirme, denenen
> her şey, sonuçları, bilinen kusurlar ve açık problemler — tek bir yerde,
> bir yapay zekâya bağlam olarak verilebilecek kesinlikte toplamak.
>
> **Son güncelleme:** 25 Ağustos 2026
> **Kural:** Buradaki her sayı gerçek bir koşumdan ölçülmüştür. Tahmin/uydurma
> sayı yoktur. Ölçülmemiş bir şey açıkça "ölçülmedi" diye işaretlenmiştir.

---

## 1. Proje bağlamı ve amaç

### 1.1 Proje nedir

**Mini Klinik Dünya Modeli** — Vivax'ın Acudx mimarisinden ilham alan bir
kavram kanıtı. Üç katman:

1. **PK/PD katmanı** (`src/worldmodel/`): Farmakokinetik (ilacın vücutta
   zamanla nasıl dağılıp atıldığı) ve farmakodinamik (konsantrasyonun etkiye
   nasıl dönüştüğü) Monte Carlo simülasyonu. Saf Python/NumPy.
2. **CircAdapt katmanı** (`integrate_drug_with_circadapt.py`,
   `transient_integration.py`): PK/PD'nin ürettiği nabız/tansiyon değişimini,
   gerçek bir kalp-damar mekaniği motoruna (CircAdapt `VanOsta2024`) aktarır.
   CircAdapt derlenmiş bir C++ uzantısıdır ve gerçek diferansiyel denklemleri
   çözer.
3. **JEPA katmanı** (`src/worldmodel/learned_dynamics/`): CircAdapt'in ürettiği
   verilerle eğitilen, kalbin bir sonraki anını **fiziği hiç bilmeden**,
   sadece örüntüden tahmin eden bir sinir ağı.

Arayüz: Streamlit (`streamlit_app.py`), yerelde `localhost:8501`.

### 1.2 JEPA neden var — çözmeye çalıştığı problem

CircAdapt **güvenilir ama yavaş**. Ölçülen maliyet (`generate_transient_dataset.py`
başlığındaki benchmark): 40 dakikalık bir hasta trajectory'si (17 kare)
**~96 saniye** sürüyor, çünkü her karede 150-190 kalp atımı simüle ediliyor.

JEPA ise 103 bin parametrelik küçük bir MLP — CPU'da **milisaniyeler**
mertebesinde. Amaç: CircAdapt'in yerini almak DEĞİL, onu **hızlı bir tahmin
katmanı olarak tamamlamak** — interaktif "ne olurdu" keşfi için.

### 1.3 Klinik hedef değişkenler

Model beş fizyolojik büyüklüğü tahmin ediyor (`state_repr.SCALAR_TARGET_FIELDS`):

| Kısaltma | Açılım | Anlamı |
|---|---|---|
| EF | Ejeksiyon fraksiyonu | Kalbin her atışta içindeki kanın yüzde kaçını pompaladığı |
| CO | Kardiyak debi | Kalbin dakikada pompaladığı toplam kan (L/dk) |
| HR | Nabız | Dakikadaki kalp atış sayısı |
| EDV | Sol karıncık diyastol-sonu hacmi | Kalbin en dolu anındaki hacmi (mL) |
| ESV | Sol karıncık sistol-sonu hacmi | Kalbin en boş anındaki hacmi (mL) |

**Önemli matematiksel ilişki** (`src/worldmodel/clinical_metrics.py`):
```
EF = (EDV - ESV) / EDV * 100
CO = (EDV - ESV) * HR / 1000
```
Yani gerçekte **sadece 3 bağımsız değişken var** (EDV, ESV, HR); EF ve CO
bunların deterministik fonksiyonu. Decoder bunu BİLMİYOR — beşini de bağımsız
regresyon hedefi olarak öğreniyor. Bu bilinçli bir karar; nedeni §7.1'de.

---

## 2. Veri üretim hattı

### 2.1 Akış

```
sample_synthetic_patient(rng)        -> sanal hasta (kilo, boy, yaş, nabız, elektrolit, komorbidite)
        |
plasma_concentration(...)            -> 16 karelik ilaç konsantrasyon eğrisi (PK)
        |
emax_effect + apply_effect_to_vitals -> her karede hedef nabız/tansiyon (PD)
        |
run_transient_trajectory(...)        -> CircAdapt'i kare kare ilerlet
        |
her kare: LV basınç/hacim eğrisi     -> 100'er noktaya yeniden örnekle
        |
dataset.npz                          -> SATIR = KARE
```

### 2.2 Kritik tasarım kararı: "mutlak hedef"

`transient_integration.py`'deki en önemli karar. `apply_drug_effect_to_circadapt()`
parametreleri **çarpımsal** günceller (`c_tau_av1[0] = c_tau_av1[0] / hr_fraction`).
Tek seferlik bir sıçrama için doğru; ama her 2.5 dakikada bir çağrılsa etkiler
**yanlışlıkla katlanarak birikirdi**.

Bunun yerine: ilaç uygulanmadan önceki referans değerler (`baseline_t_cycle`,
`baseline_sf_act`, `baseline_c_tau_av1`) **bir kez** saklanır, her karede o anki
mutlak hedef bu SABİT referanslardan yeniden hesaplanıp doğrudan atanır. Bir
önceki karenin değeri hiç okunmaz. `compute_absolute_targets()` fonksiyonunun
imzası bunu **yapısal olarak** garanti eder — kendi önceki çıktısını girdi
olarak alabilecek bir parametresi bile yoktur.

### 2.3 Veri kümeleri

| Dizin | Trajectory | Hasta | Satır | Fizik | Not |
|---|---|---|---|---|---|
| `data/transient_dataset_large` | 1560 | 780 | 26 520 | **eski** | Canlı modellerin eğitildiği veri |
| `data/transient_dataset_pilot_newphys` | 300 | 150 | 5 100 | **yeni** | 25 Ağustos pilotu (§8) |
| `data/transient_dataset` | 48 | 24 | — | eski | küçük, eski |
| `data/transient_dataset_smoketest` | 2 | 2 | 62 | eski | duman testi |

Her hasta 2 doz → 2 trajectory. Trajectory başına 17 kare (40 dk / 2.5 dk + 1).

### 2.4 Split (bölünme) mantığı — sızıntı YOK

`determine_split(patient_index)` — **hasta bazında**, saf fonksiyon:
```python
if patient_index >= 130: return "train"     # sonradan eklenen hastalar hep train
if patient_index % 10 < 8: return "train"
elif patient_index % 10 == 8: return "val"
else: return "test"
```
Bir hastanın TÜM trajectory'leri aynı split'e gider → **hasta sızıntısı yok**
(doğrulandı).

**Bilinen sınır:** `SPLIT_BOUNDARY_PATIENT_INDEX = 130` yüzünden val ve test
YALNIZCA ilk 130 hastadan gelir. Veri ne kadar büyürse büyüsün test kümesi
**13 hasta × 2 doz = 26 trajectory** kalır. Bu bilinçli bir karardı (eski/yeni
karşılaştırmalar anlamlı kalsın diye) ama istatistiksel gücü sınırlıyor.

### 2.5 Paralelleştirme, gerçek maliyet ve bir tuzak

`generate_transient_dataset.py` varsayılan olarak 6 worker process kullanır
(`DEFAULT_N_WORKERS = 6`). Hasta ÖRNEKLEMESİ ana process'te sırayla yapılır
(rng determinizmi için), sadece pahalı CircAdapt koşumu dağıtılır.

**Ölçülen maliyet** (AMD Ryzen 5 3600, 6 fiziksel / 12 mantıksal çekirdek;
12 trajectory ile benchmark, 40 dk pencere):

| Worker | 12 trajectory | Trajectory başına | **1560 trajectory** |
|---|---|---|---|
| 6 (varsayılan) | 129 sn | 10.8 sn | **~4.7 saat** |
| **12 (mantıksal çekirdekler)** | **84 sn** | **7.0 sn** | **~3.0 saat** |

Hyperthreading bu iş yükünde **%54 hızlanma** veriyor — `--n-workers 12` tek
satırlık değişiklikle 1.7 saat kazanılıyor.

> **GPU'nun bu işle İLGİSİ YOK.** CircAdapt derlenmiş bir C++ ODE çözücüsü;
> GPU kod yolu yok. Maliyetin tamamı CPU'da. Sinir ağı eğitimi (GPU'dan
> faydalanabilecek tek kısım) zaten ~2 dakika. Colab'ın değeri GPU olduğu için
> bu iş için yanlış araç: ücretsiz katmanın ~2 vCPU'su bu makineden **3-5 kat
> daha yavaş** olur (~14 saat). Anlamlı hızlanmanın tek yolu çok çekirdekli bir
> Linux VM (32 vCPU ≈ 55 dk) — CircAdapt'in Linux wheel'i mevcut.

> **TUZAK (yaşandı, duman testiyle yakalandı):** Windows'ta worker'lar modülleri
> **sıfırdan import eder**. Ana process'te `modul.BAYRAK = True` demek
> worker'lara **ULAŞMAZ**. Bayrak "açıkken" üretilen veri, kapalıyken
> üretilenle bit-bit aynı çıktı. Çözüm: bayraklar **ortam değişkeninden**
> okunuyor (`VIVAX_APPLY_BSA_Q0_FIX`, `VIVAX_DISABLE_PFC_DURING_DRUG`) —
> ortam değişkenleri child process'lere miras kalır.

---

## 3. Durum / aksiyon / hedef temsili

Dosya: `src/worldmodel/learned_dynamics/state_repr.py`

### 3.1 Durum vektörü (215 boyut)

```
[ LV basınç eğrisi, 100 nokta ]      100
[ LV hacim eğrisi,  100 nokta ]      100
[ 11 sürekli hasta kovaryatı  ]       11   yaş, kilo, boy, bazal nabız/SBP/DBP/SpO2,
                                            böbrek fn, karaciğer fn, potasyum, kalsiyum
[ komorbidite one-hot          ]       3   none / heart_failure / hypertension
[ o anki nabız (current_hr)    ]       1
                                     ---
                          TOPLAM      215   (TRANSIENT_STATE_DIM)
```

`current_hr` neden ayrı: `resample_trajectory()` zaman eksenini kendi
döngüsünün fraksiyonuna normalize ediyor, bu yüzden döngü SÜRESİ (dolayısıyla
nabzın mutlak büyüklüğü) eğrinin şeklinden kayboluyor. Transient'ta nabız her
karede değiştiği için ayrıca verilmesi gerekiyor.

### 3.2 Aksiyon vektörü (1 boyut)

`[normalize edilmiş plazma konsantrasyonu (mg/L)]`

Aksiyon, **hedef karenin** (next_state'in) konsantrasyonudur — o geçişi üreten
aksiyon.

### 3.3 Normalizasyon

`NormStats` sınıfı: her boyut için z-score (ortalama/std), **yalnızca train
split'inden** hesaplanır. std < 1e-6 olan boyutlar 1.0'a sabitlenir (one-hot
boyutlarda sıfıra bölme olmasın diye).

`norm_stats.json` HEM veri dizinine HEM checkpoint dizinine kaydedilir —
veri dizini sonradan değiştirilirse checkpoint kendi istatistiklerini
kaybetmesin diye (bu bir kez yaşandı ve kurtarma gerekti).

### 3.4 ÖLÇÜLEN KUSUR: girdi fazlalığı

`scripts/jepa_architecture_audit.py` ve doğrudan PCA analizi:

| Girdi | Boyut | Etkin rank | %99 varyans için gereken bileşen |
|---|---|---|---|
| LV basınç eğrisi | 100 | **2.9** | 6 |
| LV hacim eğrisi | 100 | **2.0** | 3 |
| İkisi birlikte | 200 | **3.2** | **7** |

**200 eğri boyutunun 193'ü fiilen fazlalık.** İki zararı:
1. Encoder'ın ilk katmanı (215→128) parametrelerinin neredeyse tamamını
   fazlalık girdiye harcıyor.
2. Gerçekten bağımsız bilgi taşıyan 14 hasta kovaryatı, 200'e 14 oranında
   boğuluyor.

**Düzeltme denemesi ve sonucu** (`scripts/jepa5_pca_state_experiment.py`):
200 ham eğri noktası yerine K adet PCA bileşeni. PCA yalnızca train
split'inden öğrenilir (sızıntı yok), checkpoint dizinine kaydedilir.

| Alan | PCA6 (21 boyut) | PCA12 (27) | PCA24 (39) | Mevcut (215 boyut) |
|---|---|---|---|---|
| EF | **0.2737** | 0.4662 | 0.3892 | 0.3901 |
| CO | 0.0031 | 0.0031 | 0.0031 | 0.0031 |
| HR | **0.5121** | 0.5514 | 1.2529 | 0.8906 |
| EDV | 1.2200 | 0.9538 | 1.7539 | **0.9853** |
| ESV | **0.5421** | 0.8369 | 0.9834 | 0.5475 |

**PCA6 karışık sonuç verdi:** 215 → **21 boyut** (10 kat küçülme, %98.9 varyans
korunuyor) ile EF %30, HR %43 iyileşiyor, ESV eşit — ama **EDV %24
kötüleşiyor**. Yani atılan bileşenler EDV için gerçek bilgi taşıyor olabilir.

Daha fazla bileşen (12, 24) yardımcı OLMUYOR, aksine kötüleştiriyor — yani
sorun "yeterli bilgi yok" değil, muhtemelen optimizasyon/ölçek etkileşimi.

**PCA + kovaryans birleşimi — ANTİ-SİNERJİK çıktı:**

| Alan | PCA6+cov0.04 | PCA6+cov0.15 | PCA6 (cov yok) | **v4 (215+cov)** | v3 (215) |
|---|---|---|---|---|---|
| EF | 0.3311 | 0.4514 | 0.2737 | **0.2532** | 0.3901 |
| CO | 0.0031 | 0.0031 | 0.0031 | 0.0031 | 0.0031 |
| HR | 0.8801 | 0.6524 | **0.5121** | 0.5918 | 0.8906 |
| EDV | 1.8713 | 1.9648 | 1.2200 | **0.8390** | 0.9853 |
| ESV | 0.6785 | 1.4891 | 0.5421 | **0.5228** | 0.5475 |

PCA6'ya kovaryans eklemek EF, HR, EDV ve ESV'nin **hepsini** kötüleştiriyor.
Ve tam boyutlu v4 (215 + kovaryans), tüm PCA varyantlarını EF/EDV/ESV'de
geçiyor (yalnızca nabızda PCA6-kovaryanssız önde).

**KARAR: PCA durum sıkıştırması BENİMSENMİYOR.** Girdi fazlalığı gerçek ve
ölçülmüş bir olgu (etkin rank 3.2/200), ama modele verdiği zarar PCA ile
düzeltilebilir cinsten değil. Durum temsili 215 boyut olarak kalıyor.

*Olası açıklama (ÖLÇÜLMEDİ, hipotez):* kovaryans terimi embedding
boyutlarını birbirinden ayrıştırmaya zorluyor; girdi 21 boyuta indiğinde
64 embedding boyutuna yayılacak ham bilgi azaldığı için bu zorlama zarar
veriyor olabilir.

---

## 4. Model mimarisi

Dosya: `src/worldmodel/learned_dynamics/model.py`

### 4.1 Bileşenler

Hepsi 3 katmanlı MLP (`Linear → ReLU → Linear → ReLU → Linear`):

| Bileşen | Girdi → Çıktı | Parametre |
|---|---|---|
| **Encoder** | 215 → 128 → 128 → 64 | 52 416 |
| **Predictor** (delta) | 65 → 128 → 128 → 64 | 33 216 |
| **GoalConditionedPredictor** | goal_net: 1 → 128 → 128 → 64 | 25 024 |
| **DecoderHead** | 64 → 128 → 128 → 5 | 25 477 |
| **TargetEncoder** | Encoder ile aynı mimari | 52 416 (eğitilmez) |

Toplam (v3): **102 917 parametre**. Embedding boyutu 64, gizli katman 128.

### 4.2 TargetEncoder — JEPA'yı JEPA yapan mekanizma

Encoder ile aynı mimari, ama:
- Ağırlıkları backprop ile DEĞİL, online Encoder'ın **hareketli ortalamasıyla**
  (EMA) güncellenir: `target = m·target + (1-m)·online`, m = 0.99
- Bu dala gradyan **hiç akmaz** (stop-gradient)

Neden: hedefi üreten ağ da serbestçe eğitilseydi, model her durumu aynı sabit
embedding'e eşleyip kaybı sıfırlar ("collapse") ama hiçbir şey öğrenmezdi.

### 4.3 İki predictor mimarisi

**A) Delta predictor (eski, v1/v2):**
```
embedding_{t+1} = embedding_t + predictor(embedding_t, action_t)
```
`predict_next_embedding()` TEK doğru kaynak — delta yorumu tüm dosyalarda
buradan alınır, tutarsızlık riski yapısal olarak kaldırılmıştır.

Neden delta (doğrudan tahmin yerine): aksiyon zayıfken MSE'yi minimize eden
doğrudan-tahmin modeli eğitim kümesinin ORTALAMA sonraki-embedding'ine
yakınsar (collapse). Delta'da aynı durumda en kolay çözüm delta≈0 — bu
fiziksel olarak DOĞRU davranışla örtüşür.

**B) Goal-conditioned predictor (v1'in bir kısmı, v3'ün tamamı):**
```
goal_embedding_t = embedding_baseline + goal_net(action_t)
embedding_{t+1}  = (1-α)·embedding_t + α·goal_embedding_t
```
- `embedding_baseline`: o trajectory'nin GERÇEK, ilaç öncesi (frame 0)
  embedding'i — rollout boyunca SABİT çapa
- `goal_net`: küçük MLP, sadece aksiyondan "bu ilaç seviyesinde sistem nereye
  yerleşir" farkını öğrenir
- `α = 0.7` **SABİT**

Bu, `compute_absolute_targets()`'ın CircAdapt tarafında zaten yaptığı şeyin
embedding uzayındaki karşılığı.

**α neden sabit:** öğrenilebilir α ile (ilk deneme) eğitim kaybı 200 epoch'ta
88 binden **566 trilyona** patladı, embedding_std 1250'den 252 milyona çıktı.
Sebep: α küçülürken goal_net'in bunu telafi etmek için çıktı ölçeğini
sınırsızca büyütebildiği bir **ölçek dejenerasyonu** (varyans cezası sadece
ALT sınır koyuyor, üst sınır yok).

**Yapısal avantaj:** `embedding_{t+1}`, `embedding_t` ile `goal_embedding_t`
arasındaki doğru parçası üzerinde bir noktadır — sınırsız toplamsal delta gibi
16 adımda katlanarak büyüyemez.

---

## 5. Kayıp fonksiyonları

### 5.1 JEPA 1.0 — iki ayrı faz

**Faz A (`train_jepa.py`), encoder + predictor:**
```python
prediction_loss = MSE(predicted_next_embedding, target_encoder(next_state))
var_loss        = mean(ReLU(1.0 - std_batch(embedding)))
loss = prediction_loss + 0.05 * var_loss
```

**Faz B (`train_decoder.py`), decoder — encoder DONDURULMUŞ:**
```python
loss = MSE(decoder(emb_baseline), true_scalars_baseline)
     + MSE(decoder(emb_drug),     true_scalars_drug)
```
Hem ilaç öncesi hem ilaçlı kareler kullanılıyor → decoder eğitim verisi 2 katına
çıkıyor.

### 5.2 JEPA 2.0 — uçtan uca (joint)

**Teşhis:** Faz A yalnızca embedding-uzayı MSE'sini optimize ediyor; decoder
SONRADAN, dondurulmuş encoder üstüne eğitiliyor. Yani JEPA'nın "iyi" bulduğu
embedding uzayının GERÇEK hedefle (skaler doğruluk) doğrudan bağlantısı yok.

```python
loss = prediction_loss
     + 0.05 * var_loss
     + w_dec * (MSE(decoder(emb), base_targets) + MSE(decoder(pred_emb), drug_targets))
```
`decoder_loss`, **predictor'ın ürettiği** embedding üzerinden hesaplanır →
decoder gradyanı encoder+predictor'a GERİ AKAR.

`w_dec` taraması (0.3 / 0.5 / 1.0 / 2.0): **0.5 kazandı**. 1.0 fazla agresif —
uzun ufukta ESV bozuluyordu (adım 9'dan sonra hata büyüyor).

### 5.3 JEPA 3.0 — goal-conditioned + joint

```python
loss = prediction_loss
     + 0.05  * var_loss
     + 1e-3  * mean(embedding²)          # L2 üst sınır
     + 0.5   * decoder_loss
```
Predictor goal-conditioned, α = 0.7 sabit.

### 5.4 JEPA 4.0 — kovaryans terimi eklendi (25 Ağustos, YENİ)

VICReg'in (arXiv:2105.04906) **üç** terimi var: değişmezlik, varyans,
**kovaryans**. Bizde kovaryans YOKTU.

```python
def covariance_regularization(embeddings):
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / (n - 1)
    off_diagonal = cov - diag(diagonal(cov))
    return off_diagonal.pow(2).sum() / dim
```

```python
loss = prediction_loss + 0.05*var_loss + 0.04*cov_loss + 1e-3*L2 + 0.5*decoder_loss
```

Sonuçlar §9.2'de — bu, oturumun **en büyük tek iyileştirmesi**.

### 5.5 L2 ↔ varyans "çelişkisi" — ÖLÇÜLDÜ ve ÇÜRÜTÜLDÜ

**Hipotez:** `L2` cezası embedding büyüklüğünü küçültmeye, `var_loss` her
boyutun std'sini 1.0'a büyütmeye çalışıyor. 64 boyutta her boyut std=1.0 olsa
`||e|| ≈ 8` olurdu; ölçülen `||e|| ≈ 3.5`. Yani L2 kazanıyor ve varyans
hedefine hiç ulaşılamıyor (kovaryans terimi eklendikten sonra bile 64/64
boyutun std'si 1.0'ın altında). Bu bir kusur mu?

**Test** (`scripts/jepa4b_l2_conflict_experiment.py`, kovaryans 0.04 sabit):

| Alan | l2 = 1e-3 (mevcut) | l2 = 1e-4 | l2 = 0 |
|---|---|---|---|
| EF | **0.2532** | 0.3948 | 0.3728 |
| CO | 0.0031 | 0.0031 | 0.0031 |
| HR | **0.5918** | 0.6646 | 0.6817 |
| EDV | **0.8390** | 1.2651 | 1.2536 |
| ESV | **0.5228** | 0.8339 | 0.7265 |

**SONUÇ: hipotez ÇÜRÜTÜLDÜ.** Mevcut L2 ağırlığı 5 alanın 5'inde de en iyi;
azaltmak ya da kaldırmak belirgin şekilde kötüleştiriyor (EDV'de %50'ye varan
bozulma). L2 cezası faydalı iş yapıyor. Yanlış olan **varyans hedefinin 1.0
olması** — bu ölçekte ulaşılabilir bir hedef değil ve ulaşılmaması zarar
vermiyor. Varyans terimi fiilen sabit bir ceza ödüyor; kolaps önlemeyi
gerçekte **kovaryans terimi + EMA/stop-gradient** yapıyor.

---

## 6. Eğitim prosedürü

| Parametre | Değer |
|---|---|
| Optimizer | Adam |
| Öğrenme oranı | 3e-4 (transient), 1e-3 (eski tek-adımlı MVP) |
| Batch | 64 |
| Epoch | 200 |
| EMA momentum | 0.99 (sabit, schedule YOK) |
| Cihaz | CPU (GPU zorunlu değil) |
| Model seçimi | en iyi val_loss checkpoint'i |
| Süre | ~2 dakika / koşum (1560 trajectory, CPU) |

**Önemli:** eğitim maliyeti ihmal edilebilir. Pahalı olan **veri üretimi**
(CircAdapt).

### 6.1 Iraksama sorunu ve gerçek nedeni

JEPA 3.0 eğitimi ~epoch 9-12'de ıraksıyordu (train_loss > 1e6).

**Denenen ve İŞE YARAMAYAN çözümler:**
- Gradyan kırpma (max_norm=1.0): ıraksama 9 → 12. epoch'a ötelendi, sonuç aynı
- Düşük öğrenme oranı (1e-4): hem ıraksadı HEM sonuçlar kötüleşti (EF 0.38→0.51)

Bu noktada "erken durdurma zaten çözüyor, uğraşmayın" sonucuna varılmıştı.

**GERÇEK ÇÖZÜM (25 Ağustos):** kovaryans terimi eklenince ıraksama **tamamen
ortadan kalktı** (cov=0.01 / 0.04 / 0.15 hiçbirinde ıraksama yok; cov=0.0
kontrol grubunda var). Yani kök neden **bilgisel çökme / gizli uzay
kaymasıydı** — literatürdeki "latent activations drift outside the decoder's
typical range → loss divergence" tarifiyle birebir örtüşüyor.

---

## 7. Decoder ve klinik metrikler

### 7.1 Neden 5 bağımsız çıktı (cebirsel türetme DEĞİL)

Decoder embedding → [EF, CO, HR, EDV, ESV], beşi de bağımsız regresyon.
EF/CO'nun EDV/ESV/HR'den cebirsel türetilmesi **denendi ve ÖLÇÜMLE ÇÜRÜTÜLDÜ**:

`scripts/algebraic_decoder_experiment.py` — 3 çıktılı decoder (HR/EDV/ESV) +
formülle EF/CO türetme. Sonuç: **CO R² -38 ile -94 arasına çöktü** (mevcut
5-başlı decoder'da -0.3..+0.2 idi).

Neden: `SV = EDV - ESV`, birbirine yakın iki büyük sayının farkı
(korelasyon 0.68). CO'nun o zamanki neredeyse-sıfır gerçek varyansına karşı bu
çıkarma, EDV/ESV gürültüsünü katastrofik şekilde büyütüyor.

> **Not:** Bu deney ESKİ fizikle (CO sabit) yapıldı. Yeni fizikle CO'nun gerçek
> varyansı 178 kat arttığı için, cebirsel türetme YENİ VERİYLE tekrar
> denenmeye değer olabilir — **henüz denenmedi.**

---

## 8. Kardiyak debinin (CO) sabit kalması — kök neden ve çözüm

### 8.1 Bulgu

Eski eğitim verisinde CO, **780 hastanın tamamında** ortalama 5.094,
standart sapma 0.004 (%0.08 varyasyon). Komorbiditeye göre bile fark yok
(kalp yetmezliği 0.0042, hipertansiyon 0.0041, sağlıklı 0.0040).

Sonuç: **R² CO için anlamsız bir metrik** — gerçek varyans ~sıfırken en ufak
gürültü R²'yi savuruyor. Bu, "CO R² seed'e göre -0.48 ile +0.21 arası
değişiyor" gözleminin tek açıklaması.

### 8.2 İki ayrı mekanizma

CircAdapt'in **PFC** (PressureFlowControl — basınç-akış düzenleyici) bileşeni:

**Mekanizma 1 — hedef debi hiç kişiselleştirilmiyordu.**
PFC'nin `q0` (hedef akış) parametresi projenin hiçbir yerinde okunmuyordu.
Varsayılan 8.5e-5 m³/s ≈ **5.10 L/dk** — tam olarak veri setindeki sabit
değer. Yani 40 kilodan 130 kiloya her hasta aynı, vücut büyüklüğünden bağımsız
debiye kalibre ediliyordu.

*Düzeltme:* `q0` hastanın vücut yüzey alanına (BSA, Mosteller) göre, klinik
kardiyak indeks konvansiyonuyla 1.73 m² referansına oranlanıyor.
Bayrak: `integrate_drug_with_circadapt.APPLY_BSA_Q0_FIX`.

**Mekanizma 2 — ilaç etkisi her karede geri alınıyordu.**
PFC, `beta_blocker` / `positive_inotrope` sınıflarında **AKTİF** kalıyordu
(yalnızca `vasodilator`'da `is_active = False` yapılıyordu). Yani ilaç nabzı
düşürse bile PFC her karede debiyi hedefine geri çekip etkiyi iptal ediyordu.

*Düzeltme:* ilaç penceresi boyunca PFC devre dışı.
Bayrak: `transient_integration.DISABLE_PFC_DURING_DRUG`.

### 8.3 Pilot doğrulaması (300 trajectory, 51.8 dk, 0 kesinti)

**Veri tarafı:**

| Ölçüm | Eski fizik | Yeni fizik | Değişim |
|---|---|---|---|
| Hastalar arası CO std | 0.0042 | 0.7401 | **178×** |
| Zaman içi CO değişimi | %0.23 | %3.88 | **17×** |
| CO–kilo korelasyonu | −0.028 | **+0.956** | fizyolojik ilişki kuruldu |
| CO aralığı (L/dk) | 5.08–5.10 | 4.16–7.08 | gerçek klinik aralık |

**Model tarafı (JEPA 3.0, pilot veriyle eğitildi):**

| Alan | R² | MAE |
|---|---|---|
| **CO** | **0.987** (eskiden ~0.12, anlamsız) | 0.070 |
| EF | 0.998 | 0.416 |
| HR | 0.995 | 0.942 |
| EDV | 0.999 | 0.438 |
| ESV | 0.999 | 0.598 |

**Gerçek hastalarda uçtan uca (12 dağılım-içi kombinasyon):**

| Alan | Canlı model (1560 traj, eski fizik) | Pilot (300 traj, yeni fizik) |
|---|---|---|
| EF | 0.819 | **0.587** |
| CO | 0.0031 (anlamsız) | **0.071 (anlamlı)** |
| HR | 2.007 | 2.015 (aynı) |
| EDV | 1.790 | **0.748** (2.4× iyi) |
| ESV | 0.570 | 0.566 (aynı) |

**Beş kat az veriyle EDV'de 2.4 kat iyileşme.**

### 8.4 Bayraklar neden VARSAYILAN KAPALI

Canlı JEPA modelleri **eski fizikle** üretilmiş veriyle eğitildi. Bayrağı veri
yeniden üretilmeden açmak, uygulamanın YENİ fizikli bir "gerçek" eğriyi ESKİ
fizikle eğitilmiş modelle karşılaştırmasına yol açar.

> **Bu bir kez yaşandı:** Hasta A'da CO_true 5.66 çıkarken model 5.09'da sabit
> kaldı, model bozulmuş gibi göründü. Bozulmamıştı — karşılaştırma tutarsızdı.

---

## 9. Değerlendirme protokolleri

### 9.1 İki farklı protokol ve aralarındaki KRİTİK fark

**A) Sentetik test kümesi** (`rollout_evaluate.py`):
- 26 trajectory (13 hasta × 2 doz)
- Frame 0'ın GERÇEK embedding'inden başla
- Her adımda: predictor(mevcut embedding, GERÇEK konsantrasyon)
- **State modelin KENDİ tahmini** — teacher forcing YOK, gerçek otoregresif
- Her adımda decoder ile EF/CO/HR/EDV/ESV'ye çevir, CircAdapt'in gerçeğiyle karşılaştır

**B) Gerçek-hasta benchmark'ı** (`scripts/real_patient_benchmark.py`, YENİ):
- `configs/patients.yaml`'daki 6 isimlendirilmiş hasta × 3 desteklenen ilaç
- Aynı otoregresif protokol
- **Dağılım içi / dağılım dışı AYRI raporlanır**

> **KRİTİK BULGU:** A protokolü YANILTICI. Sentetik test kümesi, eğitim
> verisini üreten AYNI sanal hasta örnekleyicisinden geliyor — "model kendi
> dağılımında ne kadar iyi" sorusunu ölçüyor. JEPA 2.0 bu kümede 3/3 seed'de
> kazanırken, 6 gerçek hastanın 5'inde nabızda KAYBETTİ.
>
> **Model seçimi B protokolüne bakmalı.**

### 9.2 Persistence (naif) taban çizgi

"Hiçbir şey tahmin etme, t=0 değerini kopyala" stratejisinin MAE'si:

| EF | CO | HR | EDV | ESV |
|---|---|---|---|---|
| 0.55 | 0.0043 | 2.26 | 3.45 | 0.76 |

Uzun süre **hiçbir model bunu geçemedi** (CO hariç). JEPA 3.0 geçen ilk model.

### 9.3 Dağılım dışı (ekstrapolasyon) tuzağı

Eğitim verisindeki trajectory pik konsantrasyonları: **[0.0325, 0.3251] mg/L**.

| İlaç | Gerçek hastalarda pik | Durum |
|---|---|---|
| beta_bloker | 0.1626 | dağılım içi (z = −0.11) |
| dobutamine | 0.0998 | dağılım içi (z = −0.54) |
| **digoxin** | **0.0010** | **eğitim minimumunun 32 KATI ALTINDA** |

Digoksin kombinasyonlarında hata her modelde 2-3 kat yüksek. Bu satırlar
ortalamaya karıştırıldığında **yanlış model seçtiriyordu** (nabızda v1
kazanıyor görünüyordu; ayrıştırınca v3'ün kazandığı ortaya çıktı).

*Alınan önlem:* benchmark iki alt kümeyi ayrı raporluyor; Streamlit, seçilen
ilaç/doz bu aralığın dışındaysa kırmızı ekstrapolasyon uyarısı gösteriyor.

---

## 10. Model varyantları ve karşılaştırmalı sonuçlar

### 10.1 Varyant tanımları

| Ad | Predictor | Decoder eğitimi | Checkpoint |
|---|---|---|---|
| **v1 hibrit** | alan bazlı karışım | ayrı faz | `dynamics_jepa_goal_a0.7_l2_1e-3_seed0` + `dynamics_jepa_transient_1560run_1560data_seed0` |
| **v2 joint** | delta | uçtan uca | `dynamics_jepa2_joint_seed0` |
| **v3 goal+joint** | goal-conditioned | uçtan uca | `dynamics_jepa3_goal_joint_seed0` |
| **v4 +kovaryans** | goal-conditioned | uçtan uca + cov | `dynamics_jepa4_cov0.04_seed0` |

v1'in alan bazlı karışımı (`JEPA_FIELD_SOURCE`):
`{ef: delta, co: delta, hr: goal, edv: goal, esv: goal}`

### 10.2 Sentetik test kümesi (pooled MAE, 1560 veri)

| Alan | v1 | v2 | v3 | **v4 (cov=0.04)** | persistence |
|---|---|---|---|---|---|
| EF | — | — | 0.3901 | **0.2532** | 0.55 |
| CO | — | — | 0.0031 | 0.0031 | 0.0043 |
| HR | — | — | 0.8906 | **0.5918** | 2.26 |
| EDV | — | — | 0.9853 | **0.8390** | 3.45 |
| ESV | — | — | 0.5475 | **0.5228** | 0.76 |

v4, v3'e göre: EF **%35**, HR **%34**, EDV **%15** daha iyi.

### 10.3 Gerçek hastalar, dağılım içi (12 kombinasyon, ortalama MAE)

| Alan | v1 | v2 | v3 | **v4 (+kovaryans)** |
|---|---|---|---|---|
| EF | 1.1415 | 0.9354 | 0.8191 | **0.5605** |
| CO | 0.0031 | 0.0037 | 0.0031 | 0.0031 |
| HR | 2.0118 | 2.7290 | **2.0073** | 2.0284 |
| EDV | 2.2127 | 2.1980 | 1.7898 | **1.6412** |
| ESV | 1.2481 | 0.9711 | 0.5700 | **0.3752** |

Kaç kombinasyonda kazandı (12 üzerinden):

| Alan | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| EF | 1 | 1 | 3 | **7** |
| CO | **5** | 2 | 3 | 2 |
| HR | **5** | 2 | 4 | 1 |
| EDV | 3 | 3 | 3 | 3 |
| ESV | 1 | 1 | 2 | **8** |

> **BU TABLO TEK TOHUMDAN (t0) — ve üç tohumla tekrarlandığında kazanç
> KAYBOLDU. Aşağıdaki §10.6'ya bakmadan bu tabloya dayanarak karar
> vermeyin.**

### 10.4 Tohum (seed) sağlamlığı — v3

| Alan | v1 | v2 | v3·t0 | v3·t1 | v3·t2 |
|---|---|---|---|---|---|
| EF | 1.142 | 0.935 | 0.819 | 0.804 | **0.558** |
| HR | 2.012 | 2.729 | 2.007 | **1.909** | 2.080 |
| EDV | 2.213 | 2.198 | 1.790 | **1.551** | 1.673 |
| ESV | 1.248 | 0.971 | 0.570 | **0.370** | 0.439 |

**Üç tohumun üçü de** EF/EDV/ESV'de v1 ve v2'yi geçiyor → tohum şansı değil.
Canlı model bilinçli olarak t0'da bırakıldı (seçimi aynı 12 kombinasyona
bakarak yapmak seçim yanlılığı olurdu).

### 10.6 v4 (kovaryans) — 3 TOHUM DOĞRULAMASI: doğruluk kazancı SAHTE ÇIKTI

Tek tohumdaki (t0) çarpıcı sonuçlar üç tohumla tekrarlandığında dağıldı:

| Alan | v4 t0 | v4 t1 | v4 t2 | **v4 ort.** | v3 t0 | v3 t1 | v3 t2 | **v3 ort.** |
|---|---|---|---|---|---|---|---|---|
| EF | 0.2532 | 0.4853 | 0.4221 | **0.387** | 0.3901 | 0.4322 | 0.3443 | **0.389** |
| CO | 0.0031 | 0.0031 | 0.0031 | 0.0031 | 0.0031 | 0.0031 | 0.0031 | 0.0031 |
| HR | 0.5918 | 0.7784 | 0.9249 | **0.765** | 0.8906 | 0.5925 | 1.1199 | **0.868** |
| EDV | 0.8390 | 0.9628 | 1.7881 | **1.197** | 0.9853 | 0.9226 | 1.2070 | **1.038** |
| ESV | 0.5228 | 0.6427 | 0.8127 | **0.659** | 0.5475 | 0.6490 | 0.6067 | **0.601** |

Aynı tohumda v3'ü geçme sayısı: EF 1/3, HR 2/3, EDV 1/3, ESV 2/3.

**SONUÇ — dürüst okuma:**

| Kovaryans teriminin etkisi | Tekrarlanabilir mi |
|---|---|
| **Iraksamayı ortadan kaldırma** | **EVET** — 3/3 tohumda ıraksama YOK (v3: 3/3 ıraksıyordu) |
| **Etkin rank 13.3 → 19.6, kopya boyut çifti 93 → 0** | **EVET** — yapısal ölçüm |
| Doğruluk iyileştirmesi | **HAYIR** — ortalamada EF/CO berabere, HR %12 iyi, EDV %15 ve ESV %10 KÖTÜ |

Ayrıca v4'ün tohumlar arası dağılımı v3'ten **daha geniş** (EDV 0.839–1.788
vs 0.923–1.207) — kovaryans ağırlığı 0.04 kararsız bir noktada olabilir.

**Alınan karar:** kovaryans terimi **kararlılık için** korunuyor (ıraksamayı
gerçekten ve tekrarlanabilir şekilde çözüyor), ama **doğruluk iyileştirmesi
olarak sunulmuyor**. Canlı varsayılan **v3'te kalıyor**.

> **METODOLOJİK DERS:** §10.4'te v3 için üç tohum disiplini uygulanmış ve
> "tek tohumlu kazanç, tohum gürültüsünden ayrılamaz" denmişti. v4'ün tek
> tohumlu sonucuna dayanarak "EF %32 iyileşti" denmesi tam da bu tuzağa
> düşmekti. **Hiçbir mimari değişiklik üç tohumda doğrulanmadan
> benimsenmemeli.**

### 10.5 Veri ölçeğinin etkisi (260 → 1560 trajectory)

| Metrik | 260-veri R² | 1560-veri R² |
|---|---|---|
| EF | 0.141 ± 0.327 | **0.991 ± 0.001** |
| CO | −0.006 ± 0.031 | 0.128 ± 0.003 |
| HR | −0.127 ± 0.200 | **0.974 ± 0.001** |
| EDV | −0.202 ± 0.133 | **0.931 ± 0.005** |
| ESV | 0.320 ± 0.171 | **0.989 ± 0.001** |

Ortalamaya kaçış (var(tahmin)/var(gerçek)): EDV'de 0.06 → **1.07**.
Yön hatası: EF'de %75 (yazı-turadan kötü) → **%24**.

---

## 11. Denenen ve ÖLÇÜMLE ÇÜRÜTÜLEN fikirler

> Bu bölüm önemli: bunlar makul görünen ama ölçümün desteklemediği fikirler.
> **Tekrar önerilmemeli.**

| # | Fikir | Sonuç |
|---|---|---|
| 1 | **Cebirsel decoder** — EF/CO'yu EDV/ESV/HR'den formülle türet | CO R² −38..−94'e çöktü. (Not: eski fizikle test edildi, yeni fizikle tekrar denenebilir) |
| 2 | **Hız-farkındalıklı goal_net** — konsantrasyonun değişim hızını ek girdi ver | Erken pencere EF'si kötüleşti (0.979 → 0.951), eğitim ıraksadı |
| 3 | **Sınırlı (tanh) delta** — `delta = M·tanh(raw/M)` | Ölçülebilir fayda yok (EF 0.992 vs 0.991) |
| 4 | ~~**α'nın gecikme yarattığı teorisi**~~ | **BU SATIRIN KENDİSİ DÜZELTİLDİ** -- bkz. aşağıdaki not. Eski iddia ("α düşürülünce erken pencere iyileşti") 3-tohumlu ölçümle ÇÜRÜTÜLDÜ: erken pencerede α=0.7 en iyi. |
| 5 | **Gerçek hastaların dağılım dışı olduğu** | Çürütüldü: 6 hastanın hiçbirinde \|z\|>2 yok; "düş-sonra-toparla" nabız şekli eğitim verisinin %100'ünde var |
| 6 | **Iraksamanın gradyan kırpma/lr ile çözülemezliği** | KISMEN ÇÜRÜTÜLDÜ: kırpma ve lr işe yaramadı ama **kovaryans terimi ıraksamayı tamamen çözdü** |
| 10 | **L2 cezasının varyans terimiyle çeliştiği** | Çürütüldü: L2=1e-3 tüm alanlarda en iyi; kaldırmak EDV'yi %50 kötüleştiriyor (§5.5) |
| 11 | **Daha fazla PCA bileşeninin daha iyi olacağı** | Çürütüldü: PCA12 ve PCA24, PCA6'dan KÖTÜ (§3.4) |
| 12 | **PCA sıkıştırmanın modeli iyileştireceği** | Çürütüldü: tam boyutlu v4, tüm PCA varyantlarını EF/EDV/ESV'de geçiyor; PCA+kovaryans anti-sinerjik (§3.4) |
| 7 | **hidden_dim 128→256 (kapasite artışı)** | Tüm metriklerde marjinal kötüleşme + tohumlar arası std 2-4× büyüdü |
| 8 | **finetune_rollout (çok adımlı ince ayar)** | 260-veride büyük fayda (EF R² −0.615→0.141), **1560-veride faydasız/hafif zararlı** |
| 9 | **Exposure bias'ın (dağılım kayması) sorun olduğu** | Ölçüldü: goal-conditioned modelde rollout kayması **1.00×** — sorun DEĞİL |
| 13 | **Varyans hedefinin (gamma) düşürülmesinin kazanç getireceği** | KARAR VERİLEMEDİ: gamma=0.33 ortalamada EF %25, EDV %22 daha iyi ama p=0.24–0.62 ile eşiği geçemiyor — test kümesi 26 trajectory ile yetersiz güçte (FAZ 1.3) |
| 14 | **Varyans teriminin tamamen kaldırılabileceği** | Reddedildi: val kaybı %21 daha iyi ama rollout MAE'si HR/EDV'de daha kötü, 5 alanın 5'inde yön tutarsız; embedding 25 kat büyüyor (FAZ 1.3) |
| 15 | **Val kaybının model seçimi için yeterli olduğu** | Çürütüldü: "varyans kapalı" varyantı val'de %21 önde ama rollout'ta geride. **Model seçimi rollout metriğine bakmalı** (FAZ 1.3) |
| 16 | **α=0.5'in α=0.7'den iyi olabileceği** | Reddedildi: erken pencerede α arttıkça hata monoton azalıyor; havuzlanmışta ikisi eşit, yön 3 tohumda tutarsız (FAZ 1.4) |

### 11.1 DÜZELTME: 4 numaralı "çürütülmüş fikir" hatalıydı

4 numaralı satır, α'nın erken pencerede yarattığı etkiyi **ters** kaydediyordu.
FAZ 1.4'te (3 tohum, aynı eğitim tarifi, MAE ölçütü) yapılan kontrollü
ölçüm şunu gösterdi:

**Erken pencere (ilk 4 kare) -- ortalama MAE, 3 tohum:**

| Alan | α=0.3 | α=0.5 | **α=0.7** |
|---|---|---|---|
| EF | 0.6122 | 0.5393 | **0.5043** |
| HR | 1.4827 | 1.1797 | **1.0452** |
| EDV | 2.9447 | 2.1951 | **1.8099** |
| ESV | 0.9476 | **0.8527** | 0.8583 |

Erken pencerede **α arttıkça hata monoton azalıyor** — eski kayıttaki
"α düşürülünce erken pencere iyileşti" iddiasının tam tersi.

**Eski ölçüm neden yanlıştı:** (a) tek tohumdu, (b) farklı eğitim
koşumlarından gelen checkpoint'leri karşılaştırıyordu (kovaryans terimi
ve erken durdurma yoktu), (c) MAE yerine R² kullanıyordu — CO'da olduğu
gibi R², gerçek varyansın küçük olduğu yerlerde yanıltıcı olabiliyor.

**Ders:** "çürütülmüş" olarak kaydedilen bir bulgu da yanlış olabilir.
Bu tablodaki maddeler, kontrollü çok-tohumlu ölçümle üretilmedilerse
tekrar sınanmalı.

---

## 12. AÇIK KUSURLAR ve öncelik sırası

### 12.1 Kapatıldı (25 Ağustos)

| Kusur | Durum |
|---|---|
| Kayıp fonksiyonu uyumsuzluğu (decoder ayrı fazda) | ÇÖZÜLDÜ — joint eğitim |
| Genelleme zayıflığı (v2'nin nabız gerilemesi) | ÇÖZÜLDÜ — goal-conditioned |
| Bilgisel çökme (kovaryans terimi yok) | ÇÖZÜLDÜ — etkin rank 13.3→19.6, kopya boyut çifti 93→0 (yapısal, 3 tohumda geçerli). **Ancak bu doğruluk kazancına DÖNÜŞMÜYOR** (§10.6) |
| Eğitim ıraksaması | ÇÖZÜLDÜ — kovaryans terimi, 3/3 tohumda ıraksamayı ortadan kaldırıyor (v3: 3/3 ıraksıyordu). Kovaryans teriminin **tek tekrarlanabilir faydası** bu |
| CO'nun sabit olması | KÖK NEDEN ÇÖZÜLDÜ — veri yeniden üretimi bekliyor |
| Digoksin ekstrapolasyonunun gizli olması | ÇÖZÜLDÜ — uyarı + ayrı raporlama |
| Sentetik test kümesinin yanıltması | ÇÖZÜLDÜ — gerçek-hasta benchmark'ı |

### 12.2 AÇIK

| # | Kusur | Kanıt | Öncelik | Durum |
|---|---|---|---|---|
| 1 | ~~Girdi fazlalığı~~ — 200 eğri boyutunun 193'ü gereksiz | PCA: etkin rank 3.2/200 | — | **ÖLÇÜLDÜ ama DÜZELTİLEMEDİ** — PCA sıkıştırma denendi, v4'ten kötü; anti-sinerjik (§3.4). Fazlalık gerçek, ama zararı PCA ile giderilemiyor. Durum temsili değişmiyor. |
| 2 | ~~L2 ↔ varyans çelişkisi~~ | — | — | **ÇÜRÜTÜLDÜ** — L2=1e-3 en iyi (§5.5) |
| 3 | **Etkin rank hâlâ düşük** — 19.6/64 (kovaryanstan sonra 13.3'ten yükseldi) | Denetim çıktısı | Orta | Açık |
| 4 | **Test kümesi 13 hastada sabit** — veri büyüse de büyümüyor | `SPLIT_BOUNDARY_PATIENT_INDEX=130` | Orta | Açık |
| 5 | **v4'ün gerçek-hasta benchmark'ı** | — | Yüksek | Ölçülüyor |
| 6 | **v4 tek tohumda ölçüldü** | — | Yüksek | Açık |
| 7 | **EMA momentum sabit 0.99, schedule yok** | literatürde schedule yaygın | Düşük | Açık |
| 8 | **Tek ilaç varsayımı** — kombinasyon etkisi öğrenilmiyor | `run_jepa_rollout` tek ilaç | Düşük (kapsam) | Açık |
| 9 | **Sadece 2 ilaç sınıfı** (beta_blocker, positive_inotrope) | `SUPPORTED_DRUG_CLASSES` | Düşük (kapsam) | Açık |
| 10 | **Bootstrap güven aralığı yok** | hesaplanmadı | Düşük | Açık |

### 12.3 Varyans teriminin gerçek işlevi (yeni anlayış)

L2 deneyinin yan bulgusu: varyans terimi hedefine (std ≥ 1.0) **hiçbir
yapılandırmada ulaşamıyor** ve ulaşamaması zarar vermiyor. Yani kolaps
önlemeyi fiilen **EMA/stop-gradient + kovaryans terimi** yapıyor; varyans
terimi sabit bir ceza ödemekten öteye geçmiyor.

Bu, denenmemiş bir sadeleştirme fırsatı: varyans hedefini gerçekçi bir
değere (ör. ölçülen ortalama std olan ~0.33) çekmek ya da terimi tamamen
kaldırıp kovaryansa güvenmek. **Test edilmedi.**

---

## 13. Dosya haritası

### 13.1 Çekirdek model kodu (`src/worldmodel/learned_dynamics/`)

| Dosya | İşlevi |
|---|---|
| `model.py` | Encoder, Predictor, GoalConditionedPredictor, DecoderHead, EMA güncelleme |
| `state_repr.py` | Durum/aksiyon vektörü kurulumu, NormStats (z-score) |
| `dataset.py` | Tek-adımlı MVP dataset'i, `load_norm_stats_or_raise` |
| `transient_dataset.py` | Zaman-içi dataset — ardışık kare çiftleri, baseline_state |
| `train_jepa.py` | Ortak eğitim döngüsü + `variance_regularization` + `covariance_regularization` |
| `train_jepa_transient.py` | İnce sarmalayıcı (transient dataset ile çağırır) |
| `train_decoder.py` | Ayrı faz decoder eğitimi |
| `train_jepa2_joint.py` | JEPA 2.0 (uçtan uca, delta predictor) |
| `train_jepa3_goal_joint.py` | **JEPA 3.0 — şu anki en iyi kalıcı modül** |
| `rollout_evaluate.py` | Otoregresif değerlendirme + R² |
| `finetune_rollout.py` | Çok adımlı ince ayar (1560'ta faydasız) |
| `evaluate.py` | Tek adımlı değerlendirme |

### 13.2 Veri üretimi ve entegrasyon

| Dosya | İşlevi |
|---|---|
| `integrate_drug_with_circadapt.py` | CircAdapt kalibrasyonu, ilaç etkisi uygulama, `APPLY_BSA_Q0_FIX` |
| `transient_integration.py` | Kare kare CircAdapt sürücüsü, `DISABLE_PFC_DURING_DRUG` |
| `scripts/generate_transient_dataset.py` | Paralel veri üretimi (6 worker) |
| `scripts/generate_dynamics_dataset.py` | Tek-adımlı MVP verisi, `sample_synthetic_patient`, `resample_trajectory` |

### 13.3 Deney ve denetim scriptleri (geçici/araştırma)

| Dosya | İşlevi |
|---|---|
| `scripts/real_patient_benchmark.py` | **KALICI** — model seçiminin dayandığı ölçüm |
| `scripts/jepa_architecture_audit.py` | **KALICI** — bilgisel çökme, drift, exposure bias teşhisi |
| `scripts/jepa3_goal_joint_experiment.py` | v3 deneyi |
| `scripts/jepa4_covariance_experiment.py` | Kovaryans ağırlığı taraması |
| `scripts/jepa4b_l2_conflict_experiment.py` | L2 ↔ varyans çelişkisi testi |
| `scripts/jepa5_pca_state_experiment.py` | PCA ile durum sıkıştırma |
| `scripts/joint_jepa_decoder_experiment.py` | v2 deneyi + decoder_loss_weight taraması |
| `scripts/algebraic_decoder_experiment.py` | Cebirsel decoder (çürütüldü) |
| `scripts/goal_jepa_velocity_experiment.py` | Hız-farkındalıklı goal_net (çürütüldü) |
| `scripts/bounded_delta_experiment.py` | Sınırlı delta (çürütüldü) |
| `scripts/generalization_gap_diagnosis.py` | Dağılım uzaklığı teşhisi |
| `scripts/pilot_regen_new_physics.py` | Yeni fizikli pilot veri üretimi |
| `scripts/pilot_evaluate_new_physics.py` | Pilot değerlendirmesi (iki soru) |
| `scripts/pilot_real_patient_check.py` | Pilot modelin gerçek hastalarda doğrulanması |
| `scripts/pfc_transient_smoketest.py` | PFC açık/kapalı karşılaştırması |

---

## 14. CircAdapt ile ilgili kritik bilgiler (tuzaklar)

Bunlar sessizce yanlış sonuç üreten, deneyerek bulunmuş davranışlar:

1. **Parameter mutasyonu:** `model[bileşen][parametre]` bir `Parameter` nesnesi
   döndürür. Alıp içindeki elemanı değiştirip **geri atarsan** değişiklik
   SESSİZCE geri alınır. Doğru kullanım: sadece öğe ataması yap, geri atama
   YAPMA.

2. **`Timings.tau_av` doğrudan değiştirilemez:** her adımda
   `c_tau_av0 + c_tau_av1 * t_cycle` formülünden yeniden hesaplanır. Katsayıyı
   (`c_tau_av1`) değiştirmek gerekir.

3. **PFC, `ArtVen.p0` değişikliğini nötralize eder:** sadece `ArtVen.p0`
   artırmak SyArt basıncını değiştirmiyor (91.49→91.49 mmHg); `PFC.p0` ile
   birlikte artırınca kalıcı yükseliş oluyor (91.49→118.94 mmHg).

4. **`ModelCrashed` normal bir durum:** bazı hasta/ilaç kombinasyonlarında
   sayısal kararsızlık olabilir; `run_stable()` bir "ısınma" turu ile tekrar
   dener.

5. **`model["Solver"]["t"]` her çağrıda sıfırlanır** — geçen toplam süreyi
   Python tarafında saymak gerekir.

6. **`General.t_cycle` hasta bazal nabzına kalibre edilmeli** — eskiden her
   hasta için CircAdapt'in jenerik 0.85 s (~70.6 bpm) değeri kullanılıyordu.

---

## 15. Şu anki canlı yapılandırma

```
streamlit_app.py
├── JEPA_MODEL_DIR_V3 = models/dynamics_jepa3_goal_joint_seed0   ← VARSAYILAN
├── JEPA_MODEL_DIR_GOAL / _DELTA (v1 hibrit)
├── JEPA_MODEL_DIR_V2 (karşılaştırma)
├── JEPA_TRAIN_CONC_MIN/MAX = 0.0325 / 0.3251  (ekstrapolasyon uyarısı)
└── JEPA_WINDOW_MIN = 40.0, FRAME_INTERVAL = 2.5

integrate_drug_with_circadapt.APPLY_BSA_Q0_FIX      = False  (env ile açılır)
transient_integration.DISABLE_PFC_DURING_DRUG        = False  (env ile açılır)
```

Testler: **218/218 geçiyor**.

---

## 16. Bir sonraki adım için somut öneriler

### 16.1 Hemen yapılması gerekenler (ucuz, yüksek değer)

1. **v4'ü (kovaryans) gerçek-hasta benchmark'ında ölç** — v3'ü gerçekten geçiyor
   mu? (~15 dk) — *koşuyor*
2. **v4'ü 3 tohumda tekrarla** — kazanç tohum şansı mı? (~10 dk) — *yapılmadı*
3. ~~L2 ↔ varyans çelişkisi~~ — **tamamlandı, hipotez çürütüldü** (§5.5)
4. **PCA6 + kovaryans birleşimi** — iki iyileştirme birlikte (~10 dk) — *kuyrukta*
5. **Varyans hedefini gerçekçileştir** — hedef 1.0 hiç tutmuyor; 0.33'e çekmek
   ya da terimi kaldırmak denenmedi (§12.3)
6. **Cebirsel decoder'ı YENİ fizikle tekrar dene** — eski testte CO'nun gerçek
   varyansı sıfıra yakındı, artık 178 kat büyük; sonuç tersine dönebilir (§7.1)

### 16.2 Veri üretiminden önce kapatılması gereken

Kullanıcının açık talebi: "veri üretiminden önce tüm kusurları kapat."
Sebep sağlam — veri üretimi ~3 saat ve durum temsili değişirse veri de
değişir.

- Kusur #1 (girdi fazlalığı) → PCA deneyi
- Kusur #2 (L2 çelişkisi) → L2 deneyi
- Kusur #5 (v4 doğrulanmamış) → benchmark

### 16.3 Araştırılabilecek, henüz denenmemiş yönler

- **SIGReg / LeJEPA yaklaşımı:** EMA target encoder'a hiç gerek kalmadan,
  gizli uzayı izotropik Gauss'a zorlayan regularizasyon
- **Gürültü enjeksiyonu:** kardiyovasküler GNN vekil-modellerinde rollout
  hatalarını taklit etmek için eğitimde girdiye rastgele gürültü eklemek
  standart pratik — bizde hiç denenmedi
- **Scheduled sampling:** teacher-forcing oranını epoch'lar boyunca azaltmak
- **Cebirsel decoder'ın YENİ fizikle tekrar denenmesi** (§7.1 notu)
- **EMA momentum schedule**
- **Test kümesini büyütmek** (`SPLIT_BOUNDARY_PATIENT_INDEX` kaldırılarak)

---

## 16.4 Kusur denetiminin (25 Ağustos) tam sonucu

Veri üretiminden önce kusurları kapatma turunun dürüst bilançosu:

| # | Kusur / hipotez | Sonuç |
|---|---|---|
| 1 | VICReg kovaryans terimi eksik | **GERÇEK** — düzeltildi; ıraksamayı çözüyor, ama doğruluk kazancı 3 tohumda dağıldı |
| 2 | Eğitim ıraksaması | **ÇÖZÜLDÜ** (kovaryans terimiyle, 3/3 tohum) |
| 3 | L2 ↔ varyans çelişkisi | **KUSUR DEĞİL** — L2=1e-3 tüm alanlarda en iyi |
| 4 | Girdi fazlalığı (193/200 boyut) | **GERÇEK ama DÜZELTİLEMEDİ** — PCA anti-sinerjik |
| 5 | Exposure bias | **SORUN DEĞİL** — rollout kayması 1.00× |
| 6 | v4'ün üstünlüğü | **SAHTE** — tek tohum şansı (§10.6) |

**Net kazanç: bir adet — eğitim kararlılığı.** Doğruluk tarafında hiçbir
mimari değişiklik üç tohumda sağlam bir iyileşme üretmedi.

**Bunun anlamı (yorum, ölçüm değil):** mevcut mimari + mevcut veri
kombinasyonu, bu görevde ulaşabileceği tavana yakın görünüyor. Gerçek
kazanç **veride** — pilot bunu kanıtladı: yeni fizikle CO R² 0.12 → 0.987,
ve gerçek hastalarda beş kat az veriyle LVEDV 2.4 kat iyileşti. Bir sonraki
büyük adım mimari değil, **tam veri yeniden üretimi.**

---

## 17. Özet — bir cümlede durum

CircAdapt'in ürettiği veriyle eğitilen, 103 bin parametrelik goal-conditioned
bir JEPA, kalbin 40 dakikalık ilaç yanıtını otoregresif olarak tahmin ediyor;
uçtan uca eğitim (v3) naif taban çizgiyi tüm alanlarda 3/3 tohumda geçen ilk
yapılandırma oldu ve canlı varsayılan olarak kaldı, 25 Ağustos kusur denetimi
mimaride tek sağlam kazanç üretti (VICReg kovaryans terimi — eğitim
ıraksamasını 3/3 tohumda ortadan kaldırıyor ama doğruluğu artırmıyor) ve
denenen diğer altı fikir ölçümle çürütüldü; asıl kazanç veride: kardiyak
debinin öğrenilemez olmasının kök nedeni (CircAdapt'in basınç-akış
düzenleyicisi) bulunup düzeltildi ve pilotla kanıtlandı (CO R² 0.12 → 0.987,
gerçek hastalarda beş kat az veriyle LVEDV 2.4 kat iyi), dolayısıyla sıradaki
adım mimari değil **~3 saatlik tam veri yeniden üretimi.**

---

## 18. FAZ 4-5 — Hafızalı veri deneyi ve mimari ablasyonlar (29-30 Ağustos 2026)

Bu bölüm, "veriye gerçek hafıza koyarsak otoregresif dünya modeli haklı
çıkar mı" sorusunun uçtan uca ölçümünü kaydeder. Cevap: **hayır**, ve
nedeni ölçüldü.

### 18.1 Başlangıç teşhisi — veri yapısal olarak hafızasızdı

`transient_dataset_v2_newphys` üstünde bir hafıza testi kuruldu:
konsantrasyon eğrisinin **yükselen** kolundaki bir değer ile **düşen**
kolundaki aynı değerin CO'su karşılaştırıldı. Hafızasız bir sistemde bu
ikisi aynıdır.

| | Sonuç |
|---|---|
| Karşılaştırılan nokta | 3.120 |
| CO farkı, medyan | **0.000000 L/dk** |
| CO farkı, ortalama | 0.00071 L/dk (hareketin %1.7'si) |

İki sebep bulundu: (1) `compute_absolute_targets()` her kareyi baseline'dan
hesaplıyor; (2) kare aralığı 150 s, yani kare başına ~175 kalp atışı.

### 18.2 Çürütülen hipotez — ince örnekleme tek başına işe yaramıyor

İkinci sebebin ("175 atış geçiş dinamiğini siliyor") **yanlış** olduğu
ölçüldü. `scripts/faz3_hafiza_pilotu.py`, dt=1 saniyeye kadar indi — kare
başına **tek atış** — ve hafıza yine %0.4 çıktı. CircAdapt bu sürüş
rejiminde tek atış içinde dengeye oturuyor.

| Varyant | CO hareketi | Hafıza |
|---|---|---|
| Mevcut pipeline (dt=150 s) | 0.204 | %0.3 |
| Sadece ince örnekleme (dt=5 s) | 0.206 | **%0.0** |
| İnce + PFC açık | 0.017 | %3.8 (sinyalin %92'si yok oldu) |
| İnce + etki-bölmesi gecikmesi | 0.205 | **%19.7** |

Tek çalışan mekanizma **etki-bölmesi gecikmesi** (effect compartment,
Sheiner ve ark. 1979) oldu — ilacın kandaki yoğunluğu ile dokudaki etkisi
arasındaki birinci dereceden gecikme.

**tau ⚠️ TEMSİLİ.** Yayınlanmış bir esmolol `ke0` değeri bulunamadı
(StatPearls NBK518965 ve FDA etiketi/DailyMed tarandı; yalnızca nitel "etki
başlangıcı 60 saniye içinde" var). Üretimde 40 s kullanıldı, ortam
değişkeninden okunuyor, **varsayılan 0 = kapalı**.

### 18.3 Yeni veri: `transient_dataset_v3_lag`

Aynı 780 hasta, aynı dozlar, aynı ilaç; değişen yalnızca kare aralığı
(150 s → 10 s) ve etki gecikmesi (tau=40 s).

| | Değer |
|---|---|
| Trajectory / kare | 1560 / **375.960** (17 → 241 kare) |
| Üretim süresi | 317 dakika (eskisiyle ~aynı) |
| Kesilme | 0 |
| Hafıza (ortalama / medyan) | **%14.5 / %12.5** (eski: %1.7 / %0.0) |
| Otomatik doğrulama | 12/12 geçti |

**Maliyet sürprizi:** ince örnekleme neredeyse bedava — maliyet kare
sayısına değil toplam kalp atışına bağlı.

### 18.4 Sonuç: hafızalı veride de otoregresif JEPA kaybediyor

240 adımlık rollout, 3 tohum, kovaryans açık, α=0.221:

| Alan | Persistence | Doğrudan D2 | Otoregresif JEPA |
|---|---|---|---|
| EF | 0.1269 | 0.0253 (%20) | 0.2429 (**%191**) |
| CO | 0.0303 | 0.0047 (%16) | 0.0397 (**%131**) |
| Nabız | 0.5920 | 0.0224 (%4) | 0.5479 (%93) |
| EDV | 0.1343 | 0.0511 (%38) | ~%300 |
| ESV | 0.1408 | 0.0316 (%22) | ~%250 |

**Karar verici ölçüm — yükselen/düşen kol hata oranı:**

| | Yükselen | Düşen | Oran |
|---|---|---|---|
| Doğrudan D1 (CO) | 0.00947 | 0.00473 | **2.0×** |
| JEPA (CO) | 0.04434 | 0.04165 | **1.1×** |

Doğrudan model hafızayı hissediyor; JEPA hissetmiyor. JEPA'nın hatası
hafıza eksikliğinden değil **birikmeden** geliyor.

### 18.5 Elenen confound'lar

Mimariyi suçlamadan önce üçü de kapatıldı:

1. **α** — `tau = -dt/ln(1-α)`. Kare aralığı 150 s → 10 s olunca α=0.7'nin
   zaman sabiti 125 s → 8.3 s'ye düşüyor. Ölçüldü: α=0.7 ile val_loss
   3.3–5.9 **milyon** (eğitilemiyor), α=0.221 ile 0.0017–0.0022.
   **Kare aralığı değişirse α mutlaka yeniden hesaplanmalı.**
2. **Iraksama** — 6/6 tohum 2-3. epoch'ta patlıyordu. Kovaryans terimi
   23-28'e erteledi, düşük öğrenme oranı tamamen bitirdi.
3. **Öğrenme oranı** — 3e-4 → 1e-5 en iyi epoch'u 1'den 6'ya taşıdı,
   val_loss %35 düştü, **rollout sonucu değişmedi** (EF %209→%197).

### 18.6 Çürütülen kendi tahminim (metodolojik hata)

"Hafıza sinyalin %14.5'i, doğrudan modelin hatası %9'du, dolayısıyla D1
bozulmalı" dedim. **Bozulmadı** (CO 0.0056 → 0.0057). Hata: yalnızca
yükselen kolda hesaplanan bir istatistiği, tüm karelerdeki MAE ile
karşılaştırdım — iki farklı payda. Hafıza karelerin yalnızca **%13.8'inde**
iş yapıyor ve genel ortalamada seyreliyor.

Ölçümün kendisi bağımsız yoldan doğrulandı: D1'in yükselen koldaki CO
hatası 0.00947, ayrı yöntemle ölçülen mutlak hafıza 0.00954 — %1 içinde.

### 18.7 C0 (duruma bağımlı α) — REDDEDİLDİ, 3/3 tohum

`α_t = σ(alpha_net([emb_t, a_t]))`, 1.073 ek parametre, başlangıçta
sabit-α'yı birebir taklit ediyor.

| Alan | Sabit α | Duruma bağımlı α |
|---|---|---|
| EF | %191 | %203 |
| CO | %131 | **%230** |
| Nabız | %93 | **%167** |
| EDV | ~%300 | %339 |
| ESV | ~%250 | %300 |

**Teşhis — öğrenilen α çöktü:** 0.221 → 0.0145 / 0.0136 / 0.0737
(tau 685 s / 731 s / 131 s; doğru değer 40 s). Model "neredeyse hiç hareket
etme"yi öğrendi.

Sebep yapısal: dt=10 s'de ardışık kareler neredeyse aynı, dolayısıyla
**tek adımlık kayıp için α→0 optimaldir** (hiç hareket etmezsen hedefi
birebir tutturursun) ama 240 adım için felakettir.

**Bunun anlamı:** C0 yanlış fikir değil, **tek başına** anlamsız. Tek
adımlık hedefle eğitildiği sürece daha fazla serbestlik derecesi vermek
yalnızca dejenerasyona yer açıyor.

### 18.8 Ölçülen yapısal kısıt: hafızanın kapsamı

Hafıza gerçek ama trajectory'nin **%13.8'ine hapsolmuş**. Sebep: tek bolus
dozda konsantrasyon ilk 5 dakikada pik yapıyor, kalan 35 dakika tek yönlü
iniş — orada geçmiş bilgi taşımıyor.

Kaldıraç tau değil (tau'yu büyütmek esmolol için savunulamaz), **doz
rejimi**: çoklu doz her seferinde yeni bir yükselen kol açar.

### 18.9 İnce örneklemenin asimetrisi (yeni bulgu)

Aynı 40 dakikalık fiziksel ufuk, 16 adım yerine 240 adım:

* **Doğrudan model için:** bedava 15 kat veri → hata düştü
* **Otoregresif model için:** 15 kat daha fazla birikme adımı → hata arttı

Veriyi zenginleştirmek otoregresif mimariyi **daha da** kötüleştirdi.

### 18.10 Mimari ablasyonlar — dördü de eşiği geçemedi

Hepsi 3 tohum, 240 adım rollout, mutlak çözme, persistence'ın yüzdesi:

| Koşul | EF | CO | Nabız | EDV | ESV |
|---|---|---|---|---|---|
| α=0.7 (özgün) | %209 | %139 | %91 | %395 | %266 |
| α=0.221 | %191 | %131 | %93 | ~%300 | ~%250 |
| + duruma bağımlı α (C0) | %203 | %230 | %167 | %339 | %300 |
| + çok adımlı hedef K=8 (C) | %202 | %129 | %87 | %395 | %305 |
| + C0 ve C birlikte | %211 | %167 | %132 | %333 | %290 |
| + yinelemeli gizli durum (B') | %204 | %149 | %116 | %351 | %289 |

### 18.11 KÖK NEDEN — hata rollout'ta değil, okumada

**Öğretmen-zorlamalı çözme:** tahminci hiç kullanılmadan, her karede gerçek
durum kodlanıp çözülüyor. Bu, mimarinin erişebileceği en iyi sonuç.

| Alan | Öğretmen-zorlamalı | Tam 240 adım rollout |
|---|---|---|
| EF | %206 | %202 |
| CO | %114 | %129 |
| Nabız | %93 | %87 |
| EDV | %320 | %395 |
| ESV | %259 | %305 |

**Rollout hatanın neredeyse hiçbirini eklemiyor.** Tüm mimari çalışma
(C0, C, B') yanlış bileşene saldırıyordu.

**Temsil hareketi koruyor mu?** Baseline'a göre gerçek değişim ile çözülen
değişim:

| Alan | Korelasyon | Delta MAE | Mutlak MAE |
|---|---|---|---|
| EF | **0.954** | 0.0477 | 0.2617 |
| CO | **0.965** | 0.0132 | 0.0345 |
| Nabız | **0.978** | 0.1908 | 0.5491 |
| EDV | **0.910** | 0.0903 | 0.4299 |
| ESV | **0.948** | 0.0630 | 0.3645 |

Encoder+decoder dinamiği **neredeyse kusursuz** koruyor. Sorun hasta-başına
sabit bir kayma; mutlak çözmede o kayma sinyali boğuyor.

### 18.12 Çözüm — çıkarım zamanı, yeniden eğitim yok

```
tahmin = gerçek_baseline + (dec(emb_t) − dec(emb_0))
```

| Alan | Persistence | K=1 mutlak | **K=1 delta** | K=8 delta | Doğrudan D2 |
|---|---|---|---|---|---|
| EF | 0.1269 | %191 | **%41** | %35 | %20 |
| CO | 0.0303 | %131 | **%55** | %60 | %16 |
| Nabız | 0.5920 | %93 | **%24** | %27 | %4 |
| EDV | 0.1343 | ~%300 | %139 | %134 | %38 |
| ESV | 0.1408 | ~%250 | **%85** | %91 | %22 |

Otoregresif JEPA artık **5 alanın 4'ünde persistence'ı yeniyor** — EF'de
5.5 kat, nabızda 3.9 kat iyileşme, tek satırlık bir çıkarım değişikliğiyle.

C (K=8) delta çözmeyle EF ve EDV'de yardım ediyor, CO/nabız/ESV'de
kötüleştiriyor — benimseme eşiğini hâlâ geçmiyor. Doğrudan model hâlâ
2-3 kat önde.

**Kaçırdığım işaret:** FAZ 3'te delta decoder denenmiş ve %43-55 iyileşme
ölçülmüştü; persistence'ı geçemediği için reddedilmişti. O ölçüm eski veri
ve eski α ile yapılmıştı — işaret oradaydı, yeterince ağırlık verilmedi.

### 18.13 PFC (barorefleks) yolu — ölçümle kapandı

`PressureFlowControl`'ün sürekli parametreleri tarandı (30 dk, dt=10 s):

| Senaryo | CO hareketi | Sinyal | Hafıza |
|---|---|---|---|
| PFC kapalı (mevcut) | 0.2046 | %100 | %12.3 |
| PFC açık varsayılan | 0.0145 | %7 | %31.9 |
| alpha ×0.1 / ×0.3 | 0.019 / 0.014 | %9 / %7 | %30 |
| alpha ×3 / ×10 | — | — | CircAdapt çöktü |
| fac ×0.05 | 0.4798 | %234 | %1.0 |
| fac ×0.2 | 0.0967 | %47 | %4.8 |
| fac ×0.5 | 0.0279 | %14 | %16.6 |
| epsilon ×0.1 / ×5 / ×20 | 0.0145 | %7 | %31.9 |

`fac` boyunca monoton bir takas var: düşük fac → çok sinyal, az hafıza.
Sinyalin >%50'sini koruyup hafızayı %14.5'in üzerine çıkaran **hiçbir ayar
yok**. `epsilon`'un ölçülebilir hiçbir etkisi olmadı.

### 18.14 Doz rejimi — çürütülen ikinci tahminim

"Çoklu doz hafızanın kapsamını büyütür" dedim. Kapsam gerçekten %45'ten
%94'e çıkıyor **ama mutlak artık düşüyor**:

| Rejim | CO hareketi | Kapsam | Mutlak artık |
|---|---|---|---|
| tek bolus (referans) | 0.2046 | %45 | 0.00611 |
| 2 doz bölünmüş | 0.1419 | %81 | 0.00523 |
| 3 doz bölünmüş | 0.1261 | %94 | 0.00417 |
| infüzyon benzeri 12× | 0.1904 | %82 | 0.00368 |
| 2× TAM doz (0,15) | 0.2751 | %88 | 0.00859 |
| 3× TAM doz sık | 0.3809 | %91 | 0.00951 |
| **tek bolus 2× doz** | 0.3612 | %45 | **0.01064** |

Aynı toplam dozu yaymak pik konsantrasyonu küçültüyor. Belirleyici çoklu
pik değil **etki büyüklüğü**: en iyi sonucu çoklu doz değil, tek bolusun
iki katı doz veriyor.

### 18.15 Delta çözme benimseme eşiğini geçti — projede bunu başaran ilk değişiklik

Şimdiye kadar yalnızca ortalamalarla raporlanmıştı. Projenin kendi kuralıyla
sınandı: **p<0.05 VE |Cliff's δ|≥0.33 VE 3/3 tohumda aynı yön.**

`dynamics_jepa3_v2newphys`, 3 tohum, 30 adım, trajectory başına eşleştirilmiş:

| Alan | Mutlak | Delta | Persistence | p | Cliff's δ | Yön | Karar |
|---|---|---|---|---|---|---|---|
| EF | 0.2404 | 0.0507 | 0.1261 | 0.0001 | −0.719 | 3/3 | **BENİMSENİR** |
| CO | 0.0409 | 0.0137 | 0.0301 | 0.0001 | −0.587 | 3/3 | **BENİMSENİR** |
| Nabız | 0.5628 | 0.1530 | 0.5881 | 0.0001 | −0.598 | 3/3 | **BENİMSENİR** |
| EDV | 0.3809 | 0.1629 | 0.1332 | 0.0001 | −0.576 | 3/3 | **BENİMSENİR** |
| ESV | 0.3337 | 0.0962 | 0.1402 | 0.0001 | −0.654 | 3/3 | **BENİMSENİR** |

p değeri, tohumlar ve iki test (Wilcoxon + permütasyon) arasındaki **en kötü**
değer. Eşleştirme temiz: her trajectory için iki çözme de aynı model ve aynı
rollout ile hesaplanıyor; tek fark son adımdaki okuma.

**Canlıya alındı** — `streamlit_app.run_jepa3_rollout(delta_decode=True)`
varsayılan, arayüzde karşılaştırma anahtarı var.

### 18.16 Kalan darboğaz: temsil, tahminci değil

Öğretmen-zorlamalı delta çözme (tahminci **mükemmel** olsaydı ulaşılabilecek
sınır) ile gerçek rollout ve doğrudan model:

| Alan | Öğretmen-zorlamalı delta | Rollout delta | Doğrudan D2 |
|---|---|---|---|
| EF | %38 | %35 | %20 |
| CO | %44 | %60 | %16 |
| Nabız | %32 | %27 | %4 |
| EDV | %67 | %134 | %38 |
| ESV | %45 | %91 | %22 |

EF/CO/nabızda rollout neredeyse hiç hata eklemiyor — yani **tahminci artık
darboğaz değil**. Doğrudan model hâlâ 2–6 kat önde, ve bu fark
öğretmen-zorlamalı sınırda bile duruyor. Demek ki kalan fark **temsilden**
geliyor: doğrudan model 17 sayıyı (baseline skalerler + kovaryatlar +
konsantrasyon) doğrudan kullanıyor; JEPA 215 boyutlu durumu (çoğu P-V eğrisi)
64 boyuta sıkıştırıyor ve o sıkıştırma çözünürlük kaybettiriyor.

EDV/ESV'de ise rollout hâlâ hatayı ikiye katlıyor — hacim alanları
tahmincinin de zorlandığı tek yer.

### 18.17 Yükselen/düşen kol oranı hakkında bir düzeltme

Daha önce "bu oran hafızayı ölçer" demiştim (doğrudan model 2.0×, JEPA 1.1×).
Delta çözmeyle `v2_newphys` üzerinde — ki o veride hafıza **yok** (%1.7) —
oran 2.0× çıkıyor. Demek ki bu oran hafıza kadar "hızlı değişen bölge daha
zor" etkisini de ölçüyor. **Aynı veri üzerinde modeller arası karşılaştırma
hâlâ anlamlı, ama mutlak bir hafıza göstergesi değil.**

### 18.18 Doğrusal sonda tuzağı — neredeyse ters yönde bir sonuca varıyordum

Gömülü farktan (`emb_t − emb_0`) delta hedefe **tek bir matris** takıldığında,
eğitilmiş decoder MLP'sinden her alanda daha iyi çıkıyor:

| Alan | Doğrusal sonda | Eğitilmiş decoder (delta) | Doğrudan model |
|---|---|---|---|
| EF | %17 | %40 | %20 |
| CO | %27 | %45 | %16 |
| Nabız | %18 | %26 | %4 |
| EDV | %24 | %122 | %38 |
| ESV | %23 | %69 | %22 |

Buradan "decoder darboğaz, yerine doğrusal bir okuma koy" sonucuna
varılabilirdi. **Yanlış olurdu.** Aynı sondayı GERÇEK ROLLOUT gömülülerine
uyguladığımda çöküyor:

| Alan | Sonda (gerçek gömülü) | Sonda (rollout gömülü) |
|---|---|---|
| EF | %17 | **%95** |
| CO | %27 | **%93** |
| EDV | %24 | **%198** |

Yani decoder "yetersiz" değil, **sağlam**: rollout'un saptığı yönlere
duyarsız. Sonda ise o yönlere tam duyarlı.

### 18.19 Gömülü-uzayı SNR — tahminciyi decoder maskesi olmadan ölçen yeni ölçüt

Bu projede tahminci hep decoder üzerinden değerlendirildi ve decoder sapmayı
maskeliyordu. Doğrudan ölçüm:

```
sinyal  = |emb_gerçek_t − emb_gerçek_0|    (ilacın ürettiği hareket)
gürültü = |emb_tahmin_t − emb_gerçek_t|    (tahmincinin adım hatası)
SNR     = sinyal / gürültü
```

`transient_dataset_v3_lag`, 240 adım:

| Model | Hastalar arası | Sinyal | Gürültü | SNR |
|---|---|---|---|---|
| K=1 sabit α | 3.086 | 0.1950 | 0.1691 | 1.15 |
| K=8 (C) | 2.977 | 0.1812 | 0.1467 | **1.24** |
| K=8 + durum-α | 2.954 | 0.1494 | 0.1218 | 1.23 |
| B' yinelemeli | 3.056 | 0.1624 | 0.1486 | 1.09 |

**Dört yapılandırma da SNR ≈ 1.1–1.2.** Tahmincinin hatası, taşıması gereken
sinyalin neredeyse tamamı kadar. **Duvar burası.**

`v2_newphys`'te ayrıntılı: hastalar arası yayılım 9.748, trajectory içi
gerçek değişim 0.2379, rollout sapması 0.2192 → ilaca bağlı hareket
gömülünün dinamik aralığının yalnızca **%2.4'ü**. Ham veride ölçülen orana
uyuyor (CO 0.101, EF 0.033, EDV 0.015).

**Ölçüt işini yapıyor:** C'nin katkısını yakaladı (SNR 1.15 → 1.24) — skaler
MAE'nin çözemediği bir fark. C gerçekten tahminciyi iyileştiriyor, sadece
decoder maskesi altında görünmüyordu.

**Doğrudan modeli geçmek için hedef metrik budur: SNR ≫ 1.**

### 18.20 Canlı doğrulama

`streamlit_app.run_jepa3_rollout`, hasta_a + beta_bloker, gerçek CircAdapt,
31 kare:

| Alan | Mutlak | Delta | Kazanç |
|---|---|---|---|
| EF | 0.4063 | 0.0388 | **10.5×** |
| Nabız | 0.8547 | 0.2312 | **3.7×** |
| EDV | 0.6484 | 0.3791 | 1.7× |
| ESV | 0.0711 | 0.0670 | 1.1× |
| CO | 0.0035 | 0.0036 | değişim yok |

CO'nun değişmemesi beklenen: canlı model `transient_dataset_large` ile
eğitildi ve o veride CO neredeyse sabit (eski CO hatası). Delta çözme bir
**okuma** düzeltmesidir; veri/eğitim kaynaklı CO sorununu çözmez.

**Canlıda CO için gereken:** yeni-fizikli veriyle eğitilmiş modele geçmek
(`dynamics_jepa3_v2newphys_*`), ki orada delta çözme CO'yu %136 → %45
yapıyor. Ama bu, fizik bayraklarının da açılmasını gerektirir — aksi hâlde
model yeni fizikle, karşılaştırıldığı CircAdapt eğrisi eski fizikle üretilir
ve bu tutarsızlık daha önce ölçüm hatasına yol açtı.

### 18.21 D-JEPA (fark gömülüsü) — beş alanın beşinde de persistence'ı geçen ilk model

**Fikir doğrudan SNR ölçümünden çıktı.** İlaca bağlı hareket gömülünün
dinamik aralığının yalnızca %2.4'ü; daha da önemlisi VICReg varyans ve
kovaryans terimleri **mutlak** gömülüye uygulanıyordu — yani "her boyutun
std'si 1 olsun" derken öğrenmek istediğimiz hareketi değil **hasta
yayılımını** düzenliyorlardı.

D-JEPA çalışma temsilini fark yapar:

```
z_t = enc(s_t) − enc(s_0)          (z_0 = 0)
z_{t+1} = (1−α)·z_t + α·goal_net(a_t)
```

Hasta kimliği dinamikten çıkar, düzenleyiciler doğrudan hareketi düzenler.
Tahminci sınıfı değişmiyor — çapaya sıfır vermek yeterli. Her iki geçiş de
gradyan taşır (ikiz ağ); bu, sonradan-delta çözmenin neden çalıştığının
(iki ileri geçişin farkı hem hasta kaymasını hem korele hataları
sadeleştiriyor) örtük olmaktan çıkarılıp eğitilebilir hâle getirilmesidir.

3 tohum, 240 adım, persistence'ın yüzdesi:

| Alan | dd_k1 | Sonradan-delta K=1 | Sonradan-delta K=8 | **D-JEPA K=1** | D-JEPA K=8 |
|---|---|---|---|---|---|
| EF | %84 | %41 | %35 | **%36** | %40 |
| CO | %83 | %55 | %60 | **%47** | %47 |
| Nabız | %78 | %24 | %27 | **%10** | %13 |
| EDV | %128 | %139 | %134 | **%87** | %89 |
| ESV | %116 | %85 | %91 | **%83** | %85 |

**EDV ilk kez eşiğin altına indi** (%139 → %87). Nabızda 2.4 kat iyileşme.

**Mekanizma doğrulandı:** gömülü-uzayı sinyali 0.19 → 0.92 (5 kat) büyüdü —
encoder artık kapasitesini harekete ayırıyor. SNR ~1'de kaldı (gürültü de
ölçekle büyüdü) ama **çözülen doğruluk** çok iyileşti: hareket artık girdinin
dinamik aralığının küçük bir kesri olmadığı için decoder daha iyi
koşullanmış bir problemle karşılaşıyor.

**Benimseme eşiği henüz geçilmedi.** Kazanç ortalamada büyük ve
nabız/CO/EDV'de 3/3 tohumda aynı yönde, ama eşik **her tohumda ayrı ayrı**
|Cliff's δ|≥0.33 istiyor; en zayıf tohum nabızda 0.121'de kalıyor. Yani
etki büyük ama tohumlar arası tutarsız — ek tohumlarla sınanıyor.

| Alan | Sonradan-delta | D-JEPA | p | Ortalama δ | Yön | Eşiğin takıldığı yer |
|---|---|---|---|---|---|---|
| EF | 0.0519 | 0.0458 | 0.692 | −0.313 | 2/3 | yön tutarsız |
| CO | 0.0167 | 0.0143 | 0.021 | −0.298 | 3/3 | en küçük δ=0.261 |
| Nabız | 0.1407 | 0.0608 | 0.0001 | −0.576 | 3/3 | en küçük δ=0.121 |
| EDV | 0.1860 | 0.1161 | 0.0001 | −0.320 | 3/3 | en küçük δ=0.254 |
| ESV | 0.1195 | 0.1165 | 0.9995 | −0.161 | 1/3 | yön tutarsız |

### 18.22 Kalan fark bilgiden değil mimariden — ve P-V eğrileri yalnızca hacim alanları için gerekli

**Soru:** D-JEPA beş alanın beşinde persistence'ı geçiyor ama doğrudan model
hâlâ 2–4 kat önde. Bu fark JEPA'nın 215 boyutu 64'e sıkıştırmasından mı
(bilgi) yoksa otoregresif yuvarlamadan mı (mimari) geliyor?

**Test:** doğrudan modele JEPA'nın gördüğü bilginin tamamını ver.

| Alan | Persistence | E1 (17 sayı) | E2 (+taban P-V) | E3 (üst sınır) | D-JEPA |
|---|---|---|---|---|---|
| EF | 0.1269 | %23 | %20 | %8 | %36 |
| CO | 0.0303 | %19 | %17 | %10 | %47 |
| Nabız | 0.5920 | %11 | %10 | %6 | **%10** |
| EDV | 0.1343 | %41 | %30 | %16 | %87 |
| ESV | 0.1408 | %28 | %21 | %11 | %83 |

*(E3 o anki karenin P-V eğrisini de içeriyor — EDV/ESV zaten oradan okunduğu
için tahmin edilecek şeyin kendisini taşıyor. Pratikte kullanılamaz,
yalnızca üst sınır.)*

**Cevap 1 — fark mimariden.** Doğrudan model yalnızca **17 sayıyla**, yani
JEPA'nın gördüğünün çok altında bilgiyle, EF/CO/EDV/ESV'de D-JEPA'yı
yeniyor. Bilgi eksikliği açıklama değil. Nabızda ikisi eşit (%10 vs %11) —
D-JEPA'nın başa baş olduğu tek alan.

**Cevap 2 — P-V eğrileri yalnızca hacim alanları için gerekli.** E1→E2
kazancı, sinyalin yüzdesi olarak:

| Alan | Kazanç | Yorum |
|---|---|---|
| EF | %3.3 | ihmal edilebilir |
| CO | %1.6 | ihmal edilebilir |
| Nabız | %1.4 | ihmal edilebilir |
| **EDV** | **%11.0** | anlamlı |
| **ESV** | **%7.2** | anlamlı |

Fizyolojik olarak beklenen — EDV ve ESV zaten hacim eğrisinden *okunan*
değerler.

**Gerçek hastane verisi için önemi:** encoder'ın 215 boyutunun ~200'ü P-V
eğrisi ve bu eğriler klinikte **yok** — projenin bilinen en büyük dağıtım
riskiydi (bkz. §12). Şimdi ölçüldü ki bu eksiklik **EF, CO ve nabız için
neredeyse önemsiz**; yalnızca EDV/ESV'yi etkiliyor. Risk üç alan için
ölçümle küçültüldü.

### 18.23 Eğitim varyansı — eşiğin asıl takıldığı yer

D-JEPA'nın altı tohumunda da en iyi epoch **1** (30 epoch'tan) ve val_loss
0.0018–0.0030 arasında saçılıyor. Benimseme eşiği her tohumda ayrı ayrı
|Cliff's δ|≥0.33 istediği için, takılma noktası hep "en zayıf tohum"
oluyordu.

Öğrenme oranı taraması (tek tohum, 15 epoch):

| lr | En iyi val_loss | En iyi epoch |
|---|---|---|
| 1e-5 (kullanılan) | 0.0028 | 1 |
| 3e-6 | **0.0005** | 1 |
| 1e-6 | **0.0005** | 3 |

**5.6 kat daha düşük val_loss.** Öğrenme oranı hâlâ fazla yüksekmiş.
Modeller bir epoch'ta en iyisine ulaşıp sonra sadece bozuluyordu.
