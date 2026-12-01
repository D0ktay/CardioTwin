# Doğrulama Günlüğü

> Bu dosya, FAZ 0-3 uygulama planındaki her maddenin **ölçülmüş** sonucunu
> kaydeder. Format, projenin mevcut "çürütülen fikirler" geleneğini izler:
> madde numarası, ne yapıldı, ölçüm, karar.
>
> **Altın kural:** Hiçbir mimari/hiperparametre değişikliği 3-tohum
> doğrulaması olmadan "kazandı" sayılmaz. Bu proje daha önce tam bu hatayı
> yaptı (v4/kovaryans, tek tohumda yanıltıcı kazanç) ve geri almak zorunda
> kaldı — bkz. `JEPA_SYSTEM_REPORT.md` §10.6.

---

## FAZ 0 — Veri geçerliliği altyapısı

### 0.1 İç-tutarlılık testi

**Ne yapıldı:** `src/worldmodel/data_validation.py::check_internal_consistency`
ve bunu kullanan `scripts/validate_circadapt_consistency.py`.

EF ve CO, EDV/ESV/HR'nin deterministik fonksiyonudur:
```
EF = (EDV - ESV) / EDV * 100
CO = (EDV - ESV) * HR / 1000
```
Kontrol, veri setinde kayıtlı EF/CO'yu aynı satırın EDV/ESV/HR'sinden
hesaplananla karşılaştırır (%1 relatif tolerans).

**Ölçüm:**

| Veri kümesi | Satır | EF ihlali | CO ihlali | En kötü relatif fark |
|---|---|---|---|---|
| `transient_dataset_large` | 26 520 | **0** | **0** | %0.0000 |
| `transient_dataset_pilot_newphys` | 5 100 | **0** | **0** | %0.0000 |

**Karar:** Veri üretim hattında EF/CO tutarsızlığı **YOK**. Bu, daha önce
şüphelenilmemiş ama doğrulanmamış bir varsayımdı; artık ölçülmüş durumda.

---

### 0.2 Varyans / dağılım alarmı

**Ne yapıldı:** `check_variance` — her hedef alanın varyasyon katsayısını
(std / |ortalama|) hesaplar, %1'in altındaysa kırmızı uyarı basar.
`generate_transient_dataset.py`'nin **sonuna otomatik çağrı** olarak
bağlandı (`--skip-validation` ile kapatılabilir); artık manuel çalıştırmayı
unutmak mümkün değil.

**Ölçüm:**

| Alan | Eski veri (1560 traj) | Yeni fizik pilotu (300 traj) |
|---|---|---|
| EF | %15.84 | %16.41 |
| **CO** | **%0.079 — UYARI** | **%13.24 — geçti** |
| EDV | %16.49 | %16.82 |
| ESV | %28.19 | %29.25 |
| HR | %20.76 | %21.68 |

**Karar:** Alarm **tam da tasarlandığı gibi çalıştı** — eski verideki CO
hatasını (aylarca "model öğrenemiyor" sanılan sorun) yakaladı, yeni fizik
pilotunda ise doğru şekilde sessiz kaldı. Normal fizyolojik değişkenliği
yanlışlıkla işaretlemiyor.

Regresyon testi olarak sabitlendi:
`tests/test_data_validation.py::test_varyans_alarmi_gercek_co_hatasini_yakalar`.

---

### 0.3 Fizyolojik aralık kontrolleri

**Ne yapıldı:** `PHYSIOLOGICAL_RANGES` sabiti + `check_physiological_range`.
Aralık dışı kareler **silinmez**, `logs/out_of_range_<veri>.csv`'ye yazılır.

| Alan | Aralık | Kaynak |
|---|---|---|
| SBP | 92–203 mmHg | Windkessel-PINN kardiyovasküler dijital ikiz çalışması (PMC13254049) |
| DBP | 57–134 mmHg | aynı kaynak |
| EF | 15–80 % | klinik literatür (aşağıdaki nota bakın) |
| HR | 40–180 bpm | klinik literatür |
| EDV | 60–250 mL | klinik literatür |
| ESV | 20–180 mL | klinik literatür |
| CO | 1.5–12 L/dk | klinik literatür |

**Ölçüm:**

| Veri kümesi | Aralık dışı kare | Etkilenen trajectory |
|---|---|---|
| `transient_dataset_large` | 0 | 0 / 1560 |
| `transient_dataset_pilot_newphys` | 12 (EF 75.03–75.99) | 2 / 300 (%0.7) |

**EF üst sınırı düzeltmesi:** İlk eşik 75.0 idi ve pilot veride 12 kareyi
işaretledi. Bu değerler fizyolojik olarak **geçerli** — hiperdinamik
dolaşımda (genç hasta + kalp kasılmasını artıran ilaç) EF %75-80'e
çıkabilir. Eşik, uyarıyı susturmak için değil **gerçekten yanlış olduğu
için** 80'e genişletildi; %80 üstü nadirdir ve simülatör hatasından
şüphelenmeyi hak eder. Karar `test_ef_ust_siniri_hiperdinamik_kalbi_kabul_eder`
ile sabitlendi.

**Karar:** Yeni eşiklerle her iki veri kümesi de temiz. Aralık dışı raporlama
altyapısı hazır ve tam regenerasyonda otomatik çalışacak.

---

### Test durumu

`tests/test_data_validation.py` — **15 yeni test**, hepsi geçiyor.
Toplam süit: **218 → 233 test, 233/233 geçiyor** (regresyon yok).

---

### 0.4 Fizik-değişikliği regresyon testi

**Ne yapıldı:** `scripts/physics_regression_test.py` — sabit seed'li küçük
bir hasta alt kümesini **dört fizik yapılandırmasında** koşturup sonuçları
yan yana koyar. Dört varyant birbirinden bağımsız olduğu için **paralel**
çalıştırılıyor (~4× hızlanma). Bayraklar alt process'lere **ortam
değişkeniyle** geçiriliyor — Python tarafı atama worker'lara ulaşmaz.

**Ölçüm** (4 hasta, seed 20260825, 40 dk pencere):

| Varyant | Ort. CO zaman-içi değişimi | Maks | Hastalar arası CO std |
|---|---|---|---|
| ESKİ (ikisi kapalı) | %0.21 | %0.31 | 0.0025 |
| **Yalnız BSA/q0** | %0.21 | %0.31 | **0.4087** |
| **Yalnız PFC kapalı** | **%4.06** | %6.02 | 0.0025 |
| YENİ (ikisi birlikte) | %4.30 | %6.41 | 0.4087 |

**Karar — iki mekanizma gerçekten ORTOGONAL:**

- `APPLY_BSA_Q0_FIX` yalnızca **hastalar arası** değişkenliği açıyor
  (std 0.0025 → 0.4087, **163×**), zaman-içi seyri hiç değiştirmiyor.
- `DISABLE_PFC_DURING_DRUG` yalnızca **zaman-içi** değişkenliği açıyor
  (%0.21 → %4.06, **19×**), hastalar arası std'ye dokunmuyor.
- İkisi birlikte her iki etkiyi de veriyor.

Bu, daha önce ayrı ayrı yapılan ölçümlerin **tek kontrollü deneyde**
(aynı hastalar, aynı seed) doğrulanmasıdır.

**Yan doğrulama:** Nabız dört varyantta da **birebir aynı** (fark +0.0000).
Bayraklar iddia ettikleri şeyi yapıyor, fazlasını değil — nabız PK/PD
tarafından `t_cycle` üzerinden belirlendiği için fizik bayraklarından
etkilenmemeli, etkilenmiyor.

**Fizyolojik yön kontrolü:** BSA düzeltmesiyle büyük hastanın (93.9 kg,
BSA 2.12) kalbi büyüyor (EDV +14.3 mL) ve debisi artıyor (CO 5.098 → 6.250);
küçük hastada (68.7 kg, BSA 1.75) etki küçük (+0.4 mL, +0.054 L/dk).
Referans BSA 1.73 olduğu için bu **beklenen ve doğru** yön.

---

### 0.5 Digoksin / dağılım-dışı kapsam genişletmesi

**Ne yapıldı:** Doz örnekleme aralığı `(0.1, 1.0)` → `(0.003, 1.0)` mg/kg,
örnekleme **logaritmik** ve artık **hasta başına rastgele**. Üç ayrı çağrı
yeri tek bir `sample_dose_grid()` fonksiyonuna bağlandı.

**Ölçüm — kabul kriteri (|z| < 2):**

| İlaç | Pik konsantrasyon | Eski durum | Yeni z-skoru |
|---|---|---|---|
| beta_bloker (esmolol) | 0.16256 | dağılım içi | −0.00 |
| dobutamine | 0.09975 | dağılım içi | −0.39 |
| **digoxin** | **0.00099** | **alt sınırın 33 katı altında** | **−1.00, aralık içi** |

Kabul kriteri **sağlandı**.

**BONUS — bu sırada bulunan daha büyük kusur:** Eski kod her hastaya **aynı**
sabit doz ızgarasını veriyordu. Ölçüldü: 1560 trajectory'lik eğitim
verisinin tamamında yalnızca **2 farklı doz** (0.1 ve 1.0 mg/kg) ve **2
farklı pik konsantrasyon** (0.0325 ve 0.3251 mg/L) var. Model aradaki
hiçbir konsantrasyonu **hiç görmedi** — doz-yanıt eğrisinin şekli hakkında
eğitim sinyali yok, sadece iki uç nokta arasında interpolasyon yapıyor.

*Düzeltme:* dozlar hasta başına log-uniform rastgele çekiliyor (ayrı bir
RNG ile — ana RNG'den çekmek hasta dizisini kaydırıp aynı seed'in aynı
hastaları üretme garantisini bozardı). Doğrulandı: 12 trajectory artık
**12 farklı doz** üretiyor, konsantrasyon 0.00132–0.31152 mg/L arasında
sürekli.

**AÇIK UYARI — kabul kriteri tek başına YETERLİ DEĞİL:**

Aksiyon vektörü yalnızca `[konsantrasyon]` taşıyor, **ilaç kimliği yok**.
Aynı konsantrasyonda (0.001 mg/L) iki ilacın etkisi ölçüldü:

| İlaç | EC50 | Etki fraksiyonu | Nabız etkisi (78 bpm'den) |
|---|---|---|---|
| esmolol | 0.737 | 0.0014 | → 77.97 (yok denecek kadar) |
| **digoksin** | **0.0008** | **0.5556** | **→ 69.67 (8 bpm düşüş)** |

Digoksinin EC50'si esmololünkinin ~900 katı küçük. Eğitim verisi esmololün
farmakodinamiğiyle üretildiği için, model "0.001 mg/L → neredeyse etki yok"
öğrenir; digoksinde ise aynı konsantrasyon büyük etki yapar.

**Sonuç:** doz aralığını genişletmek konsantrasyon kapsamını düzeltir ama
digoksin tahminini düzeltmez — model artık bariz-dağılım-dışı olmak yerine
**kendinden emin şekilde yanlış** olabilir, ki bu daha tehlikelidir.

*Gerçek çözüm (uygulanmadı, öneri):* aksiyon vektörüne ilacın farmakodinamik
parametrelerini eklemek — `[konsantrasyon, ec50, emax_hr, emax_sbp]`.
Böylece model konsantrasyon→etki eşlemesini ilacın farmakolojisine
**koşullu** öğrenir. Bu `ACTION_DIM`'i 1→4 yapar ve tüm checkpoint'leri
geçersiz kılar; regenerasyonla birlikte yapılması mantıklı ama ayrı bir
karar. Streamlit'teki kırmızı ekstrapolasyon uyarısı, bu yapılana kadar
korunmalı.

**Test durumu:** 4 yeni test. Toplam **233 → 237, 237/237 geçiyor**.

---

## FAZ 1 — İstatistiksel değerlendirme altyapısı

### 1.1 Eşleştirilmiş istatistiksel karşılaştırma modülü

**Ne yapıldı:** `src/worldmodel/evaluation/paired_stats.py` — dört
tamamlayıcı ölçüm:

1. **Wilcoxon işaretli-sıra testi** (scipy)
2. **Eşleştirilmiş permütasyon testi** (10 000 permütasyon; işaret çevirme
   ile boş dağılım, sonlu-permütasyon için +1 düzeltmesi — p asla tam 0
   çıkmaz)
3. **Cliff's delta** (scipy'de yok, burada uygulandı) + sözel büyüklük
4. **BCa bootstrap %95 CI** + yüzdelik CI (ikisi ayrı raporlanıyor)

`scripts/real_patient_benchmark.py` bu modülü kullanacak şekilde
güncellendi; her model-çifti karşılaştırmasında dört metrik otomatik
raporlanıyor.

**Benimseme eşiği koda SABİT yazıldı** (`meets_adoption_threshold`):
```
p < 0.05  VE  |Cliff's delta| >= 0.33  VE  3/3 tohumda aynı yönde
```

**İLK KULLANIMDA BULUNAN:** Daha önce "v4 EF'de %32, ESV'de %34 iyileştirdi"
diye raporlanan karşılaştırmanın gerçek istatistiği (dağılım içi 12
kombinasyon, v4'ün EN İYİ tohumu):

| Alan | v3 | v4 | Fark | p_wilcoxon | p_perm | Cliff_d | BCa %95 | Etki |
|---|---|---|---|---|---|---|---|---|
| EF | 0.8191 | 0.5605 | −0.2586 | **0.0522** | 0.0297 | −0.264 | [−0.446, −0.071] | küçük |
| CO | 0.0031 | 0.0031 | −0.0000 | 0.4238 | 0.3666 | −0.028 | [−0.0001, +0.0000] | ihmal edilebilir |
| HR | 2.0073 | 2.0284 | +0.0211 | 0.6221 | 0.8567 | +0.042 | [−0.221, +0.196] | ihmal edilebilir |
| EDV | 1.7898 | 1.6412 | −0.1486 | 0.2036 | 0.1252 | −0.097 | [−0.325, **+0.005**] | ihmal edilebilir |
| ESV | 0.5700 | 0.3752 | −0.1947 | 0.2661 | 0.1397 | −0.347 | [−0.435, **+0.019**] | orta |

**Karar:** v4'ün kazancı **en iyi tohumunda bile** istatistiksel olarak
sağlam değilmiş:
- EF'nin "%32 iyileşmesi" Wilcoxon'da **p = 0.052 ile anlamlılık eşiğini
  geçemiyor**, etki büyüklüğü "küçük" (|δ| = 0.264 < 0.33 eşiği).
- ESV'nin "%34 iyileşmesi" p = 0.27/0.14 ile **hiç anlamlı değil**; güven
  aralığı sıfırı kesiyor.
- EDV ve HR'de etki **ihmal edilebilir**, CI sıfırı kesiyor.

Bu, 3-tohum testinin bulduğu sonucu bağımsız olarak doğruluyor ve v3'ü
canlıda bırakma kararını geriye dönük olarak haklı çıkarıyor. **Modül,
var olma amacını ilk kullanımda yerine getirdi.**

**Yan düzeltme:** Konsol çıktısındaki Yunan δ karakteri Windows cp1254'te
çöküyordu (projede daha önce yaşanmış bir sorun); tablo ASCII'ye çevrildi
ve script'e `sys.stdout.reconfigure(encoding="utf-8")` koruması eklendi.

**Test durumu:** 22 yeni test (`tests/test_paired_stats.py`), Cliff's delta
elle hesaplanabilir örneklerle doğrulandı. En kritik test
`test_benimseme_esigi_v4_hatasini_engellerdi` — projenin gerçek hatasını
eşiğin yakaladığını kanıtlıyor. Toplam **237 → 259, 259/259 geçiyor**.

---

### 1.2 Test setini büyütme

**Ne yapıldı:** `SPLIT_BOUNDARY_PATIENT_INDEX` sabiti `130` → `None`
(sınır kapalı). Hasta-düzeyi modulo-10 kuralı **korundu**; artık tüm
hastalara uygulanıyor. Eski davranış silinmedi —
`determine_split(i, boundary=LEGACY_SPLIT_BOUNDARY)` ile birebir yeniden
üretilebiliyor.

**Neden gerekti:** Eski kural yüzünden veri ne kadar büyürse büyüsün val ve
test kümeleri **13'er hastada (26'şar trajectory) sabit** kalıyordu. FAZ
1.1'in eşleştirilmiş testlerinde bunun bedeli somut olarak görüldü: etki
büyüklüğü "orta" çıkan farklar bile anlamlılık eşiğini geçemiyordu
(ör. ESV: Cliff_d = −0.347 ama p = 0.27, güven aralığı sıfırı kesiyor).

**Ölçüm** (780 hastalık üretim, hasta başına 2 trajectory):

| Split | ESKİ (sınır = 130) | YENİ (sınır kapalı) |
|---|---|---|
| train | 754 hasta / 1508 traj | 624 hasta / 1248 traj |
| val | 13 hasta / 26 traj | **78 hasta / 156 traj** |
| test | 13 hasta / 26 traj | **78 hasta / 156 traj** |

Test ve val kümeleri **6 kat** büyüyor.

**Mevcut test hastaları korunuyor:** eski 13 test hastasının **13/13'ü**
yeni kuralda da test'te. Yani yeni kural eski değerlendirme kümesini
dışarıda bırakmıyor, üzerine 65 hasta daha ekliyor — eski/yeni
karşılaştırma tamamen kopmuyor.

**KRİTİK UYARI — normalizasyon istatistikleri değişecek:**
Train kümesinden **130 hasta çıkıyor** (138, 139, 148, 149, … gibi
`i >= 130` ve `i % 10 >= 8` olanlar). `NormStats` yalnızca train
split'inden hesaplandığı için **`norm_stats.json` değişecek**.

Sonuçları:
- Mevcut checkpoint'ler **bozulmuyor** — her checkpoint kendi
  `norm_stats.json`'ını kendi dizininde saklıyor (bu koruma daha önce, veri
  dizini değiştirilip eski istatistiklerin kaybolduğu bir olaydan sonra
  eklenmişti) ve yükleme sırasında önce model dizinine bakılıyor.
- Ancak yeni veriyle eğitilen modeller **farklı bir normalizasyona** sahip
  olacak; eski ve yeni modeller aynı test kümesinde karşılaştırılırken bu
  akılda tutulmalı.
- Train kümesi 1508 → 1248 trajectory'ye **düşüyor** (%17 azalma). Veri
  ölçeğinin etkisi daha önce ölçülmüştü (260 → 1560 arasında dramatik);
  1508 → 1248 çok daha küçük bir değişim ama **ölçülmedi**, tam
  regenerasyonda izlenmeli.

**Test durumu:** `tests/test_generate_transient_dataset.py` yeniden yazıldı
— eski davranış "legacy yeniden üretilebilirlik" testleri olarak korundu,
yeni varsayılan için testler eklendi (6 kat büyüme ölçülebilir kabul
kriteri olarak sabitlendi). Toplam **259 → 265, 265/265 geçiyor**.

---

### 1.3–1.5 protokol düzeltmesi: erken durdurma

**Bulunan sorun (deney sırasında):** Kovaryans terimi (FAZ 0) ıraksamayı
çözdüğü için eğitimler artık **tam 200 epoch** koşuyor — eskiden epoch
9-12'de ıraksayıp duruyorlardı. Ölçüldü: koşum başına **14 dakika**, yani
FAZ 1.3 + 1.4 toplam 18 koşum ≈ **4+ saat**.

Oysa daha önce belgelenmişti ki model **~8 epoch'ta yakınsıyor** ve
`best_val` checkpoint'i çok erken kaydediliyor; kalan ~190 epoch boşa
gidiyor.

**Düzeltme:** `patience = 30` epoch erken durdurma eklendi
(`train_jepa3_goal_joint.DEFAULT_PATIENCE` ve FAZ 1.3 deney script'i).
Tüm varyantlara **aynı** uygulandığı için karşılaştırma adil kalıyor;
kaydedilen checkpoint zaten en iyi val olanı, dolayısıyla sonuç
değişmiyor — yalnızca boşa geçen epoch'lar kesiliyor.

**İlk koşumdan gelen ve araştırılması gereken gözlem:** erken durdurma
öncesi tamamlanan tek koşumda (gamma=1.0, tohum 0) eğitim sonundaki
`embedding_std = 63.9` ölçüldü. Bu, `jepa_architecture_audit.py`'nin
KAYDEDİLMİŞ checkpoint'te ölçtüğü değerden (boyut başına ortalama 0.43)
iki kat büyüklük daha yüksek.

Açıklaması muhtemelen şu: audit **en iyi val** checkpoint'ini (erken bir
epoch) inceliyor, buradaki sayı ise **son epoch**'a ait. Yani embedding
eğitim boyunca büyümeye devam ediyor ama kullandığımız checkpoint küçük
embedding'li erken durumdan geliyor. **Bu bir varsayım, ölçülmedi** —
erken durdurma bu farkı doğal olarak küçültecek, ama embedding büyümesinin
kendisi ayrı bir inceleme konusu olarak açık kalıyor.

---

### 1.3 Varyans hedefi (gamma) deneyi — SONUÇ

**Ne yapıldı:** Üç varyant × 3 tohum, kovaryans terimi sabit (0.04):
A) gamma=1.0 (mevcut), B) gamma=0.33 (ölçülen std'ye yakın), C) terim kapalı.

**Ortalama MAE (3 tohum) — karar bu tabloya göre VERİLMEDİ:**

| Alan | gamma=1.0 | gamma=0.33 | kapalı |
|---|---|---|---|
| EF | 0.4508 | **0.3382** | 0.4161 |
| CO | 0.0031 | 0.0031 | 0.0031 |
| HR | 0.8006 | **0.7453** | 0.8486 |
| EDV | 1.3069 | **1.0204** | 1.4338 |
| ESV | 0.7686 | **0.5956** | 0.6303 |
| embedding_std | 0.563 | 0.413 | **14.081** |

**İSTATİSTİKSEL KARAR: hiçbiri BENİMSENMEDİ.**

| Aday | Reddedilme gerekçesi |
|---|---|
| gamma=0.33 | EF p=0.237, HR p=0.624, ESV p=0.380 (eşik 0.05); CO ve EDV'de yön 3 tohumun yalnızca 2'sinde tutarlı |
| kapalı | 5 alanın 5'inde de yön tutarsız (2/3 tohum) |

**Karar:** `gamma = 1.0` (mevcut varsayılan) değişmiyor.

---

#### Bu deneyin ürettiği İKİ ÖNEMLİ YAN BULGU

**A) Val kaybı, model seçimi için YANILTICI bir sinyal.**

| Varyant | En iyi val | En iyi epoch | Rollout MAE (HR / EDV) |
|---|---|---|---|
| gamma=1.0 | 0.230 | **1–5** | 0.801 / 1.307 |
| gamma=0.33 | 0.230 | 3–6 | 0.745 / 1.020 |
| kapalı | **0.168–0.189** | 32–44 | 0.849 / 1.434 |

"Kapalı" varyantın val kaybı **%21 daha iyi** ama rollout MAE'si HR ve
EDV'de **daha kötü**. Val kaybına bakarak karar verilseydi yanlış varyant
seçilirdi. Sebep muhtemelen şu: varyans kısıtı kalkınca decoder terimi
serbestçe küçülüyor (val'i düşürüyor) ama embedding 25 kat büyüyor
(0.56 → 14.08) ve otoregresif rollout'ta bu büyüme birikiyor.
**Model seçimi rollout metriğine bakmalı, val kaybına değil.**

**B) Model epoch 1-5'te yakınsıyor, sonrası kötüleşiyor.**

Varyans terimi açıkken en iyi val **epoch 1, 2, 3, 5, 6**'da geliyor —
yani 375 gradyan adımından sonra. Bu, öğrenme oranının (3e-4) bu problem
için yüksek olabileceğine işaret ediyor: model anında bir çözüme oturup
sonra bozuluyor. **Ölçülmedi, ayrı bir deney konusu.**

---

#### DÜRÜST SINIR: bu deney kendi kararını verecek güce sahip değildi

gamma=0.33 EF'de **%25**, EDV'de **%22**, ESV'de **%23** daha iyi ortalama
üretiyor ama hiçbiri p<0.05 eşiğini geçemiyor. Sebep büyük olasılıkla
**test kümesinin küçüklüğü**: yalnızca 26 trajectory.

FAZ 1.2 bu sorunu çözdü (test kümesi 26 → 156, 6 kat) ama o değişiklik
**ancak veri yeniden üretildikten sonra** yürürlüğe giriyor. Yani FAZ 1.3,
kendi kararını verebilmek için gereken istatistiksel gücün henüz olmadığı
bir noktada yapıldı.

**Sonuç:** gamma=0.33 "reddedildi" değil, **"karar verilemedi"**.
Regenerasyondan sonra 156 trajectory ile tekrarlanmalı — eşiği o zaman
geçmesi makul.

---

### 1.4 Alpha (karışım oranı) taraması — SONUÇ

**Ne yapıldı:** α = 0.3 / 0.5 / 0.7, 3 tohum. Erken (ilk 4 kare), geç
(son 4 kare) ve havuzlanmış pencereler **ayrı** raporlandı.

**ERKEN PENCERE (ilk 4 kare) — ilaç etkisinin en hızlı değiştiği an:**

| Alan | α=0.3 | α=0.5 | **α=0.7 (mevcut)** |
|---|---|---|---|
| EF | 0.6122 | 0.5393 | **0.5043** |
| HR | 1.4827 | 1.1797 | **1.0452** |
| EDV | 2.9447 | 2.1951 | **1.8099** |
| ESV | 0.9476 | **0.8527** | 0.8583 |

Erken pencerede **α arttıkça hata monoton azalıyor.**

**GEÇ PENCERE (son 4 kare) — etkinin söndüğü, uzun-ufuk:**

| Alan | α=0.3 | α=0.5 | α=0.7 |
|---|---|---|---|
| EF | **0.2886** | 0.2968 | 0.3251 |
| HR | 0.6682 | **0.5590** | 0.7855 |
| EDV | 0.8757 | **0.6072** | 0.6354 |
| ESV | 0.5724 | 0.4365 | **0.4095** |

Geç pencerede **yön karışıyor** — EF'de α=0.3, HR/EDV'de α=0.5,
ESV'de α=0.7 önde.

**HAVUZLANMIŞ (16 kare):** α=0.5 ve α=0.7 pratik olarak eşit, α=0.3 en kötü.

**İSTATİSTİKSEL KARAR: hiçbiri BENİMSENMEDİ** — tüm alanlarda ve tüm
pencerelerde yön 3 tohumda tutarsız (ya da p eşiği geçemiyor).
`α = 0.7` (mevcut varsayılan) **değişmiyor**.

**Pencere ayrımı işe yaradı:** havuzlanmış tabloya bakılsaydı α=0.5 ile
α=0.7 "eşit" görünüp gerçek yapı kaçırılacaktı. Ayrıştırınca **gerçek bir
ödünleşim** ortaya çıktı: yüksek α erken pencerede net üstün, geç pencerede
ise düşük/orta α bazı alanlarda önde. Bu, ileride pencereye göre değişen
bir α (ya da öğrenilen ama sınırlandırılmış bir α) denemek için somut bir
gerekçe.

---

#### BU DENEYİN ORTAYA ÇIKARDIĞI DÜZELTME

`JEPA_SYSTEM_REPORT.md` §11'deki **4 numaralı "çürütülmüş fikir"**
hatalıydı. Orada şöyle yazıyordu:

> "α'nın gecikme yarattığı teorisi → Tam TERSİ: α düşürülünce erken
> pencere İYİLEŞTİ (α=0.3'te EF R² 0.984-0.991, α=0.7'de 0.956-0.981)"

FAZ 1.4'ün kontrollü ölçümü bunun **tersini** gösteriyor: erken pencerede
α=0.7 en iyi (EF MAE 0.504 vs α=0.3'ün 0.612'si).

**Eski ölçüm neden yanlıştı:**
1. **Tek tohumdu.**
2. Farklı eğitim koşumlarından gelen checkpoint'leri karşılaştırıyordu
   (kovaryans terimi ve erken durdurma yoktu — yani sadece α değil, eğitim
   tarifi de farklıydı).
3. MAE yerine **R²** kullanıyordu; R², gerçek varyansın küçük olduğu
   yerlerde yanıltıcı olabiliyor (CO'da bunun bedeli aylarca ödendi).

**Ders:** "çürütülmüş" olarak kaydedilmiş bir bulgu da yanlış olabilir.
`JEPA_SYSTEM_REPORT.md` §11 tablosundaki maddeler, kontrollü çok-tohumlu
ölçümle üretilmedilerse tekrar sınanmalı. Rapora §11.1 olarak bu düzeltme
eklendi.

---

### 1.5 Deep ensemble + OOD göstergesi — kalibrasyon

**Ne yapıldı:** `scripts/faz15_train_ensemble.py` ile v3 mimarisi **5 tohumla**
eğitildi (`models/dynamics_jepa3_ensemble_seed{0..4}`), anlaşmazlık eşiği
dağılım-içi test verisinden kalibre edildi.

**Kalibrasyon sonucu:**

| Ölçüm | n | Ortalama | Medyan | Maks | Eşik (%95) |
|---|---|---|---|---|---|
| Adım bazında | 416 | 0.0403 | 0.0397 | 0.0712 | **0.0613** |
| Trajectory | 26 | 0.0403 | 0.0399 | 0.0642 | **0.0615** |

**Not — ensemble üyeleri kovaryans terimi OLMADAN eğitildi.** Kalıcı
`train_jepa3_goal_joint` modülü v3 tarifini kullanıyor; kovaryans terimi
FAZ 0'da `train_jepa.py`'ye eklendi ama v3 modülüne dahil EDİLMEDİ (çünkü
3-tohum testinde doğruluk kazancı doğrulanamamıştı, yalnızca kararlılık
faydası vardı). Sonuç olarak üyeler epoch 9'da ıraksıyor ve en iyi
checkpoint **epoch 1**'de kalıyor.

Bu **bilinçli**: gösterge, canlıda gerçekten kullanılan modelin
(v3) belirsizliğini yansıtmalı. Ama şunu da gösteriyor: v3'ün en iyi
checkpoint'i 375 gradyan adımından sonra geliyor — FAZ 1.3'ün B bulgusuyla
(model epoch 1-5'te yakınsıyor) tutarlı ve aynı soruyu işaret ediyor:
öğrenme oranı bu problem için yüksek olabilir. **Ölçülmedi.**

**Arayüz:** `streamlit_app.py`'ye anlaşmazlık göstergesi eklendi — mevcut
kırmızı ekstrapolasyon uyarısının **yanına**, yerine değil. Checkpoint'ler
yoksa gösterge sessizce atlanıyor.

---

### 1.5 KABUL KRİTERİ SONUCU: **GEÇMEDİ**

`scripts/faz15_verify_ood_signal.py` ile 18 gerçek hasta/ilaç
kombinasyonunda ölçüldü:

| | n | Ortalama anlaşmazlık | Eşiği aşan |
|---|---|---|---|
| Dağılım içi | 12 | 0.0252 | 0/12 |
| Dağılım dışı (digoksin) | 6 | 0.0256 | **0/6** |

**DIŞI/İÇİ oranı 1.01× — fark yok. OOD yakalama oranı %0.**

**Kök neden, ham tabloda doğrudan görünüyor:** anlaşmazlık **hastaya** göre
değişiyor (hasta_e: 0.040–0.042, hasta_b: 0.019) ama **ilaca göre
neredeyse hiç değişmiyor** (hasta_a'da üç ilaç: 0.0222 / 0.0232 / 0.0237).
Yani gösterge, aksiyon uzayındaki dağılım-dışılığı değil, hasta
kodlamasındaki değişkenliği ölçüyor.

Mimari olarak beklenebilir bir sonuç: hedef-durum predictor'ında tahmin
`(1−α)·emb_t + α·(emb_baseline + goal_net(action))` biçiminde ve
`emb_baseline` hastadan geliyor. Digoksinin konsantrasyonu ~0 olduğu için
`goal_net(≈0)` tüm tohumlarda tutarlı biçimde küçük bir çıktı üretiyor —
**modeller hemfikir bir şekilde "etki yok" diyor ve hepsi aynı yönde
yanılıyor.**

**Bu, FAZ 0.5'te yazılan uyarının ölçülmüş doğrulanmasıdır:** aksiyon
vektörü ilaç kimliği taşımadığı sürece model, dağılım-dışı ilaçlarda
"bariz belirsiz" değil **kendinden emin şekilde yanlış** oluyor. Belirsizlik
göstergesi tam da yanılgının en tehlikeli olduğu yerde sessiz kalıyor.

#### Alınan önlem (arayüz)

Gösterge kaldırılmadı ama **"güvenilirlik onayı" olarak sunulması
engellendi**:

1. Başlık "Ensemble anlaşmazlığı" → **"Modeller arası değişkenlik"**
   (ne ölçtüğünü dürüstçe söylüyor).
2. Ekstrapolasyon uyarısı etkinken **yeşil "modeller uyumlu" mesajı
   GÖSTERİLMİYOR**; yerine düşük değerin bir güvence olmadığını açıklayan
   bir bilgi kutusu çıkıyor. Aksi hâlde kırmızı uyarının yanında yanıltıcı
   bir yeşil onay belirecekti — aktif zarar riski.
3. Yardım metnine ölçülmüş sınır yazıldı: "değeri hastaya göre değişiyor,
   ilaç/doza göre değil; düşük olması tahminin doğru olduğu anlamına
   GELMEZ."

#### Sonuç

**Kırmızı konsantrasyon-aralığı uyarısı, ensemble anlaşmazlığıyla
DEĞİŞTİRİLEMEZ.** O kural kesin ve açıklanabilir; ensemble ise bu problemde
OOD sinyali üretmiyor. Gerçek çözüm FAZ 0.5'te önerilen yerde duruyor:
aksiyon vektörüne ilacın farmakodinamik parametrelerini eklemek
(`[konsantrasyon, ec50, emax_hr, emax_sbp]`).

---

## FAZ 2 — Yeni fizikli veriyle regenerasyon (gece koşumu)

**Koşum:** 29 Ağustos 03:02–06:39, **7/7 aşama başarılı**, toplam 3.6 saat
(tahmin 8.5 saatti — erken durdurma ve 12 worker sayesinde çok daha hızlı).
`scripts/run_overnight.py`, loglar `logs/overnight/` altında.

### 2.1 Veri regenerasyonu

1560 trajectory, 12 worker, **178.7 dakika**, ara kayıtlı, kesinti yok.

**FAZ 0 doğrulamaları yeni veride: 12/12 kontrol GEÇTİ.** Özellikle CO
varyans alarmı artık **sessiz** (%13.14, eşik %1) — eski veride %0.079 ile
alarm veriyordu.

### 2.2 Eski / yeni veri karşılaştırması

| Ölçüm | ESKİ | YENİ | Değişim |
|---|---|---|---|
| Farklı doz sayısı | 2 | **1541** | **770×** |
| CO hastalar arası std | 0.0042 | **0.7429** | **179×** |
| CO ortalama | 5.0934 | 5.6437 | — |
| CO aralığı (L/dk) | 5.083–5.100 | **3.935–7.084** | gerçek klinik aralık |
| CO–kilo korelasyonu | −0.028 | **+0.957** | fizyolojik ilişki kuruldu |
| CO zaman içi değişim | %0.22 | %1.23 | 5.5× |
| test / val (satır) | 442 / 442 | **2652 / 2652** | 6× |

Üç düzeltme de (BSA/q0, PFC kapatma, log-uniform rastgele doz) veriye
yansımış durumda.

### 2.3 ANA SONUÇ — CO artık öğreniliyor

v3, yeni veriyle 3 tohumda eğitildi
(`models/dynamics_jepa3_v2newphys_seed{0,1,2}`), **156 trajectory**'lik
yeni test kümesinde ölçüldü:

| Alan | R² (3 tohum ort.) | MAE |
|---|---|---|
| EF | 0.9990 | 0.2404 |
| **CO** | **0.9959** | 0.0409 |
| HR | 0.9977 | 0.5628 |
| EDV | 0.9996 | 0.3809 |
| ESV | 0.9994 | 0.3337 |

**CO R²: ~0.12 (anlamsız) → 0.9959.** Aylarca "model CO'yu öğrenemiyor"
sanılan sorunun kaynağı gerçekten veriymiş.

Eğitim val kaybı da 0.2304 → **0.0021** (100×). En iyi epoch 6–9 (eski
veride 1–5), yani model artık gerçekten öğrenecek bir şey buluyor.

### 2.4 Rollout MAE — eski vs yeni veri (gamma=1.0, 3 tohum)

| Alan | Eski veri | Yeni veri | Değişim |
|---|---|---|---|
| EF | 0.4508 | **0.2642** | −%41 |
| HR | 0.8006 | **0.5717** | −%29 |
| EDV | 1.3069 | **0.5015** | −%62 |
| ESV | 0.7686 | **0.4147** | −%46 |
| CO | 0.0031 | 0.0406 | *(kıyaslanamaz — eski CO sabitti)* |

### 2.5 FAZ 1.3 (gamma) YENİ veriyle — artık NET karar

| Alan | gamma=1.0 | gamma=0.33 | kapalı |
|---|---|---|---|
| EF | 0.2642 | 0.2704 | 0.2545 |
| CO | 0.0406 | 0.0427 | 0.0346 |
| HR | 0.5717 | 0.5668 | 0.5662 |
| EDV | 0.5015 | 0.4765 | 0.5092 |
| ESV | 0.4147 | 0.4244 | 0.3933 |

**Karar: hiçbiri benimsenmedi, gamma=1.0 kalıyor** — ve bu sefer karar
GÜÇLÜ. Farklar 0.006–0.025 mertebesine düştü ve yön tutarsız.

**ÖNEMLİ:** Eski veride gamma=0.33 "EF'de %25, EDV'de %22 daha iyi"
görünüyordu ve "karar verilemedi (güç yetersiz)" diye kaydedilmişti. 6 kat
büyük test kümesiyle görülüyor ki **o fark gürültüymüş**. FAZ 1.2'nin
(test kümesini büyütme) değeri burada somutlaştı.

### 2.6 FAZ 1.4 (alpha) YENİ veriyle

| Alan | α=0.3 | α=0.5 | **α=0.7** |
|---|---|---|---|
| EF (havuz) | 0.2682 | 0.2744 | **0.2404** |
| HR (havuz) | 0.5929 | **0.4963** | 0.5628 |

Karar: yön 3 tohumda tutarsız → **α=0.7 kalıyor**. Eski verideki
"erken pencerede α monoton iyileşiyor" yapısı yeni veride korunuyor
(erken pencere EF: 0.279 / 0.284 / **0.253**).

### 2.7 BULUNAN KUSUR — 7. aşama benchmark'ı geçersiz

Gece koşumunun 7. aşaması, **eski veriyle eğitilmiş** modelleri (v1–v4)
**yeni fizikli** referans trajectory'lerle karşılaştırdı. Bu, projede daha
önce bir kez yaşanan ve açıkça uyarılan tutarsızlığın tekrarı.

Sonuçlar (EF 1.53–2.64, HR 4.4–6.2) model kalitesini **yansıtmıyor** —
kullanılamaz. Sebep orkestratör tasarımındaki eksiklik: yeni modeller
benchmark'ın varyant listesine eklenmemişti.

*Düzeltme:* `real_patient_benchmark.py`'ye `--newphys` seçeneği eklendi
(yeni fizikli model varyantları) ve benchmark yeniden çalıştırıldı.

---

### 2.8 BULUNAN GÜVENLİK AÇIĞI: model yalnızca esmolol'de güvenilir

Düzeltilmiş benchmark (yeni fizikli modeller, yeni fizikli referans,
3 tohum, 6 hasta) **ilaç bazında** ayrıştırıldığında:

| İlaç | EC50 oranı | PD uyumsuzluğu | EF MAE | Nabız MAE |
|---|---|---|---|---|
| **beta_bloker** (eğitim ilacı) | 1.0 | 0.000 | **0.214** | **0.432** |
| dobutamine | 14.7× | 0.547 | 0.739 (3.5×) | 3.187 (**7.4×**) |
| digoxin | 921× | 0.552 | 1.826 (8.5×) | 6.038 (**14×**) |

Hata, ilacın eğitim ilacından **farmakolojik uzaklığıyla monoton artıyor**.

**Açığın kendisi:** Uygulamadaki mevcut uyarı yalnızca KONSANTRASYON
aralığına bakıyordu. Sonuç:
- **dobutamin** konsantrasyon olarak HER ZAMAN dağılım içindeydi →
  **hiç uyarı almıyordu**, oysa nabızda 7.4 kat daha kötü.
- **digoksin**, FAZ 0.5'te doz aralığı genişletildikten sonra konsantrasyon
  olarak dağılım İÇİNE girdi (z = −0.68) → o uyarı da **artık
  tetiklenmeyecekti**, oysa nabızda 14 kat daha kötü.

Yani doz aralığını genişletmek, farkında olmadan **var olan tek uyarıyı da
etkisiz hâle getiriyordu**. Bu, FAZ 0.5'te yazılan "model bariz-dağılım-dışı
olmak yerine kendinden emin şekilde yanlış olur" uyarısının tam olarak
gerçekleşmesi.

**Kök neden:** Aksiyon vektörü yalnızca `[konsantrasyon]` taşıyor, ilaç
kimliği YOK. Model "konsantrasyon → etki" eşlemesini esmolol'ün EC50'siyle
öğreniyor; başka ilaçta aynı konsantrasyon farklı etki üretiyor.

**Alınan önlem:** `src/worldmodel/evaluation/drug_coverage.py` —
farmakodinamik modelin kendisinden türetilen bir ölçüt (keyfi eşik değil):
`emax_effect` etkiyi `c/(c+EC50)` olarak hesaplıyor; modelin öğrendiği eğri
ile ilacın gerçek eğrisi arasındaki en büyük fark, modelin o ilaçta ne kadar
yanılacağının doğrudan ölçüsü.

Arayüzde artık **eğitim ilacı dışındaki her ilaç için** uyarı çıkıyor
(dobutamin ve digoksin "ciddi" seviyede), ve bu uyarı ensemble
göstergesinin "güvence" mesajını da bastırıyor.

**GERÇEK ÇÖZÜM (uygulanmadı):** aksiyon vektörüne ilacın farmakodinamik
parametrelerini eklemek — `[konsantrasyon, ec50, emax_hr, emax_sbp]`.
`ACTION_DIM` 1→4 olur, tüm checkpoint'ler geçersiz kalır, veri yeniden
üretilmeli. Bu, projedeki en yüksek değerli açık iş.

**Test:** 10 yeni test (`tests/test_drug_coverage.py`). Toplam
**277 → 287, 287/287 geçiyor**.

---

## FAZ 3 — Derin veri denetimi ve delta-decoder

### 3.1 Derin veri denetimi — veri DOĞRU

`scripts/deep_data_audit.py`. FAZ 0 biçimsel kontroller yapıyordu (iç
tutarlılık, varyans, aralık); bu denetim **fizyolojik anlamlılığı** sınıyor:
CO'daki hareket gerçekten ilaca yanıt mı, yoksa PFC'yi kapatmanın sayısal
yan etkisi mi?

| Kontrol | Sonuç |
|---|---|
| Bozuk kayıt | 0 NaN/sonsuz, 0 kesinti, 1560 trajectory'nin hepsi tam 17 kare |
| **A. Yön** | Konsantrasyon pikinde CO **%93.1'inde DÜŞÜYOR** (beta-bloker için doğru) |
| **B. Zamanlama** | trajectory içi korelasyon(konz, CO) **medyan −0.995**; %84.6'sı < −0.7 |
| **C. Doz-yanıt** | korelasyon(log doz, ΔCO) = **−0.724**; çeyrekler: −0.003 / −0.032 / −0.217 (monoton) |
| **F. Başlangıç** | Aynı hastanın iki dozunda ilaç-öncesi CO farkı **tam 0.000000** |

**Anormal görünen %6.9 incelendi:** CO'nun yükseldiği 107 trajectory'nin doz
medyanı 0.0099 mg/kg — düşenlerin **%18'i** kadar; yükselme büyüklüğü
ortalama 0.005 L/dk. Yani ilaç etkisinin ihmal edilebilir olduğu çok düşük
dozlar, sayısal gürültü baskın. **Veri hatası değil.**

**Örnek trajectory (en yüksek doz, 0.999 mg/kg):**

| dk | konsantrasyon | CO |
|---|---|---|
| 0.0 | 0.000 | 5.406 |
| 5.0 | **0.325** (pik) | **4.844** (−%10.4) |
| 20.0 | 0.137 | 5.123 |
| 40.0 | 0.030 | 5.338 |

Ders kitabı niteliğinde bir ilaç yanıt eğrisi.

**SONUÇ: Veri doğru, temiz ve fizyolojik olarak anlamlı. Öğrenilecek sinyal
gerçek.** Modelin taban çizgiyi geçememesi bir veri sorunu DEĞİL.

### 3.2 Asıl zorluk: dinamik, hastalar arası farkın yanında küçük

| Alan | Trajectory içi hareket | Hastalar arası std | Oran |
|---|---|---|---|
| CO | 0.0737 | 0.7429 | 0.099 |
| HR | 1.4674 | 15.6501 | 0.094 |
| EF | 0.3024 | 9.2066 | 0.033 |
| EDV | 0.3355 | 22.9685 | 0.015 |
| ESV | 0.3079 | 16.6936 | 0.018 |

Model **mutlak değer** tahmin ediyor: hem hastanın seviyesini yeniden
üretmeye hem hareketi yakalamaya çalışıyor. Seviye hatası (0.24–0.38)
hareketi (0.14–0.15) boğuyor — bu yüzden R² 0.999 olmasına rağmen
persistence taban çizgisi geçilemiyor.

### 3.3 Delta decoder — büyük iyileşme, ama yetmiyor

`scripts/faz3_delta_decoder_experiment.py` — decoder mutlak değer yerine
baseline'dan farkı tahmin ediyor (`tahmin = baseline + decoder(embedding)`).
Yapısal getirisi: `decoder(...)=0` çıktısı tam olarak persistence demek.

| Alan | Mutlak decoder | **Delta decoder** | Persistence | Oran |
|---|---|---|---|---|
| EF | 0.2404 | **0.1360** (−%43) | 0.1261 | 0.93 |
| CO | 0.0409 | **0.0310** (−%24) | 0.0301 | 0.97 |
| HR | 0.5628 | 0.6113 | 0.5881 | 0.96 |
| EDV | 0.3809 | **0.1720** (−%55) | 0.1332 | 0.77 |
| ESV | 0.3337 | **0.1623** (−%51) | 0.1402 | 0.86 |

Hata yarı yarıya düştü ama taban çizgi hâlâ geçilemedi (%3–23 geride).
İstatistiksel karar: 3 tohumun 0'ında daha iyi → **benimsenmedi**.

### 3.4 KÖK NEDEN BULUNDU — otoregresif çerçeve bu veri için yanlış

`transient_integration.compute_absolute_targets()` docstring'i açıkça
söylüyor:

> "HER ZAMAN baseline_* referanslarından hesaplar, önceki bir çağrının
> SONUCUNU asla girdi olarak almaz — biriktirmenin YAPISAL OLARAK imkansız
> olduğunu garanti eder."

Yani **hedef, hafızasız bir fonksiyon**: her kare (baseline, o anki
konsantrasyon) ikilisinden belirleniyor. Derin denetim bunu ampirik olarak
da doğrulamıştı (korelasyon medyanı −0.995).

Ama JEPA **otoregresif** — 16 adım boyunca kendi tahminini besliyor.
Hedef hafızasızsa bu, fayda sağlamadan hata biriktirir.

**TEST** (`scripts/faz3_direct_vs_autoregressive.py`): hiç rollout kurmadan,
doğrudan `(baseline skalerler + 11 kovaryat + konsantrasyon) → fark`
eşlemesi öğrenen 2 katmanlı basit bir MLP.

| Alan | **DOĞRUDAN** | Otoregresif JEPA | Persistence | Kazanç |
|---|---|---|---|---|
| EF | **0.0305** | 0.1360 | 0.1261 | **4.1×** |
| CO | **0.0050** | 0.0310 | 0.0301 | **6.0×** |
| HR | **0.0487** | 0.6113 | 0.5881 | **12.1×** |
| EDV | **0.0572** | 0.1720 | 0.1332 | 2.3× |
| ESV | **0.0391** | 0.1623 | 0.1402 | 3.6× |

Üstelik bu model **daha AZ bilgi** kullanıyor — basınç/hacim eğrilerini
(200 boyut) hiç görmüyor.

**SONUÇ: sorun kapasitede ya da hiperparametrede değil, MİMARİDE.**
Otoregresif rollout bu veri için yanlış çerçeve.

**DÜRÜST NOT:** Doğrudan eşleme bir "dünya modeli" değil — durum yuvarlamıyor.
Gerçek fizyolojide hafıza VARDIR; buradaki yokluk, veri üretiminin
`compute_absolute_targets` tasarımından geliyor. Seçim net:
- **(a)** Bu veriyi modellemek amaçsa, doğrudan eşleme açık ara üstün.
- **(b)** Gerçek hafızalı bir dünya modeli amaçsa, **veri üretiminin kendisi
  değişmeli** (her kare önceki kareden devam etmeli, mutlak hedef
  atamasından vazgeçilmeli).

---

## 30 Ağustos 2026 — (b) yolu denendi, sonuç: soru yanlış sorulmuştu

Yukarıdaki (a)/(b) ikilemi **her ikisi de yanlış öncüle dayanıyordu.**
Gece boyunca (b) yolunu uçtan uca yürüttüm ve kök nedenin başka yerde
olduğunu buldum.

### Yapılanlar

1. **Veriye gerçek hafıza konuldu.** Etki-bölmesi gecikmesi (effect
   compartment, Sheiner ve ark. 1979) eklendi, kare aralığı 150 s → 10 s.
   Yeni veri `transient_dataset_v3_lag`: 375.960 kare, hafıza %1.7 → **%14.5**,
   0 kesilme, 12/12 doğrulama geçti, 317 dakika.

2. **Dört mimari müdahale denendi, hepsi 3 tohumla ölçüldü:**
   - α'yı doğru değere çekmek (0.7 → 0.221; `tau = -dt/ln(1-α)`)
   - C0: duruma bağımlı α — **reddedildi** (öğrenilen α 0.221→0.014'e çöktü)
   - C: çok adımlı latent hedef K=8 — eşiği geçmiyor
   - B': yinelemeli minGRU gizli durumu — daha kötü

3. **İki veri kaldıracı denendi, ikisi de kapandı:**
   - Kısmi kazançlı PFC: sinyalin >%50'sini koruyup hafızayı artıran
     hiçbir parametre ayarı yok
   - Çoklu doz: kapsamı %45→%94 büyütüyor ama mutlak artığı düşürüyor

### Kök neden

Yapmadığım tek teşhis her şeyi çözdü: **öğretmen-zorlamalı çözme** —
tahminci hiç kullanılmadan, gerçek durum kodlanıp geri çözülerek.

| Alan | Öğretmen-zorlamalı | Tam 240 adım rollout |
|---|---|---|
| EF | %206 | %202 |
| CO | %114 | %129 |
| EDV | %320 | %395 |

**Rollout hatanın neredeyse hiçbirini eklemiyor.** Dört mimari müdahalenin
hepsi yanlış bileşene saldırıyordu.

Temsil aslında sağlam: baseline'a göre gerçek değişim ile çözülen değişim
arasındaki **korelasyon 0.91–0.98**. Sorun hasta-başına **sabit bir kayma**;
mutlak okumada o kayma sinyali boğuyordu.

### Çözüm ve doğrulaması

```
tahmin = gerçek_baseline + (dec(emb_t) − dec(emb_0))
```

Aynı ağırlıklar, yeniden eğitim yok. **Benimseme eşiğini 5 alanın 5'inde de
geçen ilk değişiklik** (p=0.0001, Cliff's δ = −0.58..−0.72, 3/3 tohum).
Canlıya alındı, arayüzde karşılaştırma anahtarı var.

### Yukarıdaki (a)/(b) ikilemine düzeltme

- **(b) gerekli değildi.** Veriye hafıza koymak mimariyi kurtarmadı; koymadan
  da delta çözme kurtarırdı. Yeni veri yine de değerli (14 kat örnek, gerçek
  hafıza) ama sorunun cevabı o değildi.
- **(a)'daki "otoregresif çerçeve bu veri için yanlış" hükmü fazla genişti.**
  Doğru hüküm: *okuma* yanlıştı. Düzeltilince otoregresif JEPA 5 alanın
  4'ünde persistence'ı yeniyor.
- **Doğrudan model hâlâ 2–6 kat önde** ve bu fark öğretmen-zorlamalı sınırda
  bile duruyor — yani kalan fark tahminciden değil **temsilden** geliyor
  (215 boyutun 64'e sıkıştırılması).

### Ders

Mimariyi suçlamadan önce okuma yolunu izole et. FAZ 3'teki delta-decoder
işareti (%43-55 iyileşme) oradaydı; persistence'ı geçemediği için
reddedilmişti ve yeterince ağırlık verilmedi.
