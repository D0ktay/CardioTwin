# Proje Tarihçesi — Baştan Sona Tam Kayıt

**Kapsam:** 22 Temmuz 2026 (ilk commit) — 8 Eylül 2026 (bugün).
**Amaç:** Bu belge, projenin **tamamının** tek bir yerde, kronolojik ve
teknik ayrıntısıyla dökümü. `README.md`, `CALIBRATION_REPORT.md`,
`JEPA_SYSTEM_REPORT.md`, `VALIDATION_LOG.md`, `YENI_FIZIGE_GECIS.md`,
`N_DRUG_AUDIT.md`, `RESEARCH_N_DRUG.md`, `N_DRUG_REPORT.md`,
`DEVIR_RAPORU.md`, `V5_GELISTIRME_RAPORU.md` ve 81 git commit'inin tamamı
okunup senteze edildi. Bir sonraki adım (makale yazımı) için ham
malzeme — hiçbir sayı burada uydurulmadı, hepsi kaynak belgelerden.

**Nasıl okunmalı:** Bölüm A-C temel simülasyon motorlarını (PK/PD +
CircAdapt + N-ilaç genellemesi), Bölüm D öğrenilmiş dünya modelini (JEPA,
projenin en büyük ve en derin kısmı) kronolojik olarak anlatıyor. Bölüm E
metodolojik dersleri, Bölüm F şu anki durumu ve açık soruları topluyor.

---

## İçindekiler

- [Bölüm 0 — Proje Nedir, Tek Paragrafta](#bölüm-0--proje-nedir-tek-paragrafta)
- [Bölüm A — Temel Simülasyon: PK/PD + CircAdapt](#bölüm-a--temel-simülasyon-pkpd--circadapt)
- [Bölüm B — N-İlaç (Polifarmasi) Genellemesi](#bölüm-b--n-ilaç-polifarmasi-genellemesi)
- [Bölüm C — Kalibrasyon Durumu (dürüstlük denetimi)](#bölüm-c--kalibrasyon-durumu-dürüstlük-denetimi)
- [Bölüm D — JEPA: Öğrenilmiş Dünya Modeli](#bölüm-d--jepa-öğrenilmiş-dünya-modeli)
  - [D.1 Neden ve temel mimari](#d1-neden-ve-temel-mimari)
  - [D.2 v1 → v2 → v3 evrimi (Ağustos ortası)](#d2-v1--v2--v3-evrimi-ağustos-ortası)
  - [D.3 25 Ağustos — kusur denetimi ve CO'nun kök nedeni](#d3-25-ağustos--kusur-denetimi-ve-conun-kök-nedeni)
  - [D.4 FAZ 0-1 — Doğrulama altyapısı (28-29 Ağustos)](#d4-faz-0-1--doğrulama-altyapısı-28-29-ağustos)
  - [D.5 FAZ 2 — Tam veri regenerasyonu (29 Ağustos gece)](#d5-faz-2--tam-veri-regenerasyonu-29-ağustos-gece)
  - [D.6 FAZ 3 — Derin denetim ve "kök neden" krizi (29-30 Ağustos)](#d6-faz-3--derin-denetim-ve-kök-neden-krizi-29-30-ağustos)
  - [D.7 30 Ağustos gecesi — kırılma noktası: okuma sorunuydu](#d7-30-ağustos-gecesi--kırılma-noktası-okuma-sorunuydu)
  - [D.8 JEPA v4 (D-JEPA) — 5/5 alanda persistence'ı geçen ilk model](#d8-jepa-v4-d-jepa--55-alanda-persistenceı-geçen-ilk-model)
  - [D.9 JEPA v5 — çift akışlı (dual-stream) encoder, ilk sürüm (3 Eylül)](#d9-jepa-v5--çift-akışlı-dual-stream-encoder-ilk-sürüm-3-eylül)
  - [D.10 8 Eylül — v5'in gerçek rejimde çürütülmesi ve yeni bulgular](#d10-8-eylül--v5in-gerçek-rejimde-çürütülmesi-ve-yeni-bulgular)
- [Bölüm E — Metodolojik Dersler (tüm projeden damıtılmış)](#bölüm-e--metodolojik-dersler-tüm-projeden-damıtılmış)
- [Bölüm F — Şu Anki Durum ve Açık Sorular](#bölüm-f--şu-anki-durum-ve-açık-sorular)
- [Ek — Çürütülen Fikirler, Tam Liste](#ek--çürütülen-fikirler-tam-liste)
- [Ek — Dosya ve Script Haritası](#ek--dosya-ve-script-haritası)

---

## Bölüm 0 — Proje Nedir, Tek Paragrafta

**Mini Klinik Dünya Modeli**, Vivax'ın Acudx mimarisinden ilham alan bir
kavram-kanıtı (proof-of-concept): bir hastanın durumunu (nabız, tansiyon,
kalp mekaniği) alıp bir aksiyon (ilaç verilmesi) uyguladığında ortaya
çıkan yeni durumu hesaplayan bir **"dünya modeli"**. Üç katmanı var:
(1) kendi yazılmış **PK/PD** (farmakokinetik/farmakodinamik) Monte Carlo
simülasyonu, (2) bağımsız akademik bir motor olan **CircAdapt**
(`VanOsta2024`) — gerçek kalp-damar mekaniğini fizik denklemleriyle çözen
bir simülatör, (3) CircAdapt'in ürettiği veriden öğrenen, fiziği hiç
bilmeden kalbin bir sonraki anını **embedding uzayında** tahmin eden bir
sinir ağı — **JEPA** (Joint-Embedding Predictive Architecture). Arayüz:
Streamlit, canlı demo `klinik-pkpd-world-model-base-*.streamlit.app`.

Proje 22 Temmuz 2026'da başladı, 81 commit ve ~6.5 hafta boyunca
genişledi: önce PK/PD+CircAdapt temeli, sonra N=1..8 ilaca genelleme,
sonra kalibrasyon/dürüstlük denetimi, en büyük ve en uzun bölüm ise
CircAdapt'i taklit etmeye çalışan JEPA dünya modelinin defalarca inşa
edilip yıkılıp yeniden inşa edilmesi.

---

## Bölüm A — Temel Simülasyon: PK/PD + CircAdapt

### A.1 PK/PD motoru

**Farmakokinetik (PK)** — ilacın vücutta nasıl dağılıp atıldığı. Tek
kompartmanlı model (çoğu ilaç):

```
C(t) = (Doz / Vd) × [ka / (ka − ke)] × (e^(−ke·t) − e^(−ka·t))
```

İki üstel sürecin farkı: emilim (`ka`) ve eliminasyon (`ke`). Esmolol gibi
IV bolus ilaçlar için **iki-kompartmanlı** model de var (santral + periferik
doku, `k10`/`k12`/`k21`), çözümü iki üstelin toplamı (biexponential).
Böbrek/karaciğer yetmezliği `organ_function_adjusted_ke()` ile `ke`'yi
orantılı düşürüyor.

**Farmakodinamik (PD)** — konsantrasyonun etkiye dönüşümü. Emax formülü
(ilaç-reseptör bağlanma denge kinetiğinden, Michaelis-Menten ile
matematiksel olarak aynı):

```
etki_oranı = sensitivity × C / (EC50 + C)
nabız = bazal_nabız − Emax_hr × etki_oranı
```

Etki-bölmesi (Keo) gecikme modeli, nabız/tansiyon etkilerinin farklı
zamanlarda tepe yapmasını sağlıyor. Elektrolitler (hiperkalemi → AV
iletim yavaşlaması, kalsiyum → kontraktilite) de PD'ye giriyor.

**Monte Carlo + doz önerisi.** Her hasta+ilaç kombinasyonu 300 kez —
`ke` ve `sensitivity` log-normal dağılımdan yeniden örneklenerek —
koşulup gerçekçi bir sonuç dağılımı üretiliyor. `recommend_dose()`,
bradikardi riskini %5 eşiğinin altında tutan en yüksek dozu, mekanik risk
(CircAdapt'ten LVEDV artışı) ve polifarmasi/elektrolit uyarılarıyla
birlikte öneriyor.

### A.2 CircAdapt motoru

`VanOsta2024` modeli — kasılma, kapakçık, basınç-hacim ilişkisini gerçek
fizik denklemleriyle çözen, tüm dolaşım döngüsünü (4 oda, sistemik/pulmoner
damar yatakları, kapakçıklar, PressureFlowControl/PFC baroreseptör-refleks
benzetmesi) modelleyen bağımsız bir motor. İlaç sınıfına göre farklı
CircAdapt parametresini hedefliyor: beta-bloker/pozitif-inotrop
`t_cycle`+`Sf_act`+`c_tau_av1`, vazodilatör `t_cycle`+`ArtVen.p0`.

**Klinik metrikler:** EF = (EDV−ESV)/EDV×100 (normal ≥55), CO =
(EDV−ESV)×HR/1000 (normal 4-8 L/dk).

### A.3 Bulunan mühendislik hataları (CircAdapt'in dokümante edilmemiş davranışları)

Bunların hepsi **sessizce** yanlış sonuç üretiyordu (hata fırlatmadan) ve
izole test betikleriyle keşfedildi — bu deneyim, `CLAUDE.md`'deki "CircAdapt
parametrelerini asla tahmin etme" kuralının kaynağı:

1. **Parametre ataması sessizce geri dönüyor** — `model[bileşen][parametre]
   = dizi` bazı parametrelerde (`Patch.Sf_act`, `ArtVen.p0`,
   `Timings.c_tau_av1`) yeniden atama SONRASI eski değere geri dönüyor. Çözüm:
   sadece yerinde (in-place) mutasyon kalıcı.
2. **PFC, manuel damar direnci değişikliklerini nötralize ediyor** —
   `model.run(stable=True)` sırasında `ArtVen` direncini kendi hedef
   basıncına göre otomatik ayarlıyor. Çözüm: akut etkiler için
   `PFC.is_active = False`.
3. **AV gecikmesi doğrudan atanamıyor** — `Timings.tau_av` her adımda
   `c_tau_av0 + c_tau_av1 × t_cycle` formülünden yeniden hesaplanıyor.
   Çözüm: katsayı `c_tau_av1`'i mutasyona uğrat.
4. **Bazal nabız hiç kişiselleştirilmiyordu** — CircAdapt her zaman kendi
   jenerik ~70.6 bpm'inden başlıyordu, hastanın kendi `baseline_hr`'ı hiç
   yansımıyordu. Çözüm: `calibrate_circadapt_to_patient()`, her koşumun
   başında `t_cycle = 60/baseline_hr` atıyor.
5. **`ModelCrashed` normal bir durum** — bazı hasta/ilaç kombinasyonlarında
   sayısal kararsızlık; `run_stable()` "ısınma" turu ile tekrar dener.
6. **`model["Solver"]["t"]` her çağrıda sıfırlanır.**

### A.4 Dürüstlük & izlenebilirlik ilkesi (projenin başından beri)

Her parametre üç kategoriden birine ayrılıyor ve arayüzde/PDF raporda
görünüyor: 📚 **Literatür** (yayınlanmış kaynak), ⚠️ **Varsayım** (yönü
gerçek, sayısı temsili), 👤 **Hasta verisi**. Her PDF raporda silinemez
uyarı: *"SİMÜLASYON SONUCU — EĞİTİM/ARAŞTIRMA AMAÇLIDIR. KLİNİK KARAR ALMA
İÇİN KULLANILAMAZ."* Bu ilke, `CALIBRATION_REPORT.md`'de sistematik olarak
uygulanıyor (bkz. Bölüm C).

---

## Bölüm B — N-İlaç (Polifarmasi) Genellemesi

Proje başlangıçta yalnızca N=1/N=2 ilaç için güvenilirdi. 7 ADIM'lık bir
çalışmayla (ADIM 0-7, commit `c793d00`..`378ea26`, 267 mevcut + 70 yeni
test = 337/337 yeşil) N=1..8'e genellendi.

### B.1 Literatür araştırması ve mimari kararlar (`RESEARCH_N_DRUG.md`, ADR-1..7)

13 kaynak tarandı (Loewe additivity/GIE, Bliss independence, Highest Single
Agent, MuSyC — Wooten ve ark. 2021 Nature Comm., ZIP — Yadav ve ark. 2015,
Chou-Talalay CI, FDA/ICH M12 2024). Kararlar:

- **İstatistiksel motor (HR/SBP büyüklüğü):** Loewe additivity, N ilaca
  genelleştirilmiş biçimde. `min(Emax)` tavanı **kaldırılmadı** — hiçbir
  literatür yöntemi (MuSyC dahil) bunu kalibrasyon verisi eksikliğinde
  uygulanabilir kılmıyor; bunun yerine kullanıcıya hangi ilacın tavanı
  belirlediği açıkça gösteriliyor.
- **CircAdapt'e uygulanan parametre çarpanları:** ilaç-başına sırayla
  çarpımsal birikim (Bliss independence'ın "kalan fraksiyonların çarpımı"
  formülasyonuyla örtüşen) — N=4 ilaçla 24 permütasyonun tamamen
  sıra-bağımsız olduğu çalışma-zamanında doğrulandı.
- **Zıt yönlü ilaçlar** (biri nabzı düşürür, biri artırır): literatürde
  standart yöntem yok — proje kendi mühendislik kararını uyguluyor
  (Emax işaretine göre gruplama + gruplar arası işaretli toplam),
  kod/arayüzde açıkça "literatürden gelen bir yöntem değil" etiketli.

### B.2 Denetim ve düzeltilen kritik hatalar (`N_DRUG_AUDIT.md`, 8 şüphe A-H)

- **AV-blok formül sapması** (N=5'te ölçülen **%52**): istatistiksel
  motorun AV-iletim çarpanı CircAdapt'in gerçek ilaç-başına çarpımsal
  formülüyle hizalandı.
- **PK-DDI kaybı N≥3'te**: `run_polypharmacy_simulation_loewe()`'ye eksik
  `drug_keys`/`pk_interaction_matrix` parametreleri eklendi.
- **`t_cycle` hiç kontrol edilmiyordu** — en kırılgan CircAdapt parametresi
  (3.0x'te çöküyor) için genelleştirilmiş bir ön-kontrol eklendi.
- **PD interaction teriminin asimetrisi** — N≥3'te simetrikleştirildi.

### B.3 Ölçülmüş CircAdapt çöküş eşikleri (`CALIBRATION_REPORT.md` §10)

`t_cycle`: **3.0x**'te çöküyor (en kırılgan). `Sf_act`: **100x**'te.
`c_tau_av1`: **5-7x** arası (Discrete AV blok mekanizması bu eşiğin
altına, 3.0x güvenlik payıyla yerleşiyor — bkz. §C.4). `ArtVen.p0[0]`:
test edilen 0.01x-500x aralığında hiç çökmedi (sonsuz güvenli değil,
sadece bu aralıkta güvenli).

### B.4 Uçtan uca doğrulama

Playwright/Chromium (headless) ile N=3 (Esmolol+Digoksin+Dobutamin)
gerçek tarayıcıda tıklanarak test edildi; N=5, N=8 CLI üzerinden. Canlı
Streamlit Cloud deploy'unda da (2026-07-31) N=3/N=5 doğrulandı, yerel
davranışla birebir tutarlı.

### B.5 Bilinçli olarak yapılmayanlar (dürüstçe belgelendi)

MuSyC/ZIP/3. parti sinerji paketleri entegre edilmedi (kalibrasyon verisi
eksikliği); `min(Emax)` tavanı kaldırılmadı; zıt yönlü kombinasyon kuralı
literatür kaynaklı değil; Monte Carlo yolu ilaç seçim sırasından
bit-düzeyinde bağımsız değil (istatistiksel olarak aynı dağılım, farklı
dizi).

---

## Bölüm C — Kalibrasyon Durumu (dürüstlük denetimi)

`CALIBRATION_REPORT.md`, projedeki HER parametrenin kaynağını (gerçek
literatür / temsili varsayım / hasta girdisi) sistematik olarak belgeliyor.

### C.1 İlaç parametreleri — kaynak durumu

| İlaç | PK | PD (emax/ec50) |
|---|---|---|
| Esmolol | ✅ Gerçek (Wiest 1991, FDA) | 🔶 EC50 kısmen kalibre (§C.2), emax hâlâ temsili |
| Nikardipin | ✅ Gerçek (DailyMed) | ⚠️ Temsili, EC50 çıkarılamadı |
| Dobutamin | ✅ Gerçek ama bolus-eşdeğeri yaklaşıklık | ⚠️ Temsili — Ahonen 2008: incelenen aralıkta doygunluk GÖZLENMEDİ |
| Digoksin | ✅ Gerçek | ⚠️ Temsili, araştırma sonuçsuz kaldı |
| Sodyum Nitroprussid | ✅ Gerçek (FDA) | 🔶 EC50 pediatrik literatürden ekstrapole |

**Genel sonuç:** PK'nin "iskelet" kısmı (ka/ke/Vd, dozlar) genel olarak
güvenilir. PD'nin "büyüklük" kısmı (emax/ec50) neredeyse hiçbir ilaçta
gerçek bir doz-yanıt çalışmasından kalibre edilmedi — **bu, projenin en
büyük tek kalibrasyon boşluğu.**

### C.2 Esmolol EC50 kalibrasyonu — kısmi başarı

Reilly ve ark. (*Eur J Clin Pharmacol*) EC50'yi infüzyon hızı cinsinden
veriyor (113 mcg/kg/dk). `Css = R/Cl` dönüşümüyle:

```
113 mcg/kg/dk × 60 = 6.78 mg/kg/saat
EC50 = 6.78 / 9.2 ≈ 0.737 mg/L   (önceki temsili değer: 0.03 mg/L — ~24× fark)
```

Bu değişiklik modelin davranış rejimini de değiştirdi: eski (0.03 mg/L)
EC50'de pik konsantrasyon EC50'ye yakındı (Emax doygun), yeni (0.737
mg/L) EC50'de pik konsantrasyon çok altında kalıyor (Emax neredeyse
doğrusal rejimde) — bu ayrım, 8 Eylül'deki v5 araştırmasında (§D.10)
"aksiyonu log ölçekle" fikrinin çürütülmesinin doğrudan sebebi oldu.

### C.3 Klinik doğrulama (`tests/test_clinical_validation.py`)

Esmolol için 5 karşılaştırma, gerçek yayınlanmış çalışmalarla: onset ≤2 dk
✅, %90 etki ≤5 dk ✅, doz-süre ilişkisi ✅, pik nabız azalma oranı ✅ (ama
**tesadüfi olabileceği dürüstçe not edildi** — kaynak sürekli infüzyon,
model tek bolus), 60 dk konsantrasyon düşüşü ✅.

### C.4 Faz 4-5 — Polifarmasi klinik doğrulaması ve AV düğümü

Esmolol+digoksin "tehlikeli kombinasyon" senaryosu karışık kanıtla
karşılaştı: bir kaynak destekliyor, biri doğrudan çelişiyor — risk
**popülasyona bağlı**, tek başına ilaç çiftine değil (Faz 4'ün asıl
bulgusu). Faz 5'te CircAdapt tarafında da AV-düğümü ilaç/elektrolit
etkisinin ayrı kanallardan geçtiği bulundu ve birleştirildi; doğru
metrikte (tau_av, ms) ölçülünce esmolol AV gecikmesini sağlıklı hastada
+17.3ms, hiperkalemik hastada +25.0ms uzatıyor (mutlak etki hiperkalemik
hastada daha büyük — vaka raporuyla uyumlu yön).

### C.5 Discrete AV blok (Gap #3)

`Timings.c_tau_av1` 7x'te CircAdapt'i çökertiyor. `AV_BLOCK_THRESHOLD_
MULTIPLIER = 3.0` (güvenlik payı) aşılınca CircAdapt hiç çağrılmadan
doğrudan 35 bpm kaçış ritmine geçiliyor (`ModelCrashed` hiç
tetiklenmiyor, spy testiyle doğrulandı). Sadece 3. derece AV blok
modelleniyor; 1./2. derece ve Wenckebach periyodikliği bilinçli olarak
kapsam dışı.

### C.6 Sürekli infüzyon PK modeli

Dobutamin/nitroprussid, standart Rowland & Tozer infüzyon formülüyle
(`plasma_concentration_infusion`) temsil ediliyor —eskiden yanlış şekilde
"bolus-eşdeğeri" olarak modelleniyorlardı. `run_reference_trace()`
(Dünya Modelini Gözlemle sayfası) bu değişikliğe dahil edilmedi, dürüstçe
belgeli bir kapsam sınırı.

---

## Bölüm D — JEPA: Öğrenilmiş Dünya Modeli

Bu, projenin en büyük ve en uzun bölümü — CircAdapt'i taklit eden bir
sinir ağının inşası, defalarca kırılıp düzeltilmesi, ve nihayetinde iki
paralel sürümün (v4/D-JEPA ve v5/dual-stream) birbirine karşı sınanması.

### D.1 Neden ve temel mimari

CircAdapt güvenilir ama yavaş: 40 dakikalık bir trajectory ~96 saniye
sürüyor (her karede 150-190 kalp atımı). JEPA, 103 bin parametrelik küçük
bir MLP — CPU'da milisaniyeler. Amaç CircAdapt'in yerini almak değil,
interaktif "ne olurdu" keşfi için **hızlı bir tahmin katmanı**.

Beş hedef değişken (`SCALAR_TARGET_FIELDS`): **EF** (ejeksiyon fraksiyonu),
**CO** (kardiyak debi), **HR** (nabız), **EDV** (diyastol-sonu hacim),
**ESV** (sistol-sonu hacim). Matematiksel olarak yalnızca 3 bağımsız
değişken var (EDV, ESV, HR) ama decoder bunu bilmeden 5'ini de bağımsız
regresyon hedefi olarak öğreniyor (cebirsel türetme denendi, CO R²
-38..-94'e çöktü, çürütüldü — bkz. Ek).

**Bileşenler:** Encoder (state→embedding, 215→64), TargetEncoder (EMA
kopyası, gradyan almaz — JEPA'yı JEPA yapan collapse-önleyici mekanizma),
Predictor (embedding uzayında tahmin), Decoder (embedding→5 skaler).

**Veri:** `sample_synthetic_patient` → `plasma_concentration` (PK) →
`emax_effect`+`apply_effect_to_vitals` (PD) → `run_transient_trajectory`
(CircAdapt kare kare) → `dataset.npz` (satır=kare). Hasta-düzeyi split
(`determine_split`), sızıntı yok. `compute_absolute_targets()` **her
karede mutlak hedefi baseline'dan yeniden hesaplıyor** — biriktirme
yapısal olarak imkânsız (bu tasarım kararı, D.6-D.7'deki krizin kökü
olacak).

### D.2 v1 → v2 → v3 evrimi (Ağustos ortası)

**İlk (delta-tabanlı) Predictor:** `embedding_{t+1} = embedding_t +
Predictor(embedding_t, action_t)`. Zayıf aksiyonlarda delta≈0'a
yakınsıyor, otoregresif rollout'ta hata biriktiriyor.

**Hedef-durum (goal-conditioned) geçişi:** kullanıcı önerisiyle,
CircAdapt'in "her adımda mutlak hedefi taze hesapla" mantığının
embedding-uzayı karşılığı:

```
goal_t = embedding_baseline + goal_net(action_t)
embedding_{t+1} = (1−α)·embedding_t + α·goal_t     (α=0.7 sabit)
```

α öğrenilebilir yapılınca ölçek dejenerasyonu yaşandı (kayıp 200 epoch'ta
88 binden 566 trilyona patladı) — **sabit tutuldu.**

3-seed sonucu (40. dk R², eski canlı model vs yeni): EF 0.990→0.995,
Nabız 0.977→0.991, LVEDV 0.943→0.986, LVESV 0.985→0.996 hepsi 3/3
tohumda kazanç; CO seed'e göre −0.48..+0.21 arası tutarsız.

**v1 hibrit karar:** gerçek senaryoda test edilince EF'nin erken zirvede
ters yönde hareket ettiği, CO'nun tutarsız olduğu bulundu — Streamlit
**iki modeli paralel çalıştırıp alan bazında birleştirdi** (Nabız/LVEDV/
LVESV→yeni, EF/CO→eski).

**v3 (goal+joint, 25 Ağustos):** hibrit uzlaşmanın yerine, hedef-durum
predictor + uçtan-uca (joint) decoder eğitimi **birleştirildi**
(`train_jepa3_goal_joint.py`). İkisi ortogonal: biri genellemeyi, biri
skaler doğruluğu sağlıyor. `decoder_loss_weight=0.5` en iyisi (0.3/0.5/
1.0/2.0 tarandı). **Sentetik test kümesinde, 5 alanın 5'inde ve 3
tohumun 3'ünde persistence'ı geçen ilk model.**

**Yeni benchmark ihtiyacı:** sentetik test kümesi (eğitim verisini üreten
aynı örnekleyiciden) yanıltıcı bulundu — JEPA v2 orada kazanırken 6 gerçek
hastanın 5'inde nabızda kaybediyordu. `real_patient_benchmark.py` yazıldı
(6 gerçek hasta × tüm desteklenen ilaçlar, dağılım içi/dışı ayrı
raporlanıyor). Gerçek hastalarda (12 dağılım-içi kombinasyon):

| Alan | v1 hibrit | v2 (joint) | **v3 (goal+joint)** |
|---|---|---|---|
| EF | 1.142 | 0.935 | **0.819** |
| Nabız | 2.012 | 2.729 | **2.007** |
| LVEDV | 2.213 | 2.198 | **1.790** |
| LVESV | 1.248 | 0.971 | **0.570** |

**Dağılım dışı tuzağı bulundu:** eğitim verisi pik konsantrasyonu
[0.0325, 0.3251] mg/L; digoksinin varsayılan dozdaki piki 0.0010 mg/L —
eğitim minimumunun **32 katı altında**. Bu, ortalama hataya karıştığında
yanlış model seçimine yol açıyordu (nabızda v1 kazanıyor GÖRÜNÜYORDU).
Ayrıştırınca v3'ün kazandığı görüldü. Streamlit'e kırmızı ekstrapolasyon
uyarısı eklendi.

### D.3 25 Ağustos — kusur denetimi ve CO'nun kök nedeni

**VICReg kovaryans terimi eklendi.** JEPA'da varyans terimi vardı ama
kovaryans (embedding boyutları arasındaki korelasyonu cezalandıran üçüncü
VICReg terimi) yoktu. Eklenince **eğitim ıraksaması 3/3 tohumda tamamen
ortadan kalktı** (kök neden: bilgisel çökme/gizli-uzay kayması). Ama
**doğruluk kazancı 3 tohumla doğrulanamadı** — tek tohumdaki (%32 EF
iyileşmesi gibi) çarpıcı sonuçlar üç tohumla tekrarlanınca dağıldı (EF
ortalamada berabere, EDV/ESV ortalamada KÖTÜ). Bu, projenin "tek tohuma
güvenme" hatasının ilk büyük ders çıkarma anı oldu.

**PCA ile durum sıkıştırması denendi, reddedildi.** LV basınç/hacim
eğrilerinin (200 boyut) etkin rankı ölçüldü: **3.2/200** — %98.9 varyans
21 boyutla (PCA6) korunabiliyor. Ama PCA6 EDV'yi %24 kötüleştirdi, daha
fazla bileşen (12, 24) daha da kötü, PCA+kovaryans **anti-sinerjik**
çıktı. **Karar: durum temsili 215 boyut olarak kalıyor** — fazlalık
gerçek ama PCA ile düzeltilemiyor.

**CO'nun sabit kalmasının kök nedeni bulundu.** Eğitim verisinde CO, 780
hastanın tamamında ortalama 5.094, std **0.004** (%0.08 varyasyon) —
komorbiditeye göre bile fark yok. İki ayrı CircAdapt mekanizması:

1. **PFC'nin hedef debisi (`q0`) hiç kişiselleştirilmiyordu** — her hasta
   vücut büyüklüğünden bağımsız aynı ~5.10 L/dk'ya kalibre ediliyordu.
   Düzeltme: `APPLY_BSA_Q0_FIX`, vücut yüzey alanına göre ölçekliyor.
2. **PFC ilaç penceresinde açık kalıyordu** — her karede debiyi hedefine
   geri çekip ilacın etkisini iptal ediyordu. Düzeltme:
   `DISABLE_PFC_DURING_DRUG`.

Pilot doğrulaması (300 trajectory, 51.8 dk): hastalar arası CO std
**178×**, zaman içi CO değişimi **17×**, CO-kilo korelasyonu −0.028→
**+0.956**. Model tarafında CO R² 0.12(anlamsız)→**0.987**. Gerçek
hastalarda beş kat az veriyle LVEDV 2.4 kat iyileşti.

**Bayraklar varsayılan KAPALI bırakıldı** (canlı modeller eski fizikle
eğitildi; bir kez bu tutarsızlık yaşanıp model "bozulmuş" gibi görünmüştü).

**25 Ağustos'un net bilançosu:** tek gerçek kazanç eğitim kararlılığı
(kovaryans terimi). Doğruluk tarafında hiçbir mimari değişiklik 3 tohumda
sağlam iyileşme üretmedi. Asıl kazanç **veride** — bir sonraki adım
mimari değil, tam veri yeniden üretimi.

### D.4 FAZ 0-1 — Doğrulama altyapısı (28-29 Ağustos)

Bir sonraki büyük adım (veri regenerasyonu) öncesi, sistematik bir
doğrulama/istatistik altyapısı kuruldu (`VALIDATION_LOG.md`).

**FAZ 0 — veri geçerliliği:**
- **0.1 İç-tutarlılık**: EF/CO'nun EDV/ESV/HR'den hesaplananla tutarlılığı
  — 0 ihlal, iki veri kümesinde.
- **0.2 Varyans alarmı**: eski veride CO %0.079 (UYARI, aylarca gizli
  kalan sorunu yakaladı), yeni fizik pilotunda %13.24 (geçti, doğru
  şekilde sessiz).
- **0.3 Fizyolojik aralık**: eşikler literatürden (PMC13254049 vd.); EF
  üst sınırı 75→80'e genişletildi (hiperdinamik dolaşımda gerçekten
  %75-80 olabiliyor).
- **0.4 Fizik-değişikliği regresyon testi**: iki mekanizmanın (BSA/q0,
  PFC-kapatma) tamamen ORTOGONAL olduğu tek kontrollü deneyde kanıtlandı
  (biri hastalar-arası std'yi 163× açıyor, diğeri zaman-içi değişimi 19×
  açıyor, birbirine dokunmuyorlar). Nabız dört varyantta da birebir aynı
  (fark +0.0000) — bayraklar iddia ettiklerini yapıyor, fazlasını değil.
- **0.5 Digoksin/dağılım-dışı genişletme**: doz aralığı (0.1,1.0)→
  (0.003,1.0) mg/kg, log-uniform, **hasta başına rastgele**. Bonus bulgu:
  eski kod her hastaya AYNI 2 dozu veriyordu — 1560 trajectory'nin
  tamamında yalnızca 2 farklı pik konsantrasyon vardı, model doz-yanıt
  şeklini hiç görmüyordu. **Açık uyarı**: aksiyon vektöründe ilaç kimliği
  yok — aynı konsantrasyonda esmolol ve digoksin çok farklı etki üretiyor
  (EC50 oranı ~900×) — kabul kriterini geçmek yeterli değil.

**FAZ 1 — istatistiksel altyapı:**
- **1.1 Eşleştirilmiş karşılaştırma modülü**: Wilcoxon + permütasyon testi
  + Cliff's delta + BCa bootstrap CI. **Benimseme eşiği koda sabitlendi:**
  `p<0.05 VE |Cliff's δ|≥0.33 VE 3/3 tohumda aynı yön`. İlk kullanımda,
  daha önce "v4 EF'de %32 iyileştirdi" diye raporlanan sonucun aslında
  p=0.052 ile eşiği geçemediği bulundu — modül var olma amacını ilk
  kullanımda kanıtladı.
- **1.2 Test setini büyütme**: `SPLIT_BOUNDARY_PATIENT_INDEX` 130→None.
  Val/test 26 trajectory'den **156**'ya (6×) büyüdü.
- **1.3 Gamma (varyans hedefi) deneyi**: hiçbiri istatistiksel olarak
  benimsenmedi ama eski (26 trajectory) test kümesiyle "karar
  verilemedi" — güç yetersizdi. Yan bulgu: **val kaybı model seçimi için
  yanıltıcı** (bir varyant val'de %21 önde ama rollout'ta geride).
- **1.4 Alpha taraması**: α=0.7 (mevcut) kalıyor; ama **erken pencerede
  α arttıkça hata monoton azalıyor** bulgusu, önceki raporda TERSİ
  kaydedilmiş bir "çürütülmüş fikri" düzeltti (eski ölçüm tek tohumluydu,
  farklı checkpoint'leri karşılaştırıyordu, R² kullanıyordu).
- **1.5 Deep ensemble + OOD göstergesi**: **kabul kriterini GEÇEMEDİ**.
  Dağılım içi/dışı anlaşmazlık oranı 1.01× — fark yok, %0 OOD yakalama.
  Kök neden: gösterge hastaya göre değişiyor, ilaca göre değişmiyor
  (goal_net konsantrasyon≈0'da tüm tohumlarda tutarlı küçük çıktı
  üretiyor — modeller HEMFIKIR YANLIŞ). Kırmızı ekstrapolasyon uyarısı
  ensemble ile DEĞİŞTİRİLEMEDİ; arayüzde "güvenilirlik onayı" olarak
  sunulması engellendi.

### D.5 FAZ 2 — Tam veri regenerasyonu (29 Ağustos gece)

**Gece koşumu:** 29 Ağustos 03:02-06:39, 7/7 aşama başarılı, **3.6 saat**
(tahmin 8.5 saatti — erken durdurma + 12 worker sayesinde hızlı).

**Veri:** 1560 trajectory, 178.7 dakika. FAZ 0 doğrulamaları: **12/12
GEÇTİ.**

| Ölçüm | Eski | Yeni |
|---|---|---|
| Farklı doz sayısı | 2 | **1541** (770×) |
| CO hastalar arası std | 0.0042 | **0.7429** (179×) |
| CO-kilo korelasyonu | −0.028 | **+0.957** |
| test/val satır | 442/442 | **2652/2652** (6×) |

**CO artık öğreniliyor:** R² ~0.12 → **0.9959**. Val kaybı 0.2304→
**0.0021** (100×). Rollout MAE: EF −%41, HR −%29, EDV −%62, ESV −%46
(eski vs yeni veri).

**FAZ 1.3/1.4 yeni veriyle tekrarlandı — artık NET karar.** Eski veride
"gamma=0.33 %25 daha iyi ama karar verilemedi" denen bulgu, 6 kat büyük
test kümesinde **gürültü olduğu** ortaya çıktı (farklar 0.006-0.025'e
düştü, yön tutarsız). FAZ 1.2'nin (test büyütme) değeri burada somutlaştı.

**7. aşama benchmark'ı geçersiz bulundu**: eski-fizik modeller yeni-fizik
referansla karşılaştırılmıştı (bilinen tutarsızlık hatasının tekrarı) —
düzeltildi.

**Güvenlik açığı bulundu:** düzeltilmiş benchmark'ta ilaç bazında
ayrıştırılınca, hata ilacın eğitim ilacından farmakolojik uzaklığıyla
monoton artıyor (dobutamin nabızda 7.4×, digoksin 14× kötü) — ve doz
aralığını genişletmek (0.5), var olan tek konsantrasyon-bazlı uyarıyı da
etkisiz hale getiriyordu (artık "dağılım içinde" görünüyorlardı).
`drug_coverage.py` yazıldı — farmakodinamik modelin kendisinden türetilen
bir kapsam ölçütü, eğitim ilacı dışındaki her ilaç için uyarı.

### D.6 FAZ 3 — Derin denetim ve "kök neden" krizi (29-30 Ağustos)

**Derin veri denetimi — veri doğru.** `deep_data_audit.py`: konsantrasyon
pikinde CO %93.1'inde düşüyor (doğru yön), trajectory-içi korelasyon
medyan −0.995, doz-yanıt monoton (log doz, ΔCO korelasyonu −0.724). 0
bozuk kayıt. **Sonuç: öğrenilecek sinyal gerçek, taban çizgiyi
geçememe veri sorunu değil.**

**Asıl zorluk bulundu:** trajectory-içi hareket, hastalar-arası
değişkenliğin yanında küçük (oran 0.015-0.099). Model mutlak değer tahmin
ediyor — seviye hatası hareketi boğuyor.

**Delta decoder denendi:** decoder baseline'dan farkı tahmin ediyor.
Hata yarı yarıya düştü (EF %43, EDV %55 iyileşme) ama **taban çizgi hâlâ
geçilemedi.** İstatistiksel karar: 3/3 tohumda değil → benimsenmedi (bu
karar sonradan hatalı çıkacak, bkz. D.7).

**KÖK NEDEN BULUNDU (görünüşte): "otoregresif çerçeve bu veri için
yanlış".** `compute_absolute_targets()` docstring'i: hedef **hafızasız
bir fonksiyon** — her kare (baseline, o anki konsantrasyon)'dan
belirleniyor, önceki adımın sonucu hiç okunmuyor. JEPA ise otoregresif —
16 adım kendi tahminini besliyor. Test: hiç rollout kurmadan, doğrudan
`(baseline+kovaryat+konsantrasyon)→fark` öğrenen basit bir MLP,
otoregresif JEPA'yı **2.3-12.1 kat** geçti (EF 4.1×, CO 6.0×, HR 12.1×).
**Sonuç: sorun kapasitede değil, mimaride** — bu, sonradan yanlış
çıkacak bir hüküm (bkz. D.7).

### D.7 30 Ağustos gecesi — kırılma noktası: okuma sorunuydu

D.6'daki (a)/(b) ikilemi ("doğrudan modele geç" ya da "veriye hafıza
koy") **ikisi de yanlış öncüle dayanıyordu.**

**Yapılanlar:**
1. Veriye gerçek hafıza kondu: etki-bölmesi gecikmesi (effect
   compartment, Sheiner ve ark. 1979) eklendi, kare aralığı 150s→10s.
   Yeni veri `transient_dataset_v3_lag`: 375.960 kare, hafıza %1.7→
   **%14.5**, 317 dakika, 12/12 doğrulama.
2. Dört mimari müdahale denendi (α'yı τ=40s'e göre yeniden hesaplama,
   duruma-bağımlı α, çok-adımlı latent hedef K=8, yinelemeli minGRU
   gizli durum) — hepsi ya reddedildi ya eşiği geçmedi.
3. İki veri kaldıracı denendi (kısmi-kazançlı PFC, çoklu doz) — ikisi de
   kapandı.

**Kök neden (bu sefer gerçek):** hiç yapılmayan tek teşhis — **öğretmen
zorlamalı çözme** (tahminci hiç kullanılmadan, gerçek durum kodlanıp geri
çözülerek). Sonuç, 240 adımlık **tam** rollout'la neredeyse aynı hatayı
verdi (EF %206 vs %202, CO %114 vs %129) — **rollout hatanın neredeyse
hiçbirini eklemiyordu.** Dört mimari müdahalenin hepsi yanlış bileşene
saldırıyordu.

Temsil aslında sağlamdı: baseline'a göre gerçek değişim ile çözülen
değişim arasındaki korelasyon **0.91-0.98**. Sorun hasta-başına **sabit
bir kayma** — mutlak okumada bu kayma sinyali boğuyordu.

**Çözüm (yeniden eğitim gerektirmedi):**

```
tahmin = gerçek_baseline + (decoder(emb_t) − decoder(emb_0))
```

Aynı ağırlıklar. **Benimseme eşiğini 5 alanın 5'inde de geçen ilk
değişiklik** (p=0.0001, Cliff's δ = −0.58…−0.72, 3/3 tohum). Canlıya
alındı.

**D.6'nın hükümlerine düzeltme:** (b) [veriye hafıza koymak] gerekli
değildi — koymadan da delta çözme kurtarırdı (ama yeni veri kendi
başına değerli kaldı, 14 kat örnek). (a)'daki "otoregresif çerçeve
yanlış" hükmü fazla genişti — doğru hüküm "okuma yanlıştı", düzeltilince
otoregresif JEPA 5 alanın 4'ünde persistence'ı geçiyor. Doğrudan model
hâlâ 2-6 kat önde ama bu öğretmen-zorlamalı sınırda bile duruyor — kalan
fark tahminciden değil **temsilden** (215→64 sıkıştırma).

**Ders (projenin en önemli metodolojik kazanımlarından biri): mimariyi
suçlamadan önce okuma yolunu izole et.**

### D.8 JEPA v4 (D-JEPA) — 5/5 alanda persistence'ı geçen ilk model

D.7'nin devamında (Faz 4-5, 30-31 Ağustos, `JEPA_SYSTEM_REPORT.md` §18):

**Gömülü-uzayı SNR ölçütü** (`faz6_embedding_snr.py`) — tahminciyi
decoder maskesi olmadan ölçüyor: `sinyal=|emb_gerçek_t−emb_gerçek_0|`,
`gürültü=|emb_tahmin_t−emb_gerçek_t|`. Dört mimari yapılandırmada da SNR
1.09-1.24 — **ilaca bağlı hareket, gömülünün dinamik aralığının yalnızca
%2.4'ü.**

**D-JEPA (fark-gömülü) mimarisi:** çalışma temsili `z_t = enc(s_t) −
enc(s_0)` (z_0=0), regülarizasyonlar doğrudan hareketi düzenliyor
(hasta yayılımını değil). 3 tohum, 240 adım, persistence'ın yüzdesi:

| Alan | Sonradan-delta | **D-JEPA** |
|---|---|---|
| EF | %41 | **%36** |
| CO | %55 | **%47** |
| Nabız | %24 | **%10** |
| EDV | %139 | **%87** (ilk kez eşiğin altında) |
| ESV | %85 | **%83** |

Mekanizma doğrulandı: gömülü-uzayı sinyali 0.19→0.92 (5×) büyüdü.

**Kalan fark bilgiden değil mimariden.** Doğrudan modele JEPA'nın
gördüğü TÜM bilgiyi (215 boyut, P-V eğrileri dahil) verildi — doğrudan
model yalnızca **17 sayıyla** EF/CO/EDV/ESV'de D-JEPA'yı yeniyor. Yan
sonuç: P-V eğrilerinin katkısı EF/CO/nabızda ihmal edilebilir (%1.4-3.3),
yalnızca EDV (%11.0) ve ESV (%7.2) için anlamlı — bu üç alan için projenin
en büyük dağıtım riski (gerçek hastanede P-V eğrisi yok) küçüldü.

**JEPA v4'ün deltası hastadan bağımsız — yapısal tavan bulundu.** Fark
uzayında çapa sıfırlandığı için `goal_net` yalnızca konsantrasyonu
görüyor — aynı dozu alan iki hasta aynı deltayı alıyor. Deltanın
hastaya-bağlı payı: Nabız %0.1, EF %12.1, CO %26.9, EDV %48.1, **ESV
%56.6**. (Bu bulgu, 8 Eylül'deki v5 araştırmasının doğrudan çıkış
noktası — bkz. D.10.)

**Eğitim varyansı — eşiğin asıl takıldığı yer.** D-JEPA'nın altı tohumunda
da en iyi epoch **1**, val_loss 0.0018-0.0030 arası saçılıyor. lr=1e-5
(kullanılan) → 3e-6: val_loss **5.6 kat** daha düşük (ama rollout hiç
uygulanmadı, ölçülmüş fakat kullanılmamış bir bulgu).

**Sonuç:** JEPA v4 (`models/jepa21`), α=0.221 (τ=40s'ten hesaplanmış),
lr=1e-5, tam yeni fizik + 10s kare aralığı ile eğitildi, canlıda
varsayılan model oldu — hız: CircAdapt 49.75sn / JEPA 0.50sn (**98.7×**
hızlanma).

### D.9 JEPA v5 — çift akışlı (dual-stream) encoder, ilk sürüm (3 Eylül)

**Fikir:** `Encoder`'ın TEK MLP'si, 14 boyutluk hasta kovaryatını 200+
boyutluk P-V eğrisiyle AYNI ilk katmanda karıştırıyor. `DualStreamEncoder`
ikisini AYRI küçük MLP'lerden geçirip tek katmanla birleştiriyor.
Predictor/decoder v3 ile birebir aynı — tek değişken izole.

**Eğitim notu:** v3'ün varsayılan tarifiyle (kovaryans KAPALI) 3
tohumun 3'ünde epoch 2'de ıraksadı. Kovaryans terimini (0.04) açmak
çözdü.

**Eski fizikte sonuç** (26 test trajectory, `transient_dataset_large`):

| Alan | v3 (+kovaryans) | v5 (dual-stream, +kovaryans) |
|---|---|---|
| EF | 0.2161±0.1173 | **0.2019±0.0645** (%6.6 iyi) |
| HR | 0.4088±0.0962 | **0.3178±0.0644** (%22.3 iyi) |
| ESV | 0.4779±0.1117 | **0.4366±0.1093** (%8.6 iyi) |

5'in 3'ünde açık kazanç, 2'sinde eşitlik, hiçbir alanda gerileme yok.

**Aynı gün — CO/LVESV fiziği eklendi.** v5, `transient_dataset_v2_newphys`
verisiyle (BSA/q0 fix + PFC kapatma, ama 40s gecikme YOK, hâlâ 150s kare)
yeniden eğitildi (156 test trajectory):

| Alan | v3 (yeni fizik) | v5 (yeni fizik, dual-stream) |
|---|---|---|
| EF | 0.0485±0.0038 | **0.0436±0.0019** (%10.1 iyi) |
| CO | 0.0138±0.0021 | **0.0134±0.0011** (%2.9 iyi) |
| EDV | 0.1590±0.0153 | **0.1474±0.0093** (%7.3 iyi) |
| ESV | 0.1075±0.0061 | **0.0945±0.0091** (%12.1 iyi) |

Bu, `dynamics_jepa4_dual_stream_newphys_seed0` — Streamlit'te v5 olarak
canlıya alındı. **Fizik-referans karmaşası uç noktaya çıktı:** artık
uygulamada ÜÇ AYRI CircAdapt referans rejimi var (v1/v2/v3 paylaşılan
eski fizik; v5 kısmi-yeni fizik kendi referansıyla; JEPA v4 tam-yeni
fizik+10s kare kendi referansıyla) — hiçbiri birbiriyle paylaşılamaz,
her dispatch noktasında doğru bayrak kombinasyonu geçilmeli.

⚠️ **İsim çakışması:** projede daha önce ayrı bir "v4" denemesi vardı
(`dynamics_jepa4_cov0.04_seed0` — v3+kovaryans, tek-akışlı) ama Streamlit'e
hiç eklenmemişti. Yeni çift-akışlı model de o an "v4" etiketliydi; 4
Eylül'de kullanıcı isteğiyle görünen isimler yeniden numaralandırıldı
(JEPA 2.0/3.0/2.1/4.0 → v2/v3/v4/v5, v1 aynı kaldı; iç kod/klasör adları
eski numarayı korudu).

**7 Eylül — v5'i JEPA v4'ün TAM rejimine taşıma denendi:** (v3_lag +
fark-gömülü + lr=1e-5 + α=0.221), v3-temel-çizgiye göre KARIŞIK sonuç:
EF +2.2%, ESV +2.7% ama **HR −%50.1**, EDV −3.0%, CO −1.4%. Net kazanç
yok, canlıya eklenmedi.

**7 Eylül — `goal_net`'e kovaryat verme (toplamsal/concat biçim)
denendi**, gerçek rejimde: toy veride (transient_dataset_large, mutlak
gömülü) EF/EDV/ESV'de +%30-50 dev kazanç vermişti — **gerçek rejimde
TERSİNE DÖNDÜ**: EF −%37.3, **HR −%226.1** (3 kat kötü!), EDV −%26.4.
Bu iki sonuç, DEVIR_RAPORU'na "iki çürütülen fikir" olarak kaydedildi —
ve 8 Eylül'de (D.10) her ikisinin de KÖK NEDENİ bulunup ilki matematiksel
olarak kanıtlandı, ikincisi ise biçim değiştirilerek TERSİNE ÇEVRİLDİ.

### D.10 8 Eylül — v5'in gerçek rejimde çürütülmesi ve yeni bulgular

Bu bölüm, bugünkü (8 Eylül) gecelik araştırma oturumunun tam kaydı —
ayrıntılı teknik döküm `V5_GELISTIRME_RAPORU.md`'de, görsel özet
https://claude.ai/code/artifact/102c3f7b-0d6a-4f04-9046-2a15997b89bf.
Kullanıcı isteği: v5'i geliştirmek için araştırma yap, fikir üret, 7
saatlik yeni veri üret.

#### D.10.1 Sızıntı denetimi (önce yapıldı, sonuçların geçerliliğinin ön koşulu)

`faz18_leakage_audit.py` — 6 kontrol, canlı JEPA v4 (`models/jepa21`)
üzerinde: hasta-düzeyi bölünme temiz (952/952 karışık değil), norm_stats
yalnızca train'den (fark 0.000e+00), aksiyon saf PK'den birebir üretiliyor
(bağıl fark 9.7e-08 — CircAdapt çıktısı değil), ve **asıl kanıt**: test
trajectory'lerinin t>0'daki TÜM CircAdapt çıktıları (8640 alan) rastgele
gürültüyle değiştirildi, rollout yeniden koşuldu, **tahminler bit
düzeyinde birebir aynı çıktı** — model o sayıları okumuyor. **Sızıntı
YOK**, dört kontrolün dördü de geçti.

İki ek "kapasite bulgusu" (sızıntı değil, tasarım gerçeği): (5) taban/hasta
bilgisi tahmin edilen değişimi etkilemiyor — D-JEPA'nın `z_0=0, z_base=0`
tasarımı gereği rollout yalnızca aksiyonun fonksiyonu; (6) **aynı doz
eğrisi verilen farklı hastalar birebir aynı tahmini alıyor** — model
hasta bilgisini yapısal olarak kullanamıyor (D.8'in "yapısal tavan"
bulgusunun bağımsız üçüncü kanıtı).

#### D.10.2 Kök neden — v5'in hasta akışı fark-gömülü rejimde matematiksel olarak ölü

`DualStreamEncoder.fusion` doğrusal (`nn.Linear`). Fark-gömülü temsilde
(`z_t = enc(s_t)−enc(s_0)`) ve kovaryatlar trajectory boyunca sabit
olduğu için hasta terimi **tam olarak sadeleşiyor**:

```
z_t = W_traj·(traj_enc(x_t)−traj_enc(x_0)) + W_hasta·(patient_enc(c)−patient_enc(c)) + (b−b)
    = W_traj·(traj_enc(x_t)−traj_enc(x_0))     ← hasta terimi TAM SIFIR
```

Ölçüm (`faz15b_dual_stream_kanit.py`, eğitilmiş
`dynamics_jepa4_dual_stream_v3lag_seed0`): `patient_encoder` ağırlıkları
tamamen bozulduğunda mutlak gömülü **1.30e+04** değişiyor, fark gömülüsü
yalnızca **1.09e-03** (float32 gürültüsü). Bu, D.9'daki karışık sonucun
sebebini kesin olarak açıklıyor — v5 v2newphys'te kazanmıştı çünkü orada
`delta_embedding=false`, tam-parite rejiminde kaybetti çünkü orada
`delta_embedding=true`.

#### D.10.3 Kahin ölçümleri — hasta bilgisi ne kadar değerli, nasıl verilmeli

Eğitim yapmadan doğrudan veriden (`faz16` ailesi scriptleri):

**Kovaryatların doza ek katkısı (R²), v3_lag ve yeni v5 verisinde
bağımsız doğrulandı:**

| Alan | v3_lag | v5 (tam, 2854 traj) |
|---|---|---|
| EF | +0.016 | +0.037 |
| CO | +0.032 | +0.074 |
| Nabız | −0.002 | −0.004 |
| **EDV** | **+0.192** | **+0.193** |
| **ESV** | **+0.138** | **+0.165** |

Sıralama D.8'deki "delta'nın hastaya bağlı payı" tablosuyla **birebir
ters** modelin zayıflığıyla örtüşüyor: model en kötü olduğu iki alanda
(EDV/ESV) hasta bilgisinin en çok işe yaradığı yerde zayıf.

**Model sınıfının tavanı** (`faz16c`, "yalnızca aksiyona bakan herhangi
bir modelin" erişebileceği en iyi sonuç, log dozun 3. derece polinomuyla):
JEPA v4 dört alanda (EF/CO/EDV/ESV) kendi sınıfının tavanının
**%105-110'unda** — daha fazla eğitim değil mimari değişikliği gerekiyor.
(İlk hesap yöntemsel olarak GEÇERSİZDİ — JEPA'dan daha zayıf bir model
sınıfıyla kıyaslanmıştı, kendi kendine düzeltildi.)

**Kritik ayrım — biçim her şey** (`faz16e`, iki bağımsız veri kümesinde):

| Alan | Toplamsal (v3_lag) | Toplamsal (v5) | Çarpımsal (v3_lag) | Çarpımsal (v5) |
|---|---|---|---|---|
| EF | +4.5% | −3.5% | **−17.8%** | **−9.0%** |
| CO | +20.4% | +5.9% | **−32.9%** | **−38.2%** |
| **EDV** | +10.1% | −1.6% | **−46.3%** | **−50.0%** |
| **ESV** | +2.5% | −2.3% | **−47.0%** | **−56.1%** |
| Nabız | +0.8% | +0.1% | +200.5% | +207.1% |

**Toplamsal biçim** (hastaya bağlı bir kayma — D.9'daki 7 Eylül
başarısızlığının biçimi) kötüleştiriyor. **Çarpımsal biçim** (hastaya
bağlı bir kazanç) EDV'de −%50, ESV'de −%56'ya kadar kazandırıyor. 7
Eylül'ün "kovaryat işe yaramıyor" sonucu **yanlış biçimde verilmiş**
imiş.

#### D.10.4 2×2 ablasyon — gerçek ağda sınama

`FiLMDualStreamEncoder` + `PatientGoalPredictor` (`model_v5.py`, hepsi
ilklendirmede mevcut mimariye birebir denk — güvenli ilklendirme).
4 varyant (A=temel, B=yalnız çarpımsal kazanç, C=yalnız FiLM encoder,
D=ikisi) × 3 tohum, v3_lag, JEPA v4'ün tam rejimi.

Temel çizgi yeniden üretildi (yayımlanana göre ≤%2.5 fark, nabız hariç —
nabzın tohum-varyansı CO'nunkinden **180×** büyük).

| Varyant | EF | CO | EDV | ESV |
|---|---|---|---|---|
| **B** (yalnız kazanç) | **−11.1%** 3/3 | −5.3% 3/3 | +0.5% | −3.4% |
| **D** (kazanç+FiLM) | +1.7% | −5.9% 3/3 | −0.7% | −3.1% 3/3 |
| **C** (yalnız FiLM) | +0.2% | −2.3% 3/3 | +2.6% | **+3.6% KÖTÜLEŞME** |

**Sıralama B>D>A>C.** FiLM encoder kazancın faydasını yok ediyor (B'nin
EF −%11.1'i D'de +%1.7'ye düşüyor); C tek başına ablasyondaki tek
kötüleşme verdisini alıyor. **Sonuç: dual-stream encoder fikri (v5'in
orijinal önerisi) hem toplamsal hem çarpımsal biçimde reddedildi.**
İleriye taşınacak tek bileşen `PatientGoalPredictor` (tahmin tarafı,
encoder'la ilgisi yok).

**Ama hiçbir varyant benimseme eşiğini geçmedi** — en iyisi B'de bile
0/4 karar alanı (EF/CO'da p çok küçük ama Cliff's δ 0.020/0.035, eşik
0.33). Tanı (`faz21_hasta_farklilasmasi.py`, tüm hastalara aynı doz
verilip tahmin yayılımı ölçülerek): D modelinin kapasitesinin **%74'ü**
kovaryat katkısı sıfır olan nabza, yalnızca **%8'i** en değerli alan
olan EDV'ye gidiyor — mekanizma çalışıyor (`gain_net` ağırlıkları
sıfırdan gerçekten uzaklaşmış) ama yanlış yere harcanıyor.

Ek olarak: B'nin kazancı **yeniden dağıtımcı**, tekdüze değil — EF'te
kolay vakalar %82 kötüleşirken zor vakalar %25 iyileşiyor (yüzdelik
dağılımı), bu yüzden ortalama iyileşse de Cliff's δ≈0 çıkıyor.

#### D.10.5 Çürütülen iki yeni fikir (eğitim harcanmadan)

- **"Aksiyonu log ölçekle"**: girdi çarpıklığı gerçek (skew 3.05) ama
  zararsız — esmolol EC50'si (C.2'de kalibre edilen 0.737 mg/L) eğitim
  konsantrasyonlarının medyanının ~120 katı, yani Emax eğrisi neredeyse
  doğrusal rejimde. Kahin: doğrusal taban her alanda log tabanına eşit
  ya da daha iyi (nabızda 100 kat).
- **"α'yı vektör yap"**: beş alanın beşi de bağımsız arama sonunda
  τ=40s'ye yakınsadı, paylaşılan α'nın maliyeti **%0.00**. Sebep: üreteç
  etki gecikmesini tek bir skaler duruma tek bir τ ile uyguluyor. Bonus:
  bu arama, α=0.221'in D.8'de τ=40s'ten hesaplanan değeri bağımsız olarak
  doğruladı.

#### D.10.6 Yeni veri üretimi

`data/transient_dataset_v5`: 1100 hasta hedefi × 3 doz (v3_lag: 780×2),
**2854 trajectory, 952 hasta, 687.814 satır, 7.01 saat, 0 kesilme,
12/12 doğrulama**. Fizik/kare aralığı v3_lag ile birebir aynı; üretim
yolunun v3_lag'i birebir yeniden ürettiği (bağıl fark ≤6e-08) üretime
başlamadan önce kanıtlandı. Seed kasıtlı aynı — ilk 780 hasta v3_lag ile
aynı kişiler, eşleştirilmiş kıyas mümkün. Kahin bulguları bu yeni veride
**güçlenerek** doğrulandı (§D.10.3).

---

## Bölüm E — Metodolojik Dersler (tüm projeden damıtılmış)

Bu proje boyunca tekrar tekrar öğrenilen ve koda/kurallara gömülen
dersler:

1. **CircAdapt parametrelerini asla tahmin etme** — dört ayrı sessiz hata
   (Bölüm A.3) bu kuralı doğurdu. Önce `print(model['Bileşen'])`, sonra
   izole betikle doğrula.
2. **Hiçbir mimari/hiperparametre değişikliği 3-tohum doğrulaması olmadan
   "kazandı" sayılmaz.** v4/kovaryans (25 Ağustos) tam bu hatayı yaptı ve
   geri alınmak zorunda kaldı.
3. **Benimseme eşiği tohum-başına uygulanır**: p<0.05 VE |Cliff's δ|≥0.33
   VE tüm tohumlarda aynı yön. Ortalama etki büyük olsa bile en zayıf
   tohum eşiği geçmezse kabul edilmiyor. D-JEPA'nın nabız/EDV'de 6/6
   tohumda daha iyi olup eşiği geçememesi — dürüst ve bilinçli bir sonuç.
4. **val_loss, rollout doğruluğuyla TERS korele olabilir** — iki bağımsız
   mimaride doğrulandı. Model seçimi val_loss'a değil rollout metriğine
   bakmalı.
5. **Mimariyi suçlamadan önce okuma yolunu izole et** — D.6→D.7 geçişi
   projenin en pahalı dersi: bir hafta "otoregresif çerçeve yanlış"
   sanılan sorun aslında mutlak-değer okumaydı.
6. **Test kümesi küçükse "karar verilemez" demek, "reddedildi" demekten
   farklıdır** — FAZ 1.3 (gamma), küçük test kümesiyle karar veremedi,
   büyük kümeyle net "hayır" çıktı. İkisini karıştırmak yanlış kararlara
   yol açar.
7. **Fizik bayrakları modelle eşleşmeli** — global bayrak yerine çağrı
   parametresi; global çevirmek eski modelleri sessizce bozar (bir kez
   yaşandı).
8. **Sentetik/toy veride doğrulanan bir fikri gerçek rejimde
   doğrulamadan benimseme** — covariate-goal_net toy veride +%30-50
   kazandırıp gerçek rejimde nabızda −%226'ya döndü (7 Eylül). Ama bunun
   tersi de geçerli: **çürütülmüş bir fikrin BİÇİMİNİ değiştirip yeniden
   sınamak** (toplamsal→çarpımsal) tam tersi sonucu verebilir (8 Eylül).
9. **"Çürütülmüş" olarak kaydedilen bir bulgu da yanlış olabilir** — α'nın
   erken pencere etkisi bir kez ters kaydedilmiş, FAZ 1.4'te düzeltildi.
10. **`git add -A` kullanma** — bir kez 258 MB'lık dataset dahil 1017
    dosyayı commit'e soktu, depo 401 MB'a şişti.
11. **Sızıntı denetimi, sonuçların geçerliliğinin ön koşuludur** —
    özellikle t>0 çıktılarının test girdisine karışmadığını doğrudan
    kanıtlamak (girdiyi bozup tahminin değişmediğini göstermek), "kodu
    okudum iyi görünüyor" düzeyinde bir güvenceden çok daha güçlü.
12. **Kendi kahin/tavan hesabını da doğrula** — 8 Eylül'de ilk "model
    sınıfı tavanı" hesabı, JEPA'dan daha zayıf bir model sınıfıyla
    kıyaslandığı için geçersiz çıktı (nabızda tavan gerçek modelin 7
    katı kötüydü) — kendi kendine düzeltildi, ders JEPA_SYSTEM_REPORT
    §18.6'daki "iki farklı paydayı karşılaştırma" hatasının tekrarıydı.

---

## Bölüm F — Şu Anki Durum ve Açık Sorular

### F.1 Canlıdaki modeller (Streamlit)

| Arayüz adı | Model dizini | Veri | Fizik |
|---|---|---|---|
| **JEPA v4** (varsayılan) | `models/jepa21` | `transient_dataset_v3_lag` | tam yeni (BSA/q0+PFC+40s gecikme, 10s kare) |
| JEPA v5 (dual-stream, deneysel) | `dynamics_jepa4_dual_stream_newphys_seed0` | `transient_dataset_v2_newphys` | kısmi yeni (BSA/q0+PFC, gecikme yok, 150s kare) |
| JEPA v3 | `dynamics_jepa3_goal_joint_seed0` | `transient_dataset_large` | eski |
| JEPA v2 | `dynamics_jepa2_joint_seed0` | `transient_dataset_large` | eski |
| Hibrit (v1) | iki alt model | `transient_dataset_large` | eski |

Üç ayrı, birbirine paylaşılamaz CircAdapt referans rejimi var — her
dispatch noktasında model↔fizik eşleşmesine dikkat gerekiyor.

### F.2 Açık, henüz yapılmamış işler (önceliklendirilmiş, tüm belgelerden derlenmiş)

1. **`PatientGoalPredictor`'ı yeni v5 verisinde eğit** — asıl karar bu
   koşumda verilmeli (8 Eylül'ün sıradaki adımı).
2. **`--gain-lr-mult` ile tahsis sorununu düzelt** — kazanç ağının
   nabza değil EDV/ESV'ye odaklanması için.
3. **Öğrenme oranı 1e-5→3e-6** — D.8'de ölçülmüş (val_loss 5.6× iyi),
   hiç uygulanmamış.
4. **Aksiyon vektörüne ilaç kimliği ekleme**
   (`[konsantrasyon, ec50, emax_hr, emax_sbp]`) — FAZ 0.5/2.8'de
   ölçülmüş en yüksek öncelikli açık iş (dobutamin/digoksin hataları
   7-14×), `ACTION_DIM` 1→4, tüm checkpoint'leri geçersiz kılar.
5. **`run_reference_trace()`'a infüzyon-PK modelini ekleme** —
   dobutamin/nitroprussid için Dünya Modelini Gözlemle sayfası hâlâ eski
   bolus eğrisi gösteriyor.
6. **1./2. derece AV blok ve Wenckebach periyodikliği** — bilinçli olarak
   kapsam dışı bırakılmış.
7. **Etkin rank hâlâ düşük** (19.6/64, kovaryanstan sonra) — PCA
   denendi işe yaramadı, başka bir çözüm aranmadı.
8. **PD kalibrasyonu** (emax/ec50 çoğu ilaçta hâlâ temsili) — projenin
   en büyük tek kalibrasyon boşluğu, gerçek bir klinik araştırma
   aracına dönüşmek için en önemli iş.

### F.3 Ortam notları

CircAdapt macOS'ta çalışmıyor (yalnızca Windows/Linux wheel) — Docker
`--platform linux/amd64` gerekiyor. Veri GitHub Release'de (git'te değil,
100 MB sınırı). Bu oturumdaki (8 Eylül) 35 dosya değişikliği henüz git'e
commit edilmedi (son commit 1 Eylül).

---

## Ek — Çürütülen Fikirler, Tam Liste

Tüm belgelerden derlenmiş, kronolojik:

| # | Fikir | Ne zaman | Sonuç |
|---|---|---|---|
| 1 | Cebirsel decoder (EF/CO'yu EDV/ESV/HR'den formülle türet) | Ağustos ortası | CO R² −38..−94'e çöktü (eski fizikle; yeni fizikle tekrar denenmeye değer, henüz denenmedi) |
| 2 | Hız-farkındalıklı goal_net | Ağustos ortası | Erken pencere kötüleşti, eğitim ıraksadı |
| 3 | Sınırlı (tanh) delta | Ağustos ortası | Ölçülebilir fayda yok |
| 4 | "α düşürülünce erken pencere iyileşir" | Ağustos ortası → FAZ 1.4'te düzeltildi | TAM TERSİ doğruydu — bu, "çürütülmüş" bir kaydın kendisi hatalıydı |
| 5 | Gerçek hastaların dağılım dışı olduğu | Ağustos ortası | Çürütüldü, hiçbir hastada \|z\|>2 yok |
| 6 | Iraksamanın gradyan kırpma/lr ile çözülemezliği | 25 Ağustos | Kısmen — kovaryans terimi çözdü |
| 7 | hidden_dim 128→256 | Ağustos ortası | Marjinal kötüleşme, tohumlar arası std 2-4× büyüdü |
| 8 | finetune_rollout (çok adımlı ince ayar) | Ağustos ortası | 1560-veride faydasız/hafif zararlı |
| 9 | Exposure bias'ın sorun olduğu | Ağustos ortası | Ölçüldü: rollout kayması 1.00× — sorun değil |
| 10 | L2 ↔ varyans çelişkisi | 25 Ağustos | Çürütüldü, L2=1e-3 en iyi |
| 11-12 | PCA (6/12/24 bileşen), PCA+kovaryans | 25 Ağustos | Anti-sinerjik, v4'ten kötü, benimsenmedi |
| 13 | Varyans hedefi (gamma) 0.33 | FAZ 1.3 (28 Ağustos) → FAZ 2.5'te (29 Ağustos) tekrarlandı | Küçük veride "karar verilemedi", büyük veride NET reddedildi (gürültüymüş) |
| 14 | Varyans teriminin kaldırılabileceği | FAZ 1.3 | Reddedildi — embedding 25× büyüyor, rollout kötüleşiyor |
| 15 | Val kaybının model seçimi için yeterli olduğu | FAZ 1.3, D.8 | Çürütüldü — iki bağımsız mimaride ters korelasyon |
| 16 | α=0.5'in α=0.7'den iyi olabileceği | FAZ 1.4 | Reddedildi — yön tutarsız |
| 17 | Deep ensemble anlaşmazlığının OOD sinyali vereceği | FAZ 1.5 | GEÇMEDİ — %0 yakalama oranı |
| 18 | İnce örnekleme tek başına hafıza yaratır | 30 Ağustos | dt=1sn'de bile hafıza %0.4 |
| 19 | PFC'yi (barorefleks) açmak hafıza yaratır | 30 Ağustos | CO hareketinin %92'si kayboluyor |
| 20 | Kısmi kazançlı PFC | 30 Ağustos | Hiçbir parametre ayarı işe yaramadı |
| 21 | Çoklu doz hafızanın kapsamını büyütür | 30 Ağustos | Kapsam büyür ama mutlak artık düşer |
| 22 | C0: duruma bağımlı α | 30 Ağustos | Reddedildi — öğrenilen α çöktü |
| 23 | C: çok adımlı latent hedef (K=8) | 30 Ağustos | Eşiği geçmiyor |
| 24 | B′: yinelemeli minGRU gizli durum | 30 Ağustos | Daha kötü |
| 25 | "Otoregresif çerçeve bu veri için yanlış" | 29-30 Ağustos → 30 Ağustos gecesi düzeltildi | Hüküm fazla genişti — asıl sorun okumaydı |
| 26 | `--val-rollout-k` (16 adımlı checkpoint seçimi) | 30-31 Ağustos | Daha kötü seçtiriyor |
| 27 | Decoder'ı delta hedefte eğitmek | 30-31 Ağustos | Sonradan çıkarmadan 2-3 kat kötü |
| 28 | D-JEPA için lr=1e-6 | 31 Ağustos | val_loss iyi ama rollout beş alanda kötü |
| 29 | Doğrusal sonda decoder | 31 Ağustos | Rollout gömülülerinde çöküyor |
| 30 | v5/dual-stream'i tam rejime taşımak (toplamsal döneme kadar) | 7 Eylül → 8 Eylül'de kök nedeni bulundu | Karışık; 8 Eylül'de kanıtlandı: fark-gömülüde hasta akışı matematiksel olarak ölü |
| 31 | `goal_net`'e kovaryat verme, toplamsal (concat) biçim | 7 Eylül → 8 Eylül'de düzeltildi | Gerçek rejimde felaket (HR −%226); 8 Eylül: yalnızca BİÇİM sorunuydu, çarpımsal biçim tersini veriyor |
| 32 | Aksiyonu logaritmik ölçekle | 8 Eylül | Çürütüldü — EC50 kalibrasyonu (C.2) yüzünden yanıt zaten doğrusal rejimde |
| 33 | α'yı vektör yap (boyut başına zaman sabiti) | 8 Eylül | Çürütüldü — üreteçte fiziksel olarak tek zaman sabiti var |
| 34 | `FiLMDualStreamEncoder` (çarpımsal encoder modülasyonu) | 8 Eylül | Reddedildi — ablasyondaki tek "kötüleşme", kazanç bileşeninin faydasını yok ediyor |

---

## Ek — Dosya ve Script Haritası

### Ana belgeler

| Dosya | İçerik |
|---|---|
| `README.md` | Kullanıcıya dönük tam teknik referans (17 bölüm) |
| `CALIBRATION_REPORT.md` | Parametre kaynak durumu, klinik doğrulama |
| `JEPA_SYSTEM_REPORT.md` | JEPA'nın A'dan Z'ye tam sistemi (18 bölüm, ~1500 satır) |
| `VALIDATION_LOG.md` | FAZ 0-3 doğrulama günlüğü, 30 Ağustos kırılma noktası |
| `YENI_FIZIGE_GECIS.md` | Canlıya fizik geçişi kontrol listesi (henüz uygulanmadı) |
| `N_DRUG_AUDIT.md`, `RESEARCH_N_DRUG.md`, `N_DRUG_REPORT.md` | N-ilaç genellemesi: denetim, literatür/ADR, nihai rapor |
| `DEVIR_RAPORU.md` | Oturumlar-arası devir belgesi (29 Ağustos-8 Eylül) |
| `V5_GELISTIRME_RAPORU.md` | 8 Eylül v5 araştırmasının tam teknik dökümü |
| `MACOS_SETUP.md` | macOS kurulum, CircAdapt kısıtı, Docker akışı |
| `PROJE_TARIHCESI.md` | **Bu belge** — baştan sona tam kronoloji |

### Çekirdek kod (`src/worldmodel/`)

`pk.py` (farmakokinetik), `pd.py` (farmakodinamik), `simulation.py`
(Monte Carlo, doz önerisi), `clinical_metrics.py` (EF/CO), `patient.py`,
`report.py` (PDF), `evaluation/paired_stats.py` (istatistiksel
karşılaştırma), `evaluation/drug_coverage.py` (kapsam ölçütü),
`data_validation.py` (FAZ 0 kontrolleri).

`learned_dynamics/`: `model.py` (Encoder/DualStreamEncoder/Predictor/
Decoder), `model_v5.py` (FiLMDualStreamEncoder/PatientGoalPredictor, 8
Eylül), `state_repr.py`, `transient_dataset.py`, `train_jepa*.py`
(v1-v4 eğitim modülleri), `rollout_evaluate.py`.

### Kök seviye entegrasyon

`integrate_drug_with_circadapt.py`, `transient_integration.py`,
`streamlit_app.py`, `app.py` (CLI).

### Araştırma script'leri (`scripts/`, ~90 dosya)

Kalıcı: `real_patient_benchmark.py`, `jepa_architecture_audit.py`,
`generate_transient_dataset.py`, `veri_indir.sh`. Faz numaralı deney
script'leri (`faz0`..`faz21`) — her biri belirli bir soruyu izole
sınamak için yazıldı, çoğu bu belgede kaynak gösterildi. 8 Eylül
oturumunun eklediği yeni script'ler: `faz15b_dual_stream_kanit.py`,
`faz16*.py` (a-e, kahin analizleri), `faz17_patient_conditioned_
ablation.py` + `faz17_analiz.py`, `faz18_leakage_audit.py`,
`faz19_log_action_scaling.py` (çürütüldü), `faz20_alpha_zaman_
sabiti.py` (çürütüldü), `faz21_hasta_farklilasmasi.py`,
`generate_v5_dataset.py`, `verify_v5_matches_v3lag.py`.

### Git tarihçesi

81 commit, 22 Temmuz 2026 (`baae18b`, ilk commit) — 1 Eylül 2026
(`47e4a75`, son commit). 8 Eylül'ün çalışması (35 dosya değişikliği)
henüz commit edilmedi. Ana dönüm noktaları: `927f7cf` (N-ilaç
genellemesi tamamlandı, 31 Temmuz), `7d94432` (JEPA 3.0), `9b2d60f`
(val_loss/rollout ters korelasyonu bulgusu), `88e1c19` (D-JEPA), `c3eb440`
(JEPA v4/2.1 canlıya alındı), `47e4a75` (DEVIR_RAPORU.md).
