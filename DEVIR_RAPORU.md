# Devir raporu — 29-31 Ağustos 2026 oturumu

**Bu belge bir sonraki Claude oturumu için yazıldı.** Amaç: aynı ölçümleri
tekrar yapmanı, aynı çürütülmüş fikirleri yeniden denemeni ve aynı tuzaklara
düşmeni önlemek.

Buradaki her sayı **ölçülmüştür**. Tahmin ya da hatırlama değil.

> **EK — 3 Eylül 2026 oturumu:** dual-stream encoder (v5, o zamanki adıyla
> "v4") eklendi ve ölçüldü. Bkz. §1 tablosundaki 5. satır, §2.6, §4.7 ve
> §6'nın sonundaki not. Bu ek, orijinal (29-31 Ağustos) raporun geri
> kalanını DEĞİŞTİRMİYOR — üstüne ekleniyor.
>
> **EK 2 — 4 Eylül 2026:** kullanıcı isteğiyle JEPA sürüm adları yeniden
> numaralandırıldı: JEPA 2.0/3.0/2.1/4.0 → JEPA v2/v3/v4/v5 (v1 aynı
> kaldı). Bu raporun geri kalanında bu YENİ adlar kullanılıyor; "eski adı"
> notları ilk geçtiği yerde eklendi. İç değişken/klasör adları (örn.
> `models/jepa21`, `"v4_dual_stream"`) ESKİ numarayla kaldı.

---

## 1. Sistemin şu anki hâli

### Canlıdaki beş model

| Arayüz adı | Model dizini | Eğitim verisi | Fizik |
|---|---|---|---|
| **JEPA v4** (eski adı JEPA 2.1, varsayılan) | `models/jepa21` | `transient_dataset_v3_lag` | **yeni** |
| JEPA v3 (eski adı JEPA 3.0) | `models/dynamics_jepa3_goal_joint_seed0` | `transient_dataset_large` | eski |
| **JEPA v5 (eski adı JEPA 4.0, çift akışlı encoder, deneysel — 3 Eylül eki)** | `models/dynamics_jepa4_dual_stream_newphys_seed0` | `transient_dataset_v2_newphys` | **kısmi yeni** (CO/LVESV bayrakları var, 40s gecikme yok, bkz. §2.6a) |
| Hibrit (v1) | iki alt model | `transient_dataset_large` | eski |
| JEPA v2 (eski adı JEPA 2.0) | `models/dynamics_jepa2_joint_seed0` | `transient_dataset_large` | eski |

⚠️ **v4/v5 isim çakışması notu (tarihsel):** bu depoda DAHA ÖNCE ayrı bir
"v4" denemesi vardı (`dynamics_jepa4_cov0.04_seed0` — v3 + kovaryans
terimi, TEK-akışlı `Encoder` ile; bkz. `JEPA_SYSTEM_REPORT.md` §10,
`scripts/real_patient_benchmark.py` `"v4_cov"`) ama Streamlit'e hiç
eklenmemişti. O zaman YENİ eklenen çift-akışlı model de "v4" olarak
etiketlenmişti (arayüzde ve `model_config.json`'da
`"jepa_version": "4.0-dual-stream"` / `"dual_stream": true`); 4 Eylül'de
görünen adı **JEPA v5** olarak değiştirildi (bkz. EK 2), tam da o zaman
öngörülen "v5" senaryosu. İç isim `"v4_dual_stream"` hâlâ aynı.

v1, v2 ve v3'ün `norm_stats.json` parmak izleri **birebir aynı**
(`a85aaf775f`) — üçü de aynı veriyle eğitildi, aralarındaki fark yalnızca
mimari. JEPA v4 farklı (`bbf7a979fa`).

### JEPA v4 (eski adı JEPA 2.1) nedir

İki değişiklik birlikte:

**(a) Düzeltilmiş fizik.** Üç düzeltme, hepsi ölçülmüş gerekçeyle:

| Düzeltme | Etki |
|---|---|
| PFC akış hedefi `q0` hastanın vücut yüzey alanına göre ölçekli | hastalar arası CO farkı **163×** |
| PFC ilaç penceresinde kapalı | zaman içi CO hareketi **19×** |
| 40 sn etki-bölmesi gecikmesi (⚠️ TEMSİLİ) | veriye hafıza katıyor |

Kare aralığı 150 s → 10 s (17 kare → 241 kare). **Aynı CircAdapt maliyeti**
(49 sn vs 50 sn), CO hareketi 0.0113 → 0.2046 (18×).

**(b) Fark gömülüsü (D-JEPA).** Çalışma temsili mutlak gömülü değil:

```
z_t = enc(s_t) − enc(s_0)        (z_0 = 0)
z_{t+1} = (1−α)·z_t + α·goal_net(a_t)
tahmin = gerçek_baseline + decoder(z_t)·σ
```

α = 0.221. **Bu değer keyfi değil:** `tau = −dt/ln(1−α)`, dt=10 s ve
tau=40 s için hesaplanmış. Kare aralığı değişirse α **mutlaka** yeniden
hesaplanmalı.

### Ölçülen performans

240 adım rollout, 6 tohum, persistence'ın (naif "hiç değişme" taban çizgisi)
yüzdesi olarak:

| Alan | JEPA v4 | Sonradan-delta | Doğrudan MLP |
|---|---|---|---|
| EF | %36 | %41 | %23 |
| CO | %47 | %55 | %19 |
| Nabız | **%10** | %24 | %11 |
| EDV | **%87** | %139 | %41 |
| ESV | %83 | %85 | %28 |

JEPA v4, **beş alanın beşinde de persistence'ı geçen ilk model**. EDV ilk
kez eşiğin altında.

### Hız

| | Süre |
|---|---|
| CircAdapt, 241 kare | **49.75 sn** |
| JEPA v4, 241 adım | **0.50 sn** (0.45 baseline + 0.059 rollout) |
| Hızlanma | **98.7×** uçtan uca, 841× yalnızca ileri entegrasyon |

### Aşırı öğrenme yok

Test/eğitim hata oranı beş alanda 0.70–0.83 (1'in **altında**). Bölme hasta
düzeyinde, sızıntı yok. Ama dikkat: test bölmesi ayrıca daha **kolay** —
medyan dozu eğitimin %68'i.

---

## 2. En önemli beş bulgu

### 2.1 Veri yapısal olarak hafızasızdı

Test: konsantrasyon eğrisinin yükselen kolundaki bir değerle düşen
kolundaki aynı değerin çıktısını karşılaştır. Hafızasız sistemde aynı olur.

`transient_dataset_v2_newphys`: 3120 nokta, **medyan fark 0.000000 L/dk**.

Bu, otoregresif JEPA'nın persistence'ın altında kalmasının kök nedeniydi —
taşıyacak geçmiş yok, sadece hata birikiyor.

### 2.2 Hata rollout'ta değil, OKUMADA'ydı

Öğretmen-zorlamalı çözme (tahminci hiç kullanılmadan, gerçek durum kodlanıp
geri çözülerek) tam 240 adım rollout'la **neredeyse aynı** hatayı verdi:

| Alan | Öğretmen-zorlamalı | Tam rollout |
|---|---|---|
| EF | %206 | %202 |
| CO | %114 | %129 |
| EDV | %320 | %395 |

Temsil aslında sağlamdı: baseline'a göre gerçek değişim ile çözülen değişim
arasındaki **korelasyon 0.91–0.98**. Sorun hasta-başına **sabit bir
kaymaydı**.

Çözüm (yeniden eğitim gerektirmedi): `tahmin = gerçek_baseline +
(dec(emb_t) − dec(emb_0))`. Benimseme eşiğini **5/5 alanda** geçen ilk
değişiklik (p=0.0001, Cliff's δ = −0.58…−0.72).

**Ders: mimariyi suçlamadan önce okuma yolunu izole et.**

### 2.3 Gömülü-uzayı SNR — duvar burada

`scripts/faz6_embedding_snr.py`. Tahminciyi decoder maskesi olmadan ölçer:

```
sinyal  = |emb_gerçek_t − emb_gerçek_0|
gürültü = |emb_tahmin_t − emb_gerçek_t|
```

**Dört mimari yapılandırmada da SNR 1.09–1.24.** Tahmincinin hatası,
taşıması gereken sinyalin neredeyse tamamı kadar. İlaca bağlı hareket,
gömülünün dinamik aralığının yalnızca **%2.4'ü**.

Bu ölçüt, skaler MAE'nin çözemediği farkları yakalıyor (C'nin katkısını
görmüştü: SNR 1.15 → 1.24).

### 2.4 Kalan fark bilgiden değil, mimariden

Doğrudan modele JEPA'nın gördüğü **tüm** bilgiyi (215 boyut, P-V eğrileri
dahil) verdik. Doğrudan model yalnızca **17 sayıyla** EF/CO/EDV/ESV'de
D-JEPA'yı yeniyor.

Yan sonuç, projenin en büyük dağıtım riskini küçültüyor: **P-V eğrilerinin
katkısı** EF %3.3, CO %1.6, nabız %1.4 (ihmal edilebilir); yalnızca EDV
%11.0 ve ESV %7.2. Bu eğriler gerçek hastanede **yok** — üç alan için bu
artık sorun değil.

### 2.5 JEPA v4'ün deltası hastadan bağımsız — yapısal tavan

Fark uzayında çapa sıfırlandığı için `goal = 0 + goal_net(a_t)` ve
`goal_net` **yalnızca konsantrasyonu** görüyor. Aynı dozu alan iki hasta
aynı deltayı alıyor.

Deltanın hastaya bağlı payı (ölçüldü, 1560 trajectory):

| Alan | Dozla açıklanan | **Hastaya bağlı** |
|---|---|---|
| Nabız | %99.9 | %0.1 |
| EF | %87.9 | %12.1 |
| CO | %73.1 | %26.9 |
| EDV | %51.9 | %48.1 |
| **ESV** | %43.4 | **%56.6** |

Grafiklerdeki uyum sırası bu tablonun sırasıyla **birebir aynı**.

### 2.6 Çift akışlı (dual-stream) encoder v3'ü geçti (3 Eylül eki, o zamanki adıyla "v4", şimdiki adı v5)

Fikir: `Encoder`'ın TEK MLP'si, 14 boyutluk hasta kovaryatını 200+ boyutluk
P-V eğrisiyle AYNI ilk katmanda karıştırıyor — düşük boyutlu sinyal
kaybolabilir. `DualStreamEncoder` (`model.py`) ikisini AYRI küçük MLP'lerden
geçirip tek katmanla birleştiriyor. Predictor/decoder v3 ile BİREBİR AYNI
(hedef-durum + uçtan-uca) — TEK değişken encoder mimarisi.

**Adil kıyas** (v3 ve v5 AYNI tarifle, aynı kovaryans ağırlığıyla — bkz.
§4.7 — 3 tohum, 26 test trajectory, 240 adım rollout, delta-çözme,
`faz4_jepa_rollout_eval.py`):

| Alan | v3 (+kovaryans) | v5 (dual-stream, +kovaryans) | Fark |
|---|---|---|---|
| EF | 0.2161±0.1173 | **0.2019±0.0645** | %6.6 daha iyi |
| CO | 0.0043±0.0000 | 0.0043±0.0000 | eşit |
| HR | 0.4088±0.0962 | **0.3178±0.0644** | %22.3 daha iyi |
| EDV | 0.8882±0.3034 | 0.8871±0.2498 | ~eşit |
| ESV | 0.4779±0.1117 | **0.4366±0.1093** | %8.6 daha iyi |

5 alanın 3'ünde açık kazanç, 2'sinde eşitlik, **hiçbir alanda gerileme yok**.
Tohumlar-arası std de v5'te SİSTEMATİK OLARAK DÜŞÜK (ör. HR 0.096→0.064) —
yani kazanç ortalamada değil, tohum-tutarlılığında da var.

Henüz YAPILMADI: `real_patient_benchmark.py`'deki 6 gerçek hasta × 3 ilaçlık
ölçüm (bu, macOS'ta CircAdapt gerektirdiği için Docker/Linux ortamı ister —
bkz. §5). Yukarıdaki tablo SADECE sentetik test kümesinde. §2'deki diğer
bulgularda görüldüğü gibi (bkz. üstteki "sentetik test kümesi yanıltıcı
olabilir" uyarısı, `JEPA_SYSTEM_REPORT.md` §9.3), gerçek-hasta doğrulaması
YAPILMADAN v5'i v3'ün yerine varsayılan yapma.

### 2.6a v5'e JEPA v4'ün CO/LVESV fiziği eklendi — Streamlit'in v5'i ARTIK BU (3 Eylül eki, aynı gün)

Kullanıcı isteğiyle: v5, JEPA v4'ün (eski adı JEPA 2.1) kardiyak-debiyi/LVESV'i düzelten İKİ
bayrağıyla (`apply_bsa_q0_fix`, `disable_pfc_during_drug` — bkz. §1'in
"JEPA v4 nedir" alt bölümü) üretilmiş `data/transient_dataset_v2_newphys`
verisiyle YENİDEN eğitildi. Bu veri, `YENI_FIZIGE_GECIS.md`'de v3 için
hazırlanmış (`dynamics_jepa3_v2newphys_*`) ama HİÇ canlıya alınmamış olan
AYNI rejim — JEPA v4'ün ÜÇÜNCÜ bayrağı (40 sn etki-gecikmesi) ve 10 s kare
aralığı YOK, hâlâ 150 s. v3 de AYNI veriyle (adil kıyas için) yeniden
eğitildi (3 tohum, ikisi de kovaryans=0.04, bkz. §4.6a).

**Sonuç (156 test trajectory, aynı protokol):**

| Alan | v3 (yeni fizik, +kov) | v5 (yeni fizik, dual-stream, +kov) | Fark |
|---|---|---|---|
| EF | 0.0485±0.0038 | **0.0436±0.0019** | %10.1 daha iyi |
| CO | 0.0138±0.0021 | **0.0134±0.0011** | %2.9 daha iyi |
| HR | 0.1197±0.0219 | 0.1188±0.0322 | ~eşit |
| EDV | 0.1590±0.0153 | **0.1474±0.0093** | %7.3 daha iyi |
| ESV | 0.1075±0.0061 | **0.0945±0.0091** | %12.1 daha iyi |

**Eski-fizik kıyasından FARKI: CO artık da iyileşiyor** — eski fizikte veri
CO'yu 780 hastanın tamamında neredeyse sabitlediği için (§ "CO'nun sabit
kalmasının kök nedeni") ayırt edilemiyordu. 5/5 alanda kazanç ya da
eşitlik, hiçbir alanda gerileme yok.

**Streamlit'in v5'i artık BU model** (`dynamics_jepa4_dual_stream_newphys_seed0`,
`JEPA_MODEL_DIR_V4`) — eski-fizik checkpoint (`dynamics_jepa4_dual_stream_seed0`,
§2.6'daki sayılar ona ait) diskte duruyor ama Streamlit'te artık kullanılmıyor.

**Fizik-referans karmaşası UÇ NOKTAYA ÇIKTI, dikkat:** artık streamlit_app.py'de
ÜÇ AYRI CircAdapt referans rejimi var:
1. v1/v2/v3 — eski fizik, 150 s kare, PAYLAŞILAN referans.
2. **v5 — YENİ (CO/LVESV düzeltmesi) ama KISMİ fizik, 150 s kare, KENDİ referansı**
   (`JEPA4_APPLY_BSA_Q0_FIX`/`JEPA4_DISABLE_PFC_DURING_DRUG`, ikisi de `True`,
   `effect_lag_tau_s` YOK).
3. JEPA v4 (jepa21) — TAM yeni fizik (+ 40 s gecikme) + 10 s kare, KENDİ referansı.

Üçü de BİRBİRİYLE PAYLAŞILAMAZ. `run_transient_trajectory(...)` çağrılan
HER yerde (tek-model dispatch VE karşılaştırma multiselect'i, streamlit_app.py
içinde 2 AYRI yerde) hangi model çalışıyorsa doğru bayrak kombinasyonunun
geçildiğinden emin ol — bu tam olarak §4.2'nin ("fizik bayrakları modelle
eşleşmeli") betiği canlı kod olarak nasıl kırılabileceğinin kanıtı, bir
sonraki oturum yeni bir model eklerken bunu unutmasın.

Doğrulama: gerçek Docker/CircAdapt ortamında (bkz. §5'in Docker notu)
`run_transient_trajectory(..., apply_bsa_q0_fix=True, disable_pfc_during_drug=True)`
+ `run_jepa4_rollout(...)` uçtan uca çalıştırıldı — 17 kare, NaN/sonsuz yok,
CO artık GERÇEKTEN HAREKET EDİYOR (5.548→5.521 L/dk tek trajectory'de,
eski fizikte bu hareket ölçülemeyecek kadar küçüktü).

---

## 3. ÇÜRÜTÜLDÜ — bunları tekrar deneme

| Fikir | Sonuç |
|---|---|
| İnce örnekleme tek başına hafıza yaratır | dt=1 sn'de (kare başına **tek atış**) hafıza yine %0.4 |
| PFC'yi (barorefleks) açmak | hafıza %3.8 ama CO hareketinin **%92'si** yok oluyor |
| Kısmi kazançlı PFC | `alpha`/`fac`/`epsilon` tarandı; sinyalin >%50'sini koruyup hafızayı artıran **hiçbir ayar yok**. `epsilon`'un ölçülebilir etkisi sıfır |
| Çoklu doz hafızanın kapsamını büyütür | kapsam %45→%94 çıkıyor ama **mutlak artık düşüyor** (aynı dozu yaymak piki küçültüyor). En iyisi tek bolusun 2 katı dozu |
| C0: duruma bağımlı α | **reddedildi** — öğrenilen α 0.221'den **0.014'e çöktü** (tek adımlık kayıp "hiç hareket etme"yi ödüllendiriyor) |
| C: çok adımlı latent hedef (K=8) | eşiği geçmiyor; SNR'yi 1.15→1.24 iyileştiriyor ama skalerlerde karışık |
| B′: yinelemeli minGRU gizli durum | daha kötü (kol oranı 1.0→1.4 çıktı ama toplam hata arttı) |
| `--val-rollout-k` (16 adımlı checkpoint seçimi) | **daha kötü** seçtiriyor (EF %41→%71). Sebep: yerel 16 adım, gerçek kullanım frame 0'dan 240 adım |
| Decoder'ı delta hedefte eğitmek | sonradan çıkarmadan **2-3 kat kötü**. Sadeleşme decoder'ın **içinde değil, çıktısında** olmalı |
| D-JEPA için lr=1e-6 | val_loss 5.6 kat iyi ama rollout **beş alanda da kötü** |
| Doğrusal sonda decoder yerine | gerçek gömülülerde harika (EF %17) ama rollout gömülülerinde **çöküyor** (%95) |
| **v5/dual-stream'i jepa21'in TAM rejimine (v3_lag+fark-gömülü+lr=1e-5+α=0.221) taşımak** (7 Eylül, 3 tohum) | v3-temel-çizgiye göre KARIŞIK: EF +2.2%, ESV +2.7% ama **HR -50.1%**, EDV -3.0%, CO -1.4%. Net kazanç YOK, canlıya eklenmedi. (v2newphys verisinde v5 net kazanmıştı — bkz. §2.6a; TAM parite rejiminde bu kazanç kayboluyor.) **SEBEBİ 8 EYLÜL'DE KANITLANDI (EK 3):** fark-gömülü rejimde `DualStreamEncoder`'ın hasta akışı MATEMATİKSEL OLARAK sadeleşiyor — mimarinin tüm yeniliği o rejimde hiçbir şey yapmıyordu. Çözümü de var: çarpımsal (FiLM) birleştirme, bkz. `model_v5.py`. |
| **`goal_net`'e kovaryat verme, GERÇEK rejimde (v3_lag+fark-gömülü)** (7 Eylül, 3 tohum) | Toy veride (transient_dataset_large, mutlak gömülü) EF/EDV/ESV'de +30-50% dev kazanç vermişti (bkz. §2.6, Faz 10/11) — **GERÇEK rejimde TERSİNE DÖNDÜ**: EF -37.3%, **HR -226.1%** (3 kat kötü!), EDV -26.4%, sadece CO/ESV küçük iyileşti. Sebep (hipotez, doğrulanmadı): fark-gömülü temsil hasta kimliğini BİLİNÇLİ OLARAK embedding'den çıkarıyor (§18.21) — kovaryatları `goal_net`'e geri sokmak bu tasarımla çelişip zaten var olan delta-decoder baseline-çapalamasıyla çakışıyor olabilir. **Toy-veri sonucuna güvenip gerçek rejimde doğrulamadan bir fikri benimseme dersi burada da geçerli.** ⚠️ **8 EYLÜL DÜZELTMESİ (EK 3): bu çürütme YALNIZCA TOPLAMSAL (concat) biçim için geçerli.** `faz16e` kahin ölçümü: kovaryatı ÇARPIMSAL (kazanç) vermek aynı veride EDV −%46, ESV −%47, CO −%33, EF −%18 kazandırıyor; toplamsal biçim ise her alanda kötüleştiriyor. Gerçek sebep hipotezdeki gibi 'hasta bilgisi fark-gömülüyle çelişiyor' değil: toplamsal biçim `goal_net([0,c]) ≠ 0` yapıp **'ilaç yokken tabana dön' değişmezini bozuyor.** Çarpımsal biçimde bu imkânsız. |

---

## 4. TUZAKLAR

### 4.1 val_loss, rollout doğruluğuyla ters korele

**İki bağımsız mimaride doğrulandı.** D-JEPA'da lr düşürünce val_loss 5.6
kat iyileşti, rollout beş alanda da kötüleşti. Referans mimaride tersi:
val_loss kötüleşti, rollout iyileşti.

Eğitici en iyi checkpoint'i val_loss'a göre seçiyor — yani erken durdurma
daha kötü modeller seçiyor olabilir. Bu **çözülmemiş bir tasarım sorunu**.
`--val-rollout-k` çözüm değil (yukarıda çürütüldü).

**Model seçimini asla val_loss'a bakarak yapma. Rollout değerlendir.**

### 4.2 Fizik bayrakları modelle eşleşmeli

Fizik artık **global bayrak değil, çağrı parametresi**:

```python
run_transient_trajectory(..., apply_bsa_q0_fix=, disable_pfc_during_drug=,
                         effect_lag_tau_s=)
```

Varsayılanlar (None) modül sabitlerini kullanır → **eski** davranış.
JEPA v4 kendi fiziğini açıkça geçirir. Global çevirmek eski üç modeli
**sessizce bozar** — model bir fizikle, karşılaştırıldığı CircAdapt eğrisi
başka bir fizikle üretilir. Bu hata projede **bir kez yapıldı** ve model
bozulmuş gibi göründü.

### 4.3 `git add -A` KULLANMA

Bir kez 258 MB'lık `dataset.npz` dahil 1017 dosyayı commit'e soktu, depo
401 MB'a şişti. Geri alındı (5.9 MB). Dosyaları açıkça adlandırarak ekle.

### 4.4 Benimseme eşiği tohum-başına uygulanıyor

`meets_adoption_threshold` üç ölçütü de **her tohuma ayrı ayrı** uyguluyor:
p<0.05 **ve** |Cliff's δ|≥0.33 **ve** tüm tohumlarda aynı yön. Ortalama δ
0.5 olsa bile en zayıf tohum 0.12'deyse **geçmez**.

Bunu gevşetme. D-JEPA nabız/EDV'de 6/6 tohumda daha iyi ama eşiği geçmiyor —
bu dürüst sonuç.

### 4.5 CircAdapt parametrelerini tahmin etme

`CLAUDE.md`'de yazılı kural, sebebi dört ayrı sessiz hata: `cLv`
isimlendirmesi, `Sf_act`/`ArtVen.p0` mutasyon bug'ı, PFC'nin `ArtVen`
direncini nötrleştirmesi, `Timings.tau_av`'ın bir "law"dan yeniden
hesaplanması. Önce `print(model['Bileşen'])`, sonra izole betikle atamanın
kalıcı olduğunu doğrula.

### 4.6a Dual-stream encoder v3'ün varsayılan tarifiyle EPOCH 2'DE ıraksıyor (3 Eylül eki)

`DualStreamEncoder` + v3'ün varsayılan ayarlarıyla (kovaryans terimi
KAPALI, `--covariance-weight 0.0`) eğitilince 3 tohumun 3'ünde de epoch
2'de ıraksadı — en iyi checkpoint epoch 1'de kaldı (ciddi az-eğitilmiş,
v3'ün normalde ~epoch 8-12'ye kadar eğitilebilmesinden ÇOK erken).

Kök sebep tam izole edilmedi ama muhtemel aday: iki ayrı embedding'in
(`trajectory_encoder` + `patient_encoder` çıktıları) `fusion` katmanında
birleşmesi, tek-akışlı `Encoder`'a göre farklı bir gradyan/ölçek
dinamiği yaratıyor.

**Çözüm (ÖLÇÜLDÜ, işe yaradı):** VICReg kovaryans terimini aç
(`--covariance-weight 0.04` — bu proje içinde `dynamics_jepa4_cov0.04_seed0`
için de BAĞIMSIZ doğrulanmış aynı değer, bkz. §1 tablosu ve
`JEPA_SYSTEM_REPORT.md` §10). Iraksama gitti, en iyi checkpoint epoch 5+'e
taşındı. Bu yüzden hem v5 hem karşılaştırıldığı v3 temel çizgisi (§2.6)
AYNI kovaryans ağırlığıyla eğitildi — tek değişken (encoder mimarisi)
izole kalsın diye.

**Ders (§4.1'in bir uzantısı):** yeni bir encoder mimarisi denerken, v3'ün
varsayılan hiperparametreleriyle "çalışıyor" sanıp erken checkpoint'i
(epoch 1) kabul etme — `diverged_early` bayrağına VE en iyi checkpoint'in
HANGİ epoch'ta kaydedildiğine (`model_config.json` yazdırmıyor ama
eğitim logundan okunabilir) bak. Epoch 1-2 gibi çok erken bir "en iyi"
ıraksama belirtisi olabilir.

### 4.6 Basamak artefaktı — sebebi bulundu

Grafiklerdeki merdiven basamakları CircAdapt'in **uyarlamalı çözücü zaman
ızgarasından** geliyor. Nokta sayısı 385↔409 arasında değişiyor ve en büyük
EDV adımlarının **36/36'sı** tam o değişimlerde. Büyüklüğü sinyalin ~%10'u.

İki hipotez test edildi ve **elendi**: kare başına atış kuantizasyonu (1/36)
ve yeniden örnekleme (ham ile örnekli değerler birebir aynı).

---

## 5. Ortam — macOS

### CircAdapt macOS'ta ÇALIŞMIYOR

Dağıtıcı yalnızca Windows ve Linux wheel'i yayınlıyor. Dört olası macOS
wheel adı **HTTP 404**, yalnızca `win_amd64` 200 dönüyor. Pakette tek
derlenmiş dosya `CircAdaptLib.dll`.

| İş | macOS |
|---|---|
| Model eğitmek, analiz scriptleri | ✅ |
| JEPA tahmini (kod düzeyinde) | ✅ |
| Streamlit uygulaması | ❌ referans eğrisi için CircAdapt çağırıyor |
| Yeni veri üretmek | ❌ |

**Kritik ayrıntı:** JEPA v4'ün tahmin yolu CircAdapt'e ihtiyaç duymuyor.
`run_jepa21_rollout` frame 0'ı kodluyor ama **sonucu kullanmıyor** (fark
uzayında z₀ = 0). Gereken tek şey hastanın beş baseline sayısı ve analitik
konsantrasyon eğrisi.

Çözüm: Docker `--platform linux/amd64`. Detaylar `MACOS_SETUP.md`.

**3 Eylül eki — canlı `klinik-pkpd-app` container'ı var, ama live-mount
DEĞİL.** Bu makinede zaten `klinik-pkpd-app` adında 47+ saattir çalışan bir
container var (`docker ps`), `Dockerfile`'dan build edilmiş, port 8501.
SADECE `data/` klasörü bind-mount — kod (`streamlit_app.py`, `src/`,
`models/`) build ANINDAKİ kopya, YAŞAYAN değil. Yani koddaki bir değişiklik
bu container'a OTOMATİK yansımıyor.

**Değişiklikleri gerçek CircAdapt ortamında test etmek için** (canlı
container'a DOKUNMADAN): `docker build -t klinik-pkpd-worldmodel:test .`
(requirements.txt değişmediyse pip-install katmanı ÖNBELLEKTEN gelir, ~5 sn
sürer) → `docker run --rm -p 8502:8501 -v "$PWD/data":/app/data
klinik-pkpd-worldmodel:test` (farklı port). Bu yolla `pytest tests/`
**312 test geçiyor** (macOS'ta atlanan CircAdapt-bağımlı testler dahil) —
sadece `test_no_regression_n_drug.py`'de 12 test, platform kayan-nokta
hassasiyetinden (1e-11 mertebesinde) kayıyor, kod hatası DEĞİL. İşin
bitince `docker rmi klinik-pkpd-worldmodel:test` ile temizle.

### Veri

Git'te değil, GitHub Release'de (dosya başına 100 MB sınırı yüzünden):

```bash
bash scripts/veri_indir.sh              # hepsi (~281 MB)
bash scripts/veri_indir.sh v3_lag       # sadece JEPA v4'ünki
```

### Testler

Windows'ta **282 geçiyor**. `tests/test_n_drug_statistical.py` (34 test)
`hypothesis` kütüphanesinin DLL'i Windows Uygulama Denetimi tarafından
engellendiği için koşmuyor — **kod kaynaklı değil**, macOS'ta muhtemelen
çalışır.

```bash
pytest tests/ --ignore=tests/test_n_drug_statistical.py -p no:hypothesispytest
```

---

## 6. SIRADAKİ İŞ

`goal_net`'e hasta kovaryatlarını ver:

```python
goal_net([a_t, kovaryatlar])     # 14 ek girdi boyutu
```

**Gerekçe ölçülmüş** (bkz. 2.5): deltanın hastaya bağlı payı ESV'de %56.6,
EDV'de %48.1, CO'da %26.9. Model şu an bu payı yapısal olarak yakalayamıyor.

- Yeniden eğitim gerektirir (~1 saat, 6 tohum)
- **Yeni veri gerektirmez** → macOS'ta yapılabilir, CircAdapt gerekmez
- Beklenen kazanç tablodaki payla orantılı: ESV/EDV'de büyük, CO'da orta,
  **nabızda sıfır** (zaten %99.9 dozla açıklanıyor)

Değerlendirme: `scripts/faz7_model_karsilastirma.py` ile 6 tohumlu
eşleştirilmiş karşılaştırma, referans `models/jepa21`.

> **NOT (3 Eylül eki):** bu madde HÂLÂ yapılmadı. §2.6'daki dual-stream
> encoder (v5, o zamanki adıyla "v4") FARKLI bir şey yaptı — kovaryatları `goal_net`'e değil,
> AYRI bir encoder akışına verdi. İkisi ORTOGONAL olabilir (v3→v2 ve
> v2→v3'ün goal-conditioned+joint birleşimi gibi) — dual-stream encoder'ın
> ÜSTÜNE bu maddeyi (`goal_net([a_t, kovaryatlar])`) de eklemek, ESV/EDV'de
> ek kazanç getirebilir. Denenmedi, sadece bir hipotez.

### İkinci öncelik

Aksiyon vektörü yalnızca konsantrasyon taşıyor, ilacın kimliğini değil.
Ölçüldü: dobutaminde nabız hatası 7.4×, digoksinde 14×. Çözüm
`[konsantrasyon, ec50, emax_hr, emax_sbp]` (ACTION_DIM 1→4) ama tüm
checkpoint'leri geçersiz kılar.

---

## 7. Yararlı scriptler

| Script | Ne yapar |
|---|---|
| `faz4_jepa_rollout_eval.py` | rollout MAE + persistence + kol ayrımı |
| `faz6_embedding_snr.py` | tahminciyi decoder maskesi olmadan ölç |
| `faz7_model_karsilastirma.py` | iki model ailesini eşleştirilmiş karşılaştır |
| `faz8_bilgi_mi_mimari_mi.py` | doğrudan modele tüm bilgiyi ver |
| `faz3_hafiza_pilotu.py` | veride hafıza var mı |
| `deep_data_audit.py` | yön/zamanlama/doz-yanıt/düzgünlük denetimi |

Ayrıntılı tarihçe: `JEPA_SYSTEM_REPORT.md` (Bölüm 18, ~1500 satır) ve
`VALIDATION_LOG.md`.

---

## EK 3 — 8 Eylül 2026: v5'in kök nedeni KANITLANDI, hasta-koşullu v5.1

**Tam ayrıntı: `V5_GELISTIRME_RAPORU.md`.** Buradaki yalnızca özet.

### Kök neden (artık hipotez değil, kanıt)

`DualStreamEncoder.fusion` doğrusal ve kovaryatlar trajectory boyunca sabit.
Fark-gömülü (D-JEPA) temsilde `z_t = enc(s_t) − enc(s_0)` olduğu için hasta
akışının katkısı **tam olarak sadeleşiyor**. Ölçüldü
(`scripts/faz15b_dual_stream_kanit.py`, eğitilmiş model + gerçek veri):
`patient_encoder` tamamen bozulduğunda mutlak gömülü **1.30e+04** değişiyor,
fark gömülüsü yalnızca **1.09e-03** (z ölçeği 0.65 — float32 gürültüsü).

Bu, §2.6/§2.6a ile §3'teki çelişkiyi de çözüyor: v5 `v2newphys`'te kazanmıştı
çünkü orada `delta_embedding=false`; tam-parite rejiminde kaybetti çünkü orada
`delta_embedding=true`.

### Daha büyük bulgu: HİÇBİR JEPA sürümü hasta bilgisini kullanmıyor

D-JEPA rollout'u `z_0 = 0`, `z_base = 0` ile başlar, yani
`z_{t+1} = (1−α)·z_t + α·goal_net(a_t)` — **yalnızca aksiyon dizisinin
fonksiyonu.** `scripts/faz18_leakage_audit.py` #6 bunu doğrudan gösteriyor:
aynı doz eğrisi verilen farklı hastalar **birebir aynı** değişim tahminini
alıyor. (Bu §2.5'in genelleştirilmiş ve kanıtlanmış hâli.)

### Sızıntı denetimi: TEMİZ

`faz18` #1-#4: hasta-düzeyi bölünme temiz, `norm_stats` yalnızca train'den,
aksiyon saf PK'den üretilebiliyor (CircAdapt çıktısı değil) ve **t>0'daki tüm
CircAdapt çıktıları çöple değiştirildiğinde tahminler bit düzeyinde
değişmiyor.** Modelin gördüğü tek CircAdapt çıktısı t=0 (ilaç öncesi taban) —
bu meşru.

### v4 kendi model sınıfının tavanında

"Yalnızca aksiyona bakan herhangi bir model"in tavanı (`faz16c`): v4 bu
tavanın **%105-110'unda** (EF/CO/EDV/ESV). Daha fazla eğitim/veri değil,
**mimari** gerekiyor.

### ÇARPIMSAL vs TOPLAMSAL — §3'teki `faz12` çürütmesi DÜZELTİLMELİ

`faz16e` (kahin, test MAE, A = yalnız doz tavanı):

| Alan | +kovaryat **TOPLAMSAL** | +kovaryat **ÇARPIMSAL** |
|---|---|---|
| EF | +4.5% | **−17.8%** |
| CO | +20.4% | **−32.9%** |
| EDV | +10.1% | **−46.3%** |
| ESV | +2.5% | **−47.0%** |
| Nabız | +0.8% | +200.5% |

§3'teki *"`goal_net`'e kovaryat verme"* çürütmesi **yalnızca toplamsal
(concat) biçim için geçerli.** Çarpımsal (kazanç) biçimde işaret tersine
dönüyor. `faz12`'nin başarısızlığı "hasta bilgisi işe yaramıyor" değil,
**"yanlış biçimde verildi"** imiş. Nabız istisna ve bu öngörülmüştü
(`faz16`: kovaryatların nabza katkısı −0.002 R², yani sıfır).

### Kodlandı ve test edildi

`src/worldmodel/learned_dynamics/model_v5.py` — `FiLMDualStreamEncoder`
(γ(c) ⊙ h, farkta γ yaşar) ve `PatientGoalPredictor`
(goal = e_base + (1+gain(c)) ⊙ goal_net(a); `a→0 ⟹ goal→e_base` değişmezi
**yapısal olarak** korunur — toplamsal biçimin bozduğu şey buydu).
Hepsi ilklendirmede mevcut sınıflarına birebir denk (γ≡1, β≡0).
`tests/test_model_v5.py` — 12 test, hepsi geçiyor.

### Çürütüldü (eğitim harcanmadan, ölçümle)

**"Aksiyonu log ölçekle."** Girdi çarpıklığı gerçek (skew 3.05; örneklerin
%68'i 0.36 z-birimlik dilimde) ama zararsız: esmolol'ün `ec50=0.737 mg/L`,
eğitim konsantrasyonları medyanda EC50'nin %0.8'i — Emax eğrisi bu aralıkta
**doğrusal** rejimde. Kahin düzeyinde doğrusal taban her alanda log tabanına
eşit ya da daha iyi (nabızda 100 kat). Doğrusal girdi zaten doğru
parametrelendirme.


### `faz17` 2x2 ablasyon sonucu (4 varyant x 3 tohum, v3_lag, 240 adım)

| Varyant | EF | CO | Nabız | EDV | ESV |
|---|---|---|---|---|---|
| **B** (yalnız çarpımsal hedef kazancı) | **−11.1%** 3/3 | −5.3% 3/3 | −33.5% | +0.5% | −3.4% |
| **D** (kazanç + FiLM encoder) | +1.7% | −5.9% 3/3 | −1.1% | −0.7% | −3.1% 3/3 |
| **C** (yalnız FiLM encoder) | +0.2% | −2.3% 3/3 | −29.2% | +2.6% | **+3.6% 0/3 KÖTÜ** |

**HİÇBİRİ benimseme eşiğini geçmiyor** (en iyisi B'de bile 0/4 karar alanı) --
hiçbiri canlıya alınmadı. Sıralama B > D > A > C.

**İki karar:**
1. `FiLMDualStreamEncoder` TERK EDİLDİ. Çift akışlı encoder fikri
   ÇARPIMSAL biçimde bile işe yaramıyor -- sorun yalnızca "toplamsal
   birleştirme" değilmiş, encoder tarafını hastaya göre modüle etmenin
   kendisiymiş. C, ablasyondaki tek KÖTÜLEŞME verdisini aldı.
2. `PatientGoalPredictor` (tahminci tarafı) ileriye taşınacak tek bileşen.

**Eşiğin neden geçilmediği ÖLÇÜLDÜ:** B'nin kazancı YENİDEN DAĞITIMCI --
EF'te kolay vakalar %82 kötüleşirken zor vakalar %25 iyileşiyor. Cliff's δ
ikili üstünlük saydığı için δ≈0 çıkıyor, ortalama %11 iyileşse bile. Bu
sınıf iyileşme mevcut eşiği YAPISAL OLARAK geçemez. (Aynı örüntü
faz16c/faz16d'de kahin düzeyinde de görüldü: RMSE iyileşir, medyan kötüleşir.)

**Uyarı:** B'nin nabızdaki −%33.5'i muhtemelen hasta-koşullandırmadan
gelmiyor (faz16 nabızda kovaryat katkısını 0 ölçtü); daha olası açıklama ek
parametrelerin eğitimi kararlılaştırması. Fikrin lehine delil sayılmamalı.

### Yeni veri HAZIR: `data/transient_dataset_v5`

2854 trajectory / 952 hasta / 687.814 satır, 7.01 saat, 0 kesilme,
**12/12 doğrulama geçti**. Şema v3_lag ile birebir, eğitim hattı açıyor
(548.160 eğitim örneği -- v3_lag'in 1.83 katı; test 285 trajectory, yine
1.83 kat güç). İlk 780 hasta v3_lag ile AYNI kişiler → eşleştirilmiş kıyas
mümkün.

Kahin çözümlemeleri tam veride GÜÇLENEREK doğrulandı:

| Alan | çarpımsal kazanç v3_lag → v5 | kovaryat katkısı (R²) |
|---|---|---|
| ESV | −47.0% → **−56.1%** | +0.138 → +0.165 |
| EDV | −46.3% → **−50.0%** | +0.192 → +0.193 |
| CO | −32.9% → **−38.2%** | +0.032 → +0.074 |
| Nabız | +200.5% → +207.1% | −0.002 → −0.004 |

Daha büyük veri kazanç tahminini BÜYÜTTÜ -- yani bulgu örneklem gürültüsü
değil. Toplamsal biçimin cezası ise veriyle küçüldü (EDV +%10.1 → −%1.6),
ama çarpımsal hâlâ kat kat üstün.

### Üretim ayrıntısı: `data/transient_dataset_v5`

1100 hasta × 3 doz (v3_lag: 780 × 2), aynı fizik, aynı kare aralığı, 7 saat
bütçe. Seed 0 kasıtlı aynı → ilk 780 hasta v3_lag ile **aynı kişiler**, yani
fark eklenen veriden gelir. `scripts/verify_v5_matches_v3lag.py` üretim
yolunun v3_lag'i **birebir** yeniden ürettiğini kanıtladı (bağıl fark ≤ 6e-08,
saf float32 yuvarlaması).

---

## EK 4 — 8 Eylül 2026 (gece): `B_hasta_kazanci` YENİ veride ÇÜRÜTÜLDÜ,
## eski dual-stream mimarisi tam-parite rejiminde KATASTROFİK

Önceki "SIRADAKİ İŞ #1" (bkz. yukarı) tamamlandı, artı kullanıcının sorusu
üzerine bir üçüncü koşum daha eklendi. Üçü de AYNI veri
(`data/transient_dataset_v5`, 285 test trajectory), AYNI rejim (v3_lag/JEPA
v4 tarifi: lr=1e-5, α=0.221, kovaryans=0.04, 240 adım) ile karşılaştırılabilir.

### Sonuç 1: `B_hasta_kazanci` (çarpımsal hasta-kazancı) YENİ veride TERSİNE DÖNDÜ

`faz17_patient_conditioned_ablation.py --data data/transient_dataset_v5
--variants A_temel B_hasta_kazanci --epochs 8`, 3 tohum:

| Alan | A_temel | B_hasta_kazanci | değişim | v3_lag'deki eski sonuç |
|---|---|---|---|---|
| EF | 0.0432 | 0.0558 | **+29.2% KÖTÜ** | −11.1% iyi |
| CO | 0.0161 | 0.0140 | −13.0% iyi | −5.3% iyi |
| Nabız | 0.0442 | 0.1196 | **+170.6% ÇOK KÖTÜ** | −33.5% (tutarsız) |
| EDV | 0.1297 | 0.1344 | +3.6% kötü | +0.5% nötr |
| ESV | 0.1300 | 0.1245 | −4.2% iyi | −3.4% iyi |

`v3_lag`'de (780 hasta, faz17'nin ilk koşumu) B_hasta_kazanci EF/CO/ESV'de
kazanıyordu (eşiği geçmese de yön tutarlıydı). Aynı mimari, aynı hiperparam,
**sadece daha büyük ve farklı hasta popülasyonuna sahip veride** (1100 hasta,
v3_lag'in 1.83 katı) EF ve nabızda ciddi biçimde tersine döndü. Bu,
`faz17`'nin kendi ölçtüğü "B'nin kazancı YENİDEN DAĞITIMCI" tanısıyla
tutarlı (kolay vakalar kötüleşiyor, zor vakalar iyileşiyor; ortalama işareti
örneklemin kompozisyonuna duyarlı) — yani B_hasta_kazanci baştan beri KIRILGAN
bir kazançtı, `v3_lag`'de görülen iyileşme kısmen o spesifik 780 hastanın
kompozisyonuna bağlıydı. **Karar: B_hasta_kazanci de terk edildi.**

### Sonuç 2: Eski dual-stream mimarisini (mutlak gömülü) tam-parite rejimine taşımak KATASTROFİK başarısız

Kullanıcının sorusu: "v5'in eski mimarisini (DualStreamEncoder + mutlak
gömülü + decode-delta, §2.6/§2.6a'da v2newphys'te net kazanmıştı) şimdiki
yüksek-kalite rejimde (tam fizik, 241 kare, lr=1e-5, daha çok veri) eğitsek
ne olur?" Bu kombinasyon hiç denenmemişti (7 Eylül'deki "tam parite" denemesi
yanlışlıkla `delta_embedding=true` kullanmıştı). `train_jepa4_dual_stream.py`
zaten `--delta-embedding` bayrağını KAPALI bırakıp `--delta-decoder`'ı açık
tutmaya izin veriyor -- kod değişikliği gerekmedi.

`train_jepa4_dual_stream.py --data data/transient_dataset_v5 --epochs 8
--lr 1e-5 --alpha 0.221 --covariance-weight 0.04 --delta-decoder` (delta-embedding
KAPALI), 3 tohum, `faz4_jepa_rollout_eval.py` ile değerlendirildi:

| Alan | persistence (taban) | E (dual-stream, mutlak gömülü) | A_temel (D-JEPA) |
|---|---|---|---|
| EF | 0.1458 | 0.1434 (**%98 persistence'ta**) | 0.0432 |
| CO | 0.0343 | 0.0320 (%93) | 0.0161 |
| Nabız | 0.6804 | 0.6703 (%99) | 0.0442 |
| EDV | 0.1550 | **0.2103 (%136 -- PERSISTENCE'IN ALTINDA)** | 0.1297 |
| ESV | 0.1579 | **0.1795 (%114 -- PERSISTENCE'IN ALTINDA)** | 0.1300 |

Eğitim val_loss'u normal göründü (0.0008-0.0019, ıraksama yok) ama 240 adımlık
rollout'ta model neredeyse "hiçbir şey öğrenmemiş" (persistence'ın %93-99'u --
JEPA v4/A_temel'in ulaştığı %10-47'nin ÇOK ÜZERİNDE) ve EDV/ESV'de **persistence'ın
BİLE altında** -- yani "hiç tahmin yapma, ilk değeri tekrarla" naif taban
çizgisinden DAHA KÖTÜ.

**Neden (hipotez, ölçülmedi ama güçlü gerekçeli):** `GoalConditionedPredictor`'ın
sabit α=0.221'i `tau = -dt/ln(1-α)`, dt=10 sn, tau=40 sn için hesaplandı --
ama bu hesap DELTA-uzayında (z_0=0'dan başlayan, simetrik) geçerli. Eski
dual-stream'in kazandığı `v2newphys` rejimi 150 sn kare = yalnızca **17 adım**
rollout kullanıyordu; şimdiki rejim 10 sn kare = **241 adım** (14 kat daha
uzun). MUTLAK gömülüde (encoder(baseline) sıfır değil, hastaya özgü, sabit)
aynı α ile 241 adım boyunca yinelemeli ıraksama/sürüklenme birikmiş olabilir --
17 adımda görünmeyen bir kararsızlık 241 adımda katastrofik hâle gelir.
D-JEPA'nın `z_0=0` çapası tam olarak bunu önlemek için var; mutlak gömülüde
o çapa yok.

**Karar: eski (mutlak gömülü) dual-stream mimarisi, tam-fizik/uzun-ufuk
rejiminde YENİDEN CANLANDIRILAMAZ -- veri kalitesi/miktarı sorunu değil,
temsil/α uyumsuzluğu sorunu.** `models/faz22_dual_absolute_seed{0,1,2}`
diskte duruyor ama kullanılmayacak.

### Genel sonuç: 8-9 Eylül araştırma turu tamamen negatif ama TEMİZ

Denenen ve terk edilen dört fikir (kronolojik): `FiLMDualStreamEncoder` (C/D,
`faz17` v3_lag), `B_hasta_kazanci` (v3_lag'de umut vericiydi, v5'te tersine
döndü), eski mutlak-gömülü dual-stream tam-parite rejiminde (katastrofik).
Hiçbiri canlıya alınmadı; `A_temel` (= mevcut canlı JEPA v4/jepa21 tarifi)
hâlâ en iyi ölçülen konfigürasyon. Kod ve checkpoint'ler diskte kalıyor,
bir sonraki oturum AYNI dört yolu tekrar denemesin diye burada kayıtlı.

### SIRADAKİ İŞ (öncelik sırasıyla, güncellendi)

1. ~~`B_hasta_kazanci`'yı YENİ veride eğit~~ YAPILDI, ÇÜRÜTÜLDÜ (yukarı bkz.).
2. ~~Eski dual-stream mimarisini tam-parite rejiminde dene~~ YAPILDI,
   KATASTROFİK ÇIKTI (yukarı bkz.).
3. `--gain-lr-mult` ile B'nin tahsis sorununu sına -- ama B zaten v5'te
   tersine döndüğü için ÖNCELİĞİ DÜŞTÜ; önce B'nin neden popülasyona bu kadar
   duyarlı olduğu anlaşılmalı.
4. lr 1e-5 → 3e-6 (§18.23'te ölçülmüş, hiç uygulanmamış) -- hâlâ denenmedi.
5. Yeni bir mimari fikri olmadan, `A_temel`/canlı JEPA v4'ü iyileştirmeye
   çalışmak yerine mevcut kısıtları (§2.5: delta hastadan bağımsız, yapısal
   tavan) kabul edip paper'a odaklanmak (`paper/` dizini zaten var) daha
   verimli olabilir.


---

## EK 5 — 9 Eylül 2026 (gece): TOPLULUK (ensemble) — ilk gerçek, uygulanabilir kazanç

**Bu ek, iki gecelik negatif sonuç serisinin ardından gelen ilk POZİTİF
bulguyu içeriyor.** Dört mimari fikir (FiLM encoder, çarpımsal hasta-kazancı,
eski mutlak-gömülü dual-stream, kovaryat-decoder) denendi ve hiçbiri
benimseme eşiğini geçemedi. Buna karşılık **hiç yeni mimari, hiç yeni eğitim
gerektirmeyen** bir değişiklik beş alanın beşinde de kazandırdı.

### Ana sonuç: 3 tohumun tahminlerini ortalamak

Projenin KENDİ eğittiği üretim-tarifi checkpoint'leri
(`models/dynamics_jepa3_v3lag_delta_seed{0,1,2}`) — tek tohum ortalamaları
README'de yayımlanan JEPA v4 rakamlarıyla **birebir** aynı, yani bunlar
gerçekten üretim modelinin tohumları:

| Alan | yayımlanan (tek tohum ort.) | TOPLULUK | kazanç | persistence'ın %'si |
|---|---|---|---|---|
| Nabız | 0.0607 | **0.0459** | **−24.4%** | %10.3 → **%7.8** |
| EDV | 0.1167 | **0.1101** | **−5.6%** | %87 → **%82** |
| EF | 0.0460 | 0.0451 | −1.9% | %36 → %35.5 |
| ESV | 0.1166 | 0.1154 | −1.0% | %82.8 → %82.0 |
| CO | 0.0143 | 0.0142 | −0.7% | %47 → %46.9 |

Üç checkpoint ZATEN DİSKTE. Maliyet: rollout'u 3 kez koşmak (JEPA v4 için
240 adım = 0.059 sn, yani 3 model hâlâ CircAdapt'ten ~300 kat hızlı).

İki bağımsız veri setinde (v3_lag 156 test traj, v5 285 test traj) ve iki
ayrı checkpoint ailesinde (projenin kendi ürettiği + benim yeniden
ürettiğim) 5/5 alanda tekrarlandı.

**Ölçüm doğruluğu kanıtı:** `faz26`'nın tek-model sayıları `faz17`'nin
yayımlanan sayılarını BİREBİR yeniden üretiyor (v3_lag seed2: ef=0.0434,
co=0.0140, hr=0.0392, edv=0.1097, esv=0.1145) — ölçüm hattı doğru.

### Neden çalışıyor: yanlılık/varyans ayrıştırması (`faz32`)

Hata iki parçadır: tüm tohumlarda ORTAK **yanlılık** (topluluk silemez) ve
tohuma özgü **gürültü** (topluluk siler). Ölçüldü:

| Alan | hatanın GÜRÜLTÜ payı | ölçülen topluluk kazancı |
|---|---|---|
| Nabız | **%45–51** | −%19 … −%24 |
| EF | %3–6 | −%2 … −%4.5 |
| ESV | %1–5 | −%1 … −%2 |
| EDV | %1.6–4.4 | −%1.9 … −%5.6 |
| CO | %1–2 | −%0.2 … −%0.7 |

Sıra korelasyonu üç bağımsız koşumda **+0.80, +0.90, +0.80** — mekanizma
doğrulandı.

**BUNDAN DAHA ÖNEMLİ YAN SONUÇ:** EDV/ESV hatasının **%95–98'i tüm
tohumlarda ORTAK yanlılık.** Yani o alanlardaki hata daha iyi optimizasyon,
daha çok tohum ya da daha çok veriyle KAPANMAZ. Bu, §2.5'in "delta hastadan
bağımsız — yapısal tavan" hipotezinin ilk **sayısal** kanıtı ve dört
mimari denemenin neden doğru hedefe nişan aldığını (ama vuramadığını)
açıklıyor.

### Rakip açıklama ÇÜRÜTÜLDÜ (`faz33`)

"Topluluk sadece tahminleri küçültüyor olabilir" (modeller yanıtı fazla
tahmin ediyorsa küçülme tek başına hatayı düşürür) itirazına, rakibe EN İYİ
şansı verilerek yanıt verildi: tek modelin delta'sı λ ∈ [0.5, 1.2] taranıp
**TEST kümesinde en iyi λ** seçildi (kasıtlı kayırmacı kıyas).

| Alan | topluluk kazancı | en iyi λ ile kazanç | en iyi λ |
|---|---|---|---|
| Nabız | **−24.4%** | %0.0 | 1.00 |
| EDV | **−5.6%** | −0.5% | 0.86 |
| EF | **−1.9%** | −1.5% | 1.08 |
| ESV | **−1.0%** | −0.9% | 0.82 |
| CO | **−0.7%** | −0.2% | 0.96 |

Nabızda en iyi λ TAM 1.00 — yani hiçbir küçültme yardımcı olmuyor, ama
topluluk %24 kazandırıyor. Topluluk delta'sının boyu da küçülmemiş
(oran ~1.000). **Küçültme açıklaması ölü.**

### "En iyi tohumu seçsek?" — UYGULANAMAZ (`faz27`)

Elimizdeki tek seçim ölçütü val_loss ve tohumları YANLIŞ sıralıyor: 5 alanın
4'ünde yanlış tohumu seçiyor (EF'te seçilen tohum gerçek en iyiden %10.7
daha kötü). Bu, §4.1'in bilinen "val_loss rollout ile ters koreleli"
sorununun tohum-seçimi hâli. Topluluk tek gerçekçi seçenek.

### Medyan vs ortalama, ve karma topluluk (`faz31`, v5 verisi)

| Yapılandırma | EF | CO | Nabız | EDV | ESV |
|---|---|---|---|---|---|
| tek model (taban) | 0.0432 | 0.0161 | 0.0442 | 0.1297 | 0.1300 |
| saf A, ortalama | 0.0423 | 0.0161 | **0.0355** | 0.1272 | 0.1274 |
| saf A, medyan | 0.0419 | 0.0161 | 0.0375 | 0.1274 | 0.1266 |
| karma 2A+1B, medyan | **0.0407** | 0.0153 | 0.0380 | 0.1288 | 0.1196 |
| karma 6 (3A+3B), ortalama | 0.0422 | **0.0144** | 0.0460 | **0.1266** | 0.1199 |
| saf B, medyan | 0.0430 | **0.0131** | 0.0973 | 0.1285 | **0.1184** |

İki ders:

1. **Medyan, kötü bir üyeye karşı dayanıklı.** Karma grupta ortalama nabzı
   0.0547'ye çıkarıyor (B modeli aşağı çekiyor), medyan 0.0380'e indiriyor
   (B oy çokluğuyla eleniyor). Üye kalitesi eşitse ortalama, şüpheliyse
   medyan.
2. **REDDEDİLEN mimari, topluluk ÜYESİ olarak değerli olabilir.**
   `B_hasta_kazanci` tek başına eşiği geçemedi ve terk edilmişti; ama CO'da
   (0.0131 vs 0.0161) ve ESV'de (0.1184 vs 0.1300) A'yı açık ara geçiyor.
   Topluluk kazancı hataların FARKLI olmasından geldiği için, solo
   performansa bakıp varyant elemek işe yarar çeşitliliği çöpe atıyor
   olabilir. **Bu, projenin değerlendirme yöntemine dair bir uyarıdır.**

   DİKKAT: karma yapılandırmalar tek ölçümdür (tekrar yok) — `faz29`'un
   ayrık-grup sınavı yalnızca saf A için yapıldı. Karma sonuçlar
   ÖN BULGU sayılmalı.

### Yöntem uyarısı: geçmiş sonuçların %12'si tohum seçimine duyarlı (`faz25`)

`faz4_jepa_rollout_eval.py` şemasındaki TÜM geçmiş log'lar tarandı (105
(dosya, alan) satırı). **13'ünde (%12) "persistence'ı geçti" hükmü bir tohum
çıkarılınca değişiyor.** İyi haber: üretim sonuçları (`ref2_delta` 6 tohum,
`vk16_lr5`) tamamen KARARLI. Kırılganlar deneysel varyantlar
(`b_rec_k8`, `c0_stateAlpha`, `c_k8_state`, `dj2`, `vk16_lr6`) ve
**dün geceki kendi `faz22` sonucum** (EF/CO/nabız satırları kırılgan;
yalnızca "EDV/ESV persistence'ın altında" hükmü sağlam).

Ders: bundan sonra çok-tohumlu sonuçlarda ortalamanın yanında **medyan tohum
ve LOO (tohum-dışarıda-bırakma) aralığı** da raporlanmalı.

### `faz24`: `B_hasta_kazanci`'nin "işaret değiştirmesi" çözüldü

EK 4'te "v3_lag'de kazandı, v5'te kaybetti" diye kaydedilen olgu üç rakip
açıklamaya ayrıştırıldı:

* **EF'teki +%29 KÖTÜ gerçek değil** — tek kararsız tohumdan geliyor
  (LOO aralığı −%2.6 … +%52, yani İŞARET DEĞİŞTİRİYOR).
* **Nabızdaki +%171 GERÇEK ve tekdüze** — 3/3 tohum, trajectory'lerin
  %77'si kötüleşiyor, medyan fark büyük. Kuyruk etkisi değil (en kötü %5'in
  payı yalnızca %26).
* **v3_lag'deki −%33.5 nabız "kazancı" da tek tohum eseriydi** (medyan tohum
  +%8.0). O sayı EK 4'e kazanç olarak girmişti — **düzeltilmiştir.**


### GERÇEK HASTA SINAVI (`faz36`) — sentetik kazancın ne kadarı transfer oluyor?

`DEVIR_RAPORU` §2.6 ve `real_patient_benchmark.py` açıkça uyarıyor: sentetik
test kümesindeki kazanç gerçek hastalara transfer olmayabilir. Topluluk
iddiası bu sınavdan geçirildi (Docker/Linux, CircAdapt, 6 gerçek hasta ×
3 ilaç, 240 kare).

**MEVCUT `real_patient_benchmark.py` BU İŞ İÇİN KULLANILAMAZDI — İKİ BUG:**

1. **Fizik uyuşmazlığı.** O betik `run_transient_trajectory`'yi fizik
   bayrakları OLMADAN ve `frame_interval_min=2.5` (150 sn) ile çağırıyor =
   ESKİ fizik. jepa21 ailesi YENİ fizikle ve 10 sn kareyle eğitildi.
2. **Okuma uyuşmazlığı.** `_step_model` MUTLAK decode yapıyor
   (`denormalize_scalar`); D-JEPA fark-gömülü çalışır ve okuması
   `taban + dec(z_t)·sd` olmalıdır.

Yani **projenin gerçek-hasta benchmark'ı kendi üretim modelini (jepa21)
doğru ölçemiyordu.** `scripts/faz36_gercek_hasta_topluluk.py` ikisini de
düzeltiyor. Aşağıdakiler jepa21'in gerçek hastalardaki İLK doğru ölçümü.
(Streamlit tarafında böyle bir hata YOK — app `JEPA21_FRAME_INTERVAL_MIN`
= 10 sn ile doğru çağırıyor; sorun yalnızca benchmark betiğinde.)

#### Sonuç 1: model, EĞİTİLDİĞİ ilaç sınıfında gerçek hastalarda da iyi

Eğitim verisi (`v3_lag`/`v5`) YALNIZCA **esmolol** (beta bloker) ile
üretilmiş. İlaç sınıfına göre, persistence'ın yüzdesi olarak (düşük = iyi):

| İlaç (6 gerçek hasta) | EF | CO | Nabız | EDV | ESV |
|---|---|---|---|---|---|
| **beta bloker (eğitilen sınıf)** | **%21** | **%27** | **%9** | **%37** | %77 |
| dobutamin (eğitilmemiş) | %116 | %128 | %118 | %110 | %121 |
| digoksin (eğitilmemiş + doz çok düşük) | %99 | %100 | %100 | %100 | %99 |

Beta blokerde gerçek-hasta performansı sentetik kümedekiyle aynı sınıfta,
**EDV'de daha da iyi** (%37 vs sentetikte %87). Dobutamin/digoksinde model
persistence'ın ALTINDA — ama bu YENİ bir bulgu değil, proje bunu zaten
biliyor ve Streamlit'te `assess_drug` ilaç-kapsam uyarısıyla açıkça
uyarıyor. Buradaki katkı, aynı olguyu DOĞRU fizik ve DOĞRU okumayla
teyit etmek.

#### Sonuç 2: topluluk kazancı gerçek hastalarda da var — ama alan alan

Beta bloker, 6 gerçek hasta, topluluk (3 tohum + canlı) vs canlı jepa21:

| Alan | canlı jepa21 | TOPLULUK | değişim | kaç hastada kazandı |
|---|---|---|---|---|
| **Nabız** | 0.1992 (%9) | **0.0968 (%4)** | **−%51.4** | **6/6** |
| EF | 0.0931 (%21) | 0.0846 (%19) | −%9.1 | 4/6 |
| ESV | 0.2376 (%77) | 0.2225 (%72) | −%6.4 | 5/6 |
| CO | 0.0236 (%27) | 0.0242 (%28) | +%2.4 | 0/6 |
| **EDV** | 0.2229 (%37) | 0.2484 (%41) | **+%11.5 KÖTÜ** | 1/6 |

Nabızda hata **yarıya iniyor ve 6/6 gerçek hastada tutarlı** — sentetik
kümedeki −%24'ten daha da büyük. Ama EDV'de %11.5 KÖTÜLEŞME var (1/6),
CO'da 0/6. **Yani gerçek hastalarda topluluk 5/5 kazanç DEĞİL, 3 kazanç
2 kayıp.**

#### Mekanizma yine tutarlı

`faz32`'nin kuralı ("kazanç, hatanın gürültü payıyla orantılı") burada da
tutuyor: dobutamin/digoksinde hata neredeyse tamamen YANLILIK (dağılım
kayması) olduğu için topluluk kazancı ~%0 (−%0.0 … −%1.4). Nabızda ise
gürültü payı en yüksek olduğu için kazanç en büyük. Mekanizma, kazancın
NEREDE olacağını önceden doğru söylüyor.

#### Dürüst hüküm

* Topluluk, **nabız** için gerçek hastalarda güçlü ve tutarlı bir kazanç
  (−%51, 6/6). Nabız klinikte en çok izlenen değişken.
* **EDV'de gerçek hastalarda geriletiyor** (+%11.5). Sentetik kümede
  −%5.6 kazandırıyordu — bu, sentetik/gerçek transferinin alan bazında
  farklılaştığının somut örneği.
* Dolayısıyla "topluluğu aç, 5 alanda birden kazan" ÖNERİLMEZ. Savunulabilir
  öneri: **alan-seçici topluluk** — nabız (ve muhtemelen EF/ESV) için
  topluluk, EDV/CO için tek model. Bu, mimari değişiklik gerektirmez,
  yalnızca okuma katmanında hangi alanın nereden geleceğine karar vermektir.
  DOĞRULANMADI — 6 hastada ölçüldü, benimseme öncesi daha geniş sınav ister.

#### Alan-seçici topluluk POST-HOC değil — önceden seçilebiliyor

"EDV'de topluluk açma" önerisi test sonucuna bakıp seçilseydi geçersiz
olurdu. Sınandı: `faz32`'nin SENTETİK veride ölçtüğü gürültü payı, GERÇEK
hastalarda hangi alanda kazanılacağını önceden söylüyor mu?

| Alan | sentetik gürültü payı | gerçek hasta kazancı |
|---|---|---|
| Nabız | %50.8 | **−%51.4** |
| EF | %6.2 | **−%9.1** |
| EDV | %4.4 | +%11.5 |
| CO | %2.1 | +%2.4 |
| ESV | %1.0 | −%6.4 |

Sıra korelasyonu **+0.60**; ilk iki alan (nabız, EF) tam doğru. **"Gürültü
payı > %5 olan alanlarda topluluk aç"** kuralı — sentetik veriden ÖNCEDEN
türetilebilen bir kural — yalnızca nabız ve EF'i seçerdi ve ikisi de gerçek
hastalarda kazandı, kaybeden hiçbir alan seçilmezdi. Eşiğin altındaki
alanlarda (EDV, CO, ESV) kural zaten "tek model kullan" der.

Yani alan-seçici topluluk, test sonucuna bakılarak değil, ÖLÇÜLEBİLİR bir
büyüklüğe (gürültü payı) dayanarak kurulabilir. Yine de 6 hastalık bir
sınavdır; benimseme öncesi daha geniş doğrulama ister.

#### ⚠️ MUTLAK ÖLÇEK KONTROLÜ — yüzdeler yanıltıcı, kazanç klinik olarak ihmal edilebilir

Yukarıdaki tüm yüzdeler GÖRECELİ. Mutlak klinik birimlerde (beta bloker,
6 gerçek hasta, 40 dakikalık pencere):

| Alan | ilacın toplam etkisi* | canlı model hatası | topluluk | **mutlak kazanç** |
|---|---|---|---|---|
| Nabız | 2.27 atım/dk | 0.199 | 0.097 | **0.10 atım/dk** |
| EF | 0.45 % puan | 0.093 | 0.085 | 0.009 % puan |
| ESV | 0.31 mL | 0.238 | 0.223 | 0.015 mL |
| EDV | 0.60 mL | 0.223 | 0.248 | −0.026 mL |
| CO | 0.087 L/dk | 0.0236 | 0.0242 | −0.0006 L/dk |

\* persistence hatası = "hiç değişme" tahmininin hatası ≈ ilacın pencere
boyunca yaptığı değişimin ortalama büyüklüğü.

**Nabızdaki "−%51.4" kazancın mutlak karşılığı 0.10 atım/dakikadır** --
klinik nabız ölçümünün çözünürlüğünün (en iyi ihtimalle ±1 atım/dk) on
katı altında. Aynı şekilde EF'te 0.009 puan, EDV'de 0.026 mL.

Bunun iki sonucu var:

1. **Model kalitesi ölçütü olarak bulgu geçerli** (tutarlı, mekanizması
   kanıtlı, 6/6 hastada aynı yön). Bir sonraki mimari denemesi bu tabana
   göre ölçülmeli.
2. **Klinik kazanç olarak ihmal edilebilir.** Topluluğu "hastaya daha iyi
   tahmin" diye sunmak yanıltıcı olur. Dürüst sunum: "aynı modelden 3 tohum
   ortalayınca artık hata, zaten klinik gürültünün altında olan seviyeden
   daha da aşağı iniyor."

**Daha genel uyarı (paper için önemli):** bu benchmark'ta varsayılan
dozlar, 40 dakikada yalnızca ~2.3 atım/dk ve ~0.45 EF puanlık değişim
üretiyor (esmolol pik konsantrasyonu EC50'nin ~%22'si). Böyle küçük bir
sinyalde "persistence'ın %9'u" gibi oranlar çarpıcı görünür ama mutlak
farklar ölçüm gürültüsünün altındadır. **Modelin klinik değeri, ancak
gerçekten belirgin hemodinamik değişim üreten doz/senaryolarda
sınandığında anlaşılır** -- bu, mevcut değerlendirme setinin kapatılmamış
bir açığı.

#### `faz39` DÜZELTMESİ: model, etki büyüdükçe GÖRECELİ OLARAK DA İYİLEŞİYOR

Yukarıdaki "mutlak ölçek" uyarısı, "o zaman büyük dozlarda ne olacağını
bilmiyoruz" endişesini doğurdu. Ölçüldü (v3_lag test kümesi, trajectory'ler
etki büyüklüğüne -- yani persistence hatasına -- göre çeyreklere ayrıldı):

| Alan | en KÜÇÜK etkili çeyrek | en BÜYÜK etkili çeyrek |
|---|---|---|
| Nabız | persistence'ın %121'i | **%6** |
| EF | %652 | **%28** |
| EDV | %334 | **%69** |
| ESV | %824 | **%64** |
| CO | %74 | **%40** |

`r(etki, göreli hata)` beş alanda da NEGATİF (−0.24 … −0.51). Yani model,
ilaç gerçekten bir şey yaptıkça göreli olarak DAHA İYİ oluyor; kötü olduğu
yer, ilacın hemen hiçbir şey yapmadığı trajectory'ler -- ki orada zaten
"hiç değişme" doğru cevaptır ve model yalnızca gürültü ekler.

**İki sonuç:**

1. **Toplam ortalamalar modeli OLDUĞUNDAN KÖTÜ gösteriyor.** Raporlanan
   "persistence'ın %36'sı / %87'si" gibi sayılar, etkisiz trajectory'lerin
   çektiği ortalamalar. Klinik olarak anlamlı rejimde (büyük etki) model
   EF'te %28, nabızda %6, EDV'de %69.
2. Dolayısıyla "mutlak kazanç 0.1 atım/dk" uyarısı hâlâ geçerli ama
   "model yalnızca küçük etkilerde iyi" endişesi ÇÜRÜDÜ -- tam tersi
   doğru. Değerlendirme setinin açığı, büyük etkilerin AZ TEMSİL
   EDİLMESİ; modelin o rejimde bozulması değil.

Topluluk kazancı etki büyüklüğüyle sistematik değişmiyor
(`r(etki, kazanç)` = −0.37 … +0.26); nabızda en büyük etkili çeyrekte bile
−%29.8 kazanç var.

Bu bulgu bağımsız olarak v5 verisinde de (285 test trajectory) tekrarlandı:
`r(etki, göreli hata)` = −0.21 (EF), −0.30 (CO), −0.54 (nabız), −0.23 (EDV),
−0.18 (ESV) -- beş alanda da negatif, v3_lag'dekiyle aynı büyüklükte.


### `faz23` — hasta bilgisini DİNAMİĞE değil OKUMAYA (decoder) vermek

Şimdiye kadarki dört hasta-koşullandırma denemesi de DİNAMİĞE dokunmuştu
(encoder ya da tahminci) ve dördü de başarısız oldu. Bu deney farklı bir
yere dokundu: dinamik (encoder + tahminci + α + rollout) AYNEN KALIYOR,
yalnızca decoder -- "bu embedding değişimi BU hastada kaç mL/atım eder"
eşlemesi -- hastaya göre kalibre ediliyor.

Veri v5, 3 tohum, 240 adım, üretim rejimi. `A_temel`'e göre:

| Varyant | EF | CO | Nabız | EDV | ESV |
|---|---|---|---|---|---|
| **F** çarpımsal decoder (tüm alanlar) | +%3.5 (0/3) | −%2.5 (3/3) | **+%111** (0/3) | −%2.3 (2/3) | +%2.1 (0/3) |
| **G** concat decoder (tüm alanlar) | +%43 (0/3) | +%7.5 (0/3) | **+%413** (0/3) | **−%12.5 (3/3)** | **−%6.8 (3/3)** |

**Öngörülerimin ikisi de kısmen ÇÜRÜDÜ — kayda geçiyorum:**

1. *"F, EDV ve ESV'de kazanmalı, nabızda NÖTR kalmalı."* EDV'de kazandı
   (küçük), ESV'de kaybetti, ve nabızda nötr DEĞİL **+%111 felaket** oldu.
   Ders: kovaryat sinyalinin OLMADIĞI bir alana kapasite açmak nötr değil,
   **aktif zararlı** -- model orada gürültüye uyuyor. (`faz21`'in "tahsis"
   tanısının decoder karşılığı.)
2. *"G (toplamsal/concat), F'den her yerde kötü olmalı."* Nabız/EF/CO'da
   evet, ama **EDV ve ESV'de hem F'den hem A'dan İYİ, üstelik 3/3 tutarlı.**
   Yani toplamsal biçim, kovaryat sinyalinin GERÇEKTEN olduğu alanlarda
   çarpımsal biçimden DAHA ÇOK bilgi çıkarıyor (daha ifade gücü yüksek);
   bedeli, sinyalsiz alanları yok etmesi.

**Bu ikisi birlikte net bir tasarım kuralı veriyor:** sorun BİÇİM
(çarpımsal/toplamsal) değil, **YER** -- kovaryat, sinyalin ölçüldüğü
alanlara verilmeli, ötekilere hiç gösterilmemeli. `faz16`'nın R² ölçümü
bu ayrımı zaten veriyordu (EDV +0.192, ESV +0.138, CO +0.032 vs
EF +0.016, nabız −0.002); eksik olan, o ölçümü MİMARİYE yazmaktı.

Bu kuraldan iki varyant doğdu ve ikisi de bu gece kodlandı + test edildi
(`tests/test_model_v5.py`, 24 test):

* **H** = `CovariateDecoderHead(active_fields=[edv, esv, co])` -- maske
  ÇARPIMSAL yolda.
* **I** = `MaskedConcatDecoderHead` -- maske TOPLAMSAL (concat) yolda;
  EDV/ESV/CO için `net([z, c])`, EF/nabız için ayrı bir `net(z)`.
  **G'nin sonucu I'yi işaret ediyor** (asıl kazanç toplamsal yoldan
  geliyordu), bu yüzden I öncelik sırasına alındı.

#### H'nin öğrettiği: maske SON KAZANCA değil, GÖVDEYE uygulanmalı

`H_dec_maskeli` ilk tohumda nabzı KORUYAMADI (A: 0.0515 → H: 0.1047, 2 kat
kötü) -- oysa nabız maskeliydi ve kazancı tam olarak 1'di.

Sebep yapısal: `CovariateDecoderHead`'de gövde (`self.net`, z → 5 çıktı)
**beş alan için ORTAK**. Maske yalnızca son çarpanı 1'e sabitliyor; ama
gövde, EDV/ESV/CO kayıplarından gelen gradyanlarla eğitilmeye devam ediyor
ve o gradyanlar artık kovaryat yolunun varlığında farklı. Gövde kayınca
nabız çıktısı da kayıyor. **Çıktı maskesi, alan yalıtımı SAĞLAMAZ.**

`MaskedConcatDecoderHead` (varyant I) bunu tasarımdan çözüyor: iki AYRI
gövde (`net_sinyalli` = [z,c] → EDV/ESV/CO, `net_sinyalsiz` = z → EF/nabız).
EF/nabız çıktıları kovaryat yolundan gelen hiçbir parametreyi paylaşmıyor.

**ÖNGÖRÜ (I'nin sonucu görülmeden yazıldı):** I, nabız ve EF'i H'nin
koruyamadığı biçimde koruyacak (A_temel'e yakın kalacak), EDV/ESV'de ise
G'nin kazancının bir kısmını taşıyacak. Tam korunma BEKLENMİYOR, çünkü
encoder hâlâ paylaşılıyor ve o da tüm alanların gradyanını alıyor --
ama H'ye göre belirgin fark olmalı. Fark çıkmazsa "gövde paylaşımı"
açıklaması YANLIŞ demektir.

#### `faz23` devamı: I / J / K -- "kovaryatı sinyalin OLDUĞU yere ver" kuralının uygulanması

| Varyant | EF | CO | Nabız | EDV | ESV |
|---|---|---|---|---|---|
| **G** tam concat | +%43 (0/3) | +%7.7 (0/3) | +%413 (0/3) | −%12.4 (3/3) | −%6.8 (3/3) |
| **I** maskeli concat (ayrı gövde) | +%2.3 (2/3) | +%6.0 (1/3) | +%183 (0/3) | **−%18.7 (3/3)** | **−%9.9 (3/3)** |

**I, G'yi her yönden iyileştirdi:** ayrı gövde EF hasarını +%43'ten +%2.3'e,
nabız hasarını +%413'ten +%183'e indirdi VE aynı anda EDV/ESV kazancını
BÜYÜTTÜ (−%12.4 → −%18.7, −%6.8 → −%9.9). Yani gövde ayırmak yalnızca
hasarı azaltmıyor, kovaryat dalının kendi işini daha iyi yapmasını da
sağlıyor (artık EF/nabız kayıplarıyla çekişmiyor).

**AMA benimseme eşiğini GEÇMİYOR, iki nedenle:**

1. **Nabız hâlâ 3 kat kötü** (+%183, 0/3). Hipotez: kalan sızıntı
   PAYLAŞILAN ENCODER'dan -- EDV/ESV decoder kaybının gradyanı encoder'ı
   değiştiriyor, değişen encoder nabız çıkışını kaydırıyor. Nabız hasarı
   tohumlar arasında çok oynak (0.0813 / 0.2104 / 0.0996), bu da dolaylı
   bir yolla tutarlı.
2. **Cliff's δ POZİTİF** (EDV +0.067, ESV +0.081) -- ortalama %18.7
   iyileşse de İKİLİ ÜSTÜNLÜK yok. Yani kazanç birkaç trajectory'de
   yoğunlaşıyor, tipik trajectory biraz kötüleşiyor. Bu, `faz17`'de
   `B_hasta_kazanci` için ölçülen "YENİDEN DAĞITIMCI kazanç" örüntüsünün
   aynısı (bkz. EK 4) ve projenin mevcut eşiği bu sınıf iyileşmeyi
   YAPISAL OLARAK geçirmez.

Bu iki sorunu hedefleyen iki varyant daha kodlandı ve test edildi
(`tests/test_model_v5.py`, 25 test):

* **J** = kovaryat YALNIZCA EDV/ESV'ye (CO çıkarıldı -- I'de CO %6 kötüleşti
  ve CO'nun kovaryat sinyali zaten en zayıfı, +0.032 R²).
* **K** = J + `embedding_detach=True`: kovaryat dalına giren z'nin gradyanı
  KESİLİR, böylece EDV/ESV kaybı encoder'ı hiç değiştiremez. Nabız
  sızıntısı hipotezinin DOĞRUDAN sınavı. Bedeli: EDV/ESV kaybı artık
  temsili şekillendiremez, kazanç azalabilir -- takas ölçülüyor.

#### ⭐ I'nin kazancı NEREDE: benimseme eşiğinin ölçtüğü şey yanlış olabilir

`I`'nin pozitif Cliff δ'sı (eşiği geçememesi) araştırıldı: kazanç hangi
trajectory'lerde? Trajectory'ler etki büyüklüğüne (persistence hatasına)
göre çeyreklere ayrıldı:

| Alan | r(etki, I kazancı) | en KÜÇÜK etkili çeyrek | en BÜYÜK etkili çeyrek |
|---|---|---|---|
| EDV | **−0.592** | +%62 KÖTÜ | **−%28.6 İYİ** |
| ESV | **−0.544** | +%49 KÖTÜ | **−%19.7 İYİ** |
| Nabız | +0.964 | −%14 iyi | +%235 kötü |

**I'nin EDV/ESV kazancı, ilacın GERÇEKTEN belirgin etki yaptığı vakalarda
yoğunlaşıyor** (büyük-etki çeyreğinde −%28.6 ve −%19.7). Kaybettiği yer,
ilacın neredeyse hiçbir şey yapmadığı trajectory'ler -- ki orada "değişme
yok" zaten doğru cevaptır ve ek kovaryat kapasitesi yalnızca gürültü ekler.

**Bu, pozitif Cliff δ'yı tamamen açıklıyor ve bir ÖLÇÜT SORUNU ortaya
çıkarıyor:** Cliff's δ, ilacın hiçbir şey yapmadığı bir trajectory'yi
belirgin hemodinamik değişim üreten bir trajectory'yle AYNI AĞIRLIKTA
sayar. Mutlak hatada büyük-etkili vakalar baskın olduğu için ortalama
iyileşir; ikili üstünlük sayımında ise küçük-etkili çoğunluk kazanır ve
δ pozitif çıkar.

**Sonuç -- projenin değerlendirme yöntemine dair üçüncü uyarı (ilk ikisi:
`faz25` tohum kırılganlığı, `faz36` sentetik/gerçek farkı):** benimseme
eşiği, klinik olarak önemsiz trajectory'lerin etkisini sınırlamıyor. Bu
sınıf iyileşmeler (büyük etkide kazan, sıfır etkide kaybet) mevcut eşikle
YAPISAL OLARAK reddedilir -- ama reddedilen şey tam da klinik olarak
değerli olan olabilir.

**Öneri (uygulanmadı, karar kullanıcıya ait):** benimseme ölçütüne
etki-ağırlıklı bir varyant eklensin -- ör. Cliff's δ yalnızca üst iki
etki çeyreğinde hesaplansın, ya da hata ölçütü etki büyüklüğüyle
normalize edilsin. `faz39`/`faz23` betikleri bunu hesaplayacak veriyi
zaten üretiyor.

**Somut ve uygulanabilir dağıtım kuralı:** etki büyüklüğü doz/konsantrasyondan
ÖNCEDEN kestirilebilir olduğu için, "yüksek doz → EDV/ESV'yi I'dan oku,
düşük doz → A'dan oku" biçiminde bir geçiş kurulabilir. DOĞRULANMADI.

#### J: kovaryat YALNIZCA EDV/ESV'ye -- gecenin en iyi mimari sonucu

`I`'de CO %6 kötüleşmişti ve CO'nun kovaryat sinyali zaten en zayıfıydı
(+0.032 R²). J, CO'yu kovaryat grubundan çıkarıyor. Sonuç, I'yi HER
alanda geçti:

| Alan | A_temel | I | **J** | J değişim | yön | Cliff δ |
|---|---|---|---|---|---|---|
| **EDV** | 0.1372 | 0.1116 | **0.1027** | **−%25.2** | **3/3** | **−0.018** |
| **ESV** | 0.1263 | 0.1138 | **0.1051** | **−%16.8** | **3/3** | +0.038 |
| CO | 0.0159 | 0.0168 | 0.0160 | +%0.8 | 1/3 | +0.024 |
| EF | 0.0457 | 0.0468 | 0.0522 | +%14.2 | 1/3 | +0.099 |
| Nabız | 0.0460 | 0.1304 | 0.0715 | +%55.4 | 0/3 | +0.329 |

Kovaryat grubunu daraltmak (EDV+ESV+CO → EDV+ESV) her şeyi iyileştirdi:
EDV kazancı −%18.7 → **−%25.2**, ESV −%9.9 → **−%16.8**, nabız hasarı
+%183 → +%55, CO düzeldi. **Ve EDV'de Cliff δ ilk kez NEGATİFE döndü**
(+0.067 → −0.018) -- yani kazanç artık yalnızca ortalamada değil, ikili
üstünlükte de var (küçük olsa da).

Örüntü net ve tekrarlanabilir: **kovaryat grubunu, sinyalin ölçüldüğü
alanlara daralttıkça hem kazanç büyüyor hem yan hasar azalıyor.**
`faz16`'nın R² tablosu (EDV +0.192, ESV +0.138 >> CO +0.032 > EF +0.016 >
nabız −0.002) bu daraltmanın haritasını zaten veriyordu.

**Kalan tek engel nabız** (+%55, 0/3). EF'teki +%14.2 tek bir aykırı
tohumdan geliyor (0.0466 / 0.0661 / 0.0439 -- `faz25`'in tohum-kırılganlığı
dersi burada da geçerli, LOO ile doğrulanmalı).

#### K (detach) -- hipotez ÇÜRÜTÜLDÜ, ama mekanizma netleşti

`I`/`J`'de kalan nabız hasarı için hipotez: "sızıntı PAYLAŞILAN ENCODER'dan;
EDV/ESV decoder kaybının gradyanı encoder'ı değiştiriyor." K, o gradyan
yolunu `detach` ile tamamen kesti.

| Alan | A_temel | J | K (detach) |
|---|---|---|---|
| EDV | 0.1372 | 0.1027 (−%25.2) | 0.1016 (−%26.0) |
| ESV | 0.1263 | 0.1051 (−%16.8) | 0.1041 (−%17.6) |
| Nabız | 0.0460 | 0.0715 (+%55.4) | 0.0701 (+%52.2) |
| EF | 0.0457 | 0.0522 (+%14.2) | 0.0520 (+%13.7) |

**Hiçbir alanda anlamlı fark yok. Hipotez ÇÜRÜDÜ.**

Ama çürütme iki şey öğretti:

1. **Nabız hasarı encoder'dan gelmiyor.** Geriye tek aday kalıyor: decoder'ı
   BÖLMENİN kendisi. `A_temel`'de decoder TEK MLP'dir ve beş çıkış ortak
   gizli katmanı paylaşır; I/J/K'da EF/nabız ayrı, 2-çıkışlı bir başlıktadır.
   Nabız, A'daki paylaşımdan (çok-görevli düzenlileştirme) fayda görüyor
   olabilir. **Bu bir KARIŞTIRICI (confound): şimdiye kadar "kovaryat
   nabza zarar veriyor" diye okuduğumuz şey, "decoder'ı bölmek nabza zarar
   veriyor" olabilir.** Varyant **L** (aynı bölme, kovaryat YOK) bunu
   ayırmak için kodlandı ve koşuyor.
2. **EDV/ESV kazancı da encoder'dan gelmiyor** -- detach kazancı azaltmadı.
   Yani kazanç, kovaryatın DECODER GİRDİSİNDE olmasından doğuyor; kovaryat
   kaybının temsili yeniden şekillendirmesinden değil. Bu, kazancın ucuz ve
   yerel olduğu anlamına gelir: temsili hiç değiştirmeden elde ediliyor.

#### ⭐⭐ L (karıştırıcı kontrolü) -- gecenin en temiz ayrıştırması

`L` = J ile AYNI bölme, ama kovaryat YOK. Böylece "bölmenin etkisi" ile
"kovaryatın etkisi" ayrılıyor. 3 tohum, v5:

| Alan | A_temel | **L (sadece bölme)** | J (bölme+kovaryat) | **kovaryatın NET katkısı (J−L)** |
|---|---|---|---|---|
| Nabız | 0.0460 | **0.0735 (+%59.7, 0/3)** | 0.0715 (+%55.4) | **−%2.7** |
| EDV | 0.1372 | 0.1460 (+%6.4, 1/3) | 0.1027 (−%25.2) | **−%29.7** |
| ESV | 0.1263 | 0.1277 (+%1.1, 1/3) | 0.1051 (−%16.8) | **−%17.7** |
| EF | 0.0457 | 0.0489 (+%7.1, 1/3) | 0.0522 (+%14.2) | +%6.6 |
| CO | 0.0159 | 0.0157 (−%0.7, 2/3) | 0.0160 (+%0.8) | +%1.6 |

**ÜÇ KESİN SONUÇ:**

1. **Nabzı bozan şey KOVARYAT DEĞİL, decoder'ı BÖLMEK.** L, hiç kovaryat
   kullanmadan nabzı +%59.7 bozdu (3/3). Kovaryat eklemek bu hasarı
   hafifçe AZALTIYOR (−%2.7). `A_temel`'de decoder tek MLP'dir ve beş çıkış
   ortak gizli katmanı paylaşır; nabız bu çok-görevli paylaşımdan fayda
   görüyor.
2. **Bölme tek başına EDV/ESV'de kazanç vermiyor** (+%6.4 / +%1.1, yani
   hafif kötü).
3. **EDV/ESV kazancının TAMAMI kovaryattan geliyor:** −%29.7 ve −%17.7.

**Bu, I/J/K'nın tüm okumasını düzeltiyor.** "Kovaryat nabza zarar veriyor"
sonucu KARIŞTIRICIYDI. Doğru tablo: kovaryat EDV/ESV'ye büyük kazanç
veriyor ve nabza zararsız; zarar tamamen mimari bölmeden geliyordu.

**Ama dikkat -- F/H farklı bir mekanizmayla nabzı bozmuştu.** F
(`CovariateDecoderHead`, ÇARPIMSAL, PAYLAŞILAN gövde) nabzı +%111 bozdu ve
orada bölme yoktu. Yani iki AYRI hasar yolu var:
  * ÇARPIMSAL kazancı sinyalsiz alana uygulamak (F) -> o alanın çıkışını
    hastaya bağlı bir katsayıyla çarpar, saf gürültü ekler.
  * Decoder'ı BÖLMEK (L) -> çok-görevli paylaşımı yok eder.

**M** (`SharedTrunkCovariateDecoderHead`) ikisinden de kaçınacak biçimde
tasarlandı: `A_temel`'in paylaşılan gövdesi AYNEN korunur (bölme yok) ve
kovaryat yalnızca EDV/ESV çıkışına EK bir düzeltme olarak girer (çarpım
yok, sinyalsiz alan hiç dokunulmaz). İlklendirmede `DecoderHead` ile
BİREBİR denk. Koşuyor.

#### ⭐ M -- benimseme ölçütlerini geçen İLK varyant (EDV'de)

`M_paylasilan_govde` = `A_temel`'in PAYLAŞILAN decoder gövdesi + yalnızca
EDV/ESV çıkışına EK (toplamsal, sıfır-ilklendirilmiş) kovaryat düzeltmesi.
Bölme YOK, çarpım YOK, sinyalsiz alanlara dokunma YOK.

3 tohum, v5, `faz25`'in dersi gereği LOO ve medyan-tohum da raporlanıyor:

| Alan | değişim | yön | medyan tohum | LOO aralığı | Cliff δ |
|---|---|---|---|---|---|
| **EDV** | **−%7.3** | **3/3** | −%7.9 | **−9.9 … −5.8%** | **−0.085** |
| EF | −%3.6 | 2/3 | −%7.2 | −6.5 … −1.7% | −0.027 |
| Nabız | +%50.2 | 2/3 | **−%23.0** | −26.5 … **+101.5%** | +0.113 |
| ESV | −%1.1 | 2/3 | −%0.1 | −2.3 … +0.7% | +0.059 |
| CO | +%0.1 | 2/3 | +%0.8 | −0.2 … +0.4% | +0.008 |

**EDV, bu gecenin projenin benimseme ölçütlerini geçen İLK sonucu:**
3/3 aynı yön + LOO aralığı hiç işaret değiştirmiyor + Cliff δ NEGATİF
(−0.085). Etki büyüklüğü mütevazı (−%7.3) ama sağlam.

**Nabızdaki +%50.2 GERÇEK DEĞİL:** tamamen seed0'dan geliyor
(0.1438 vs diğer ikisi 0.0397 / 0.0239). Medyan tohum −%23.0 ve LOO
aralığı −%26.5 ile +%101.5 arasında -- yani işaret bile belirsiz. M'in
nabza güvenilir bir zararı YOK. (Bu, `faz25`'in "3 tohumla nabızda karar
verilemez" dersinin doğrudan uygulanması; ortalamaya bakılsaydı yanlış
sonuca varılırdı.)

**J vs M -- takas:**

| | EDV kazancı | nabız hasarı | benimseme |
|---|---|---|---|
| **J** (ayrı gövde + kovaryat) | **−%25.2** (3/3) | +%55.4, **0/3 tutarlı** | geçmez (nabız) |
| **M** (paylaşılan gövde + ek düzeltme) | −%7.3 (3/3, δ<0) | belirsiz (medyan −%23) | **EDV'de GEÇER** |

J daha büyük kazanç veriyor ama bedeli gerçek; M küçük ama temiz.
Nabzı kesinleştirmek için M'e 3 ek tohum (3-5) kuyruğa alındı.


### ⭐⭐⭐ `faz29` — topluluk, projenin KENDİ benimseme eşiğini GEÇTİ

Topluluk iddiasının en zayıf noktası şuydu: bir topluluğun "tohumu" yoktur,
dolayısıyla "3 tohumun 3'ünde de aynı yön" ölçütü uygulanamıyordu. Çözüm:
6 bağımsız tohumla İKİ AYRIK topluluk kur -- {0,1,2} ve {3,4,5}. Hiçbir
model iki grupta birden yer almaz, yani ikisi gerçek bağımsız tekrardır.

v5, 285 test trajectory, 240 adım, ÜRETİM okuması:

| Alan | üyelerin ort. MAE | TOPLULUK MAE | değişim | yön | Cliff δ | HÜKÜM |
|---|---|---|---|---|---|---|
| **Nabız** | 0.0442 / 0.0685 | 0.0355 / 0.0588 | **−%16.3** | **2/2** | **−0.127** | **GEÇTİ** |
| **EDV** | 0.1297 / 0.1415 | 0.1272 / 0.1343 | **−%3.6** | **2/2** | **−0.022** | **GEÇTİ** |
| **EF** | 0.0432 / 0.0525 | 0.0423 / 0.0507 | **−%2.8** | **2/2** | **−0.040** | **GEÇTİ** |
| **ESV** | 0.1300 / 0.1316 | 0.1274 / 0.1299 | **−%1.7** | **2/2** | **−0.006** | **GEÇTİ** |
| CO | 0.0161 / 0.0161 | 0.0161 / 0.0161 | −%0.2 | 2/2 | −0.000 | sınırda |

**Beş alanın dördü, Cliff δ NEGATİF olarak eşiği geçiyor.** Bu, bu gecenin
(ve önceki gecenin) TEK eşik-geçen sonucu. Üstelik hiçbir mimari değişiklik,
hiçbir yeni eğitim gerektirmiyor -- yalnızca zaten eğitilmiş tohumları
birlikte kullanmak.

#### Ölçek eğrisi: kaç tohum?

| üye | EF | CO | Nabız | EDV | ESV |
|---|---|---|---|---|---|
| 2 | −%3.4 | −%0.1 | −%16.1 | −%2.5 | −%0.8 |
| **3** | **−%6.7** | −%0.1 | **−%24.3** | **−%3.7** | −%1.7 |
| 4 | −%7.0 | −%0.2 | −%27.8 | −%4.0 | −%1.8 |
| 6 | −%7.7 | −%0.2 | −%32.4 | −%4.6 | −%1.9 |

EF/EDV/ESV 3-4 üyede doyuyor; yalnızca nabız 6'ya kadar kazanmaya devam
ediyor. **Pratik öneri: 3 tohum kazancın çoğunu verir; nabız kritikse 6.**

#### Üye seçimi gerekli mi? HAYIR

TEST kümesinde en iyi alt kümeyi seçmek (gerçekte yapılamaz, bir TAVAN'dır)
3 üyede nabızda %16.9 kazandırıyor, ama 5 üyede bu %9.9'a düşüyor. Yani
**üye seçmeye uğraşmak yerine üye eklemek daha etkili ve risksiz.**

#### ÖNEMLİ yan gözlem: A_temel'in kendi tohum oynaklığı 3 tohumla göründüğünden BÜYÜK

Yeni tohumlar (3,4,5) baştaki üçünden belirgin farklı çıktı:

| tohum | EF | Nabız | EDV |
|---|---|---|---|
| 0,1,2 | 0.0465 / 0.0430 / 0.0476 | 0.0515 / 0.0549 / 0.0317 | 0.1366 / 0.1351 / 0.1399 |
| 3,4,5 | 0.0469 / **0.0784** / 0.0604 | 0.0450 / **0.1155** / 0.0663 | **0.1614** / 0.1279 / **0.1618** |

seed4 EF'te 0.0784 (ilk üçün en kötüsünün 1.6 katı), seed3/5 EDV'de 0.16
(ilk üçün ~1.2 katı). **Bu, gece boyunca yapılan tüm "varyant X, A'dan
%Y kötü" kıyaslarının 3-tohumlu bir temele dayandığı ve o temelin
sanıldığından oynak olduğu anlamına gelir.** `faz25`'in dersi burada da
geçerli: bu projede 3 tohum, özellikle EF ve nabızda, karar için yetersiz.


---

## EK 5 ÖZET — 9 Eylül gecesi ne bulundu, ne yapılmalı

### Kanıtlanmış ve BENİMSENEBİLİR (tek sonuç)

**Tohum topluluğu (seed ensemble).** Aynı tarifle eğitilmiş 3 checkpoint'in
tahminlerini FİZİKSEL BİRİMDE ortalamak. `faz29`'un ayrık-grup sınavında
5 alanın 4'ünde eşiği GEÇTİ (nabız −%16.3, EF −%2.8, EDV −%3.6, ESV −%1.7;
hepsi 2/2 yön, hepsi Cliff δ negatif). Üretim checkpoint'lerinde
(`dynamics_jepa3_v3lag_delta_seed{0,1,2}`) nabız −%24.4, EDV −%5.6.

* Mekanizma kanıtlı (`faz32`: yanlılık/varyans; 4 bağımsız koşumda sıra
  korelasyonu +0.80…+0.90).
* Rakip açıklama çürütüldü (`faz33`: küçültme).
* "En iyi tohumu seç" alternatifi UYGULANAMAZ (`faz27`: val_loss 5 alanın
  4'ünde yanlış tohumu seçiyor).
* Gerçek hastalarda beta blokerde nabız −%51.4 (6/6 hasta), ama EDV +%11.5
  KÖTÜ (`faz36`) -- yani gerçek hastada 5/5 değil, 3 kazanç 2 kayıp.
* **Mutlak kazanç klinik olarak ihmal edilebilir** (nabızda 0.10 atım/dk).
  Model kalitesi ölçütü olarak geçerli, klinik iddia olarak DEĞİL.
* Maliyet: rollout 3× (0.059 sn → 0.18 sn), CircAdapt'e göre hızlanma
  98.7× → ~79×. Kod: `src/worldmodel/learned_dynamics/topluluk.py`
  (13 test). **`streamlit_app.py`'ye BİLEREK dokunulmadı** (o dosyada başka
  bir oturumun değişiklikleri var; çakışma riski alınmadı).

### Umut verici ama HENÜZ benimsenemez

**M** (`SharedTrunkCovariateDecoderHead`): EDV −%7.3, 3/3, LOO kararlı,
Cliff δ −0.085. Nabız belirsiz (medyan tohum −%23 ama bir tohum +%179);
3 ek tohumla kesinleştiriliyor.

**J** (`MaskedConcatDecoderHead`, yalnız EDV/ESV): EDV −%25.2, ESV −%16.8
(3/3) ama nabız +%55.4 (0/3, GERÇEK hasar).

### Çürütülenler (bu gece)

| Fikir | Sonuç |
|---|---|
| Çarpımsal decoder kazancı, tüm alanlar (F) | nabız +%111 |
| Concat decoder, tüm alanlar (G) | EDV/ESV kazanıyor ama nabız +%413 |
| Çıktı maskesi ile alan yalıtımı (H) | maske gövdeyi korumuyor, nabız +%72 |
| Encoder gradyanını kesmek (K) | hiçbir alanda fark yok -- hipotez çürüdü |
| Epoch/snapshot topluluğu (`faz34`) | tohum topluluğunun ucuz ikamesi DEĞİL |
| "Topluluk sadece küçültüyor" (`faz33`) | çürütüldü, en iyi λ yetişemiyor |

### Yöntem uyarıları (üçü de ölçüldü)

1. **`faz25`:** geçmiş sonuçların %12'si tohum seçimine duyarlı. Ortalama
   yanında **medyan tohum ve LOO aralığı** raporlanmalı. Bu gece bu mercek
   iki kez yanlış sonucu önledi (M'in nabzı, `faz24`'te B'nin EF'i).
2. **`faz36`:** benchmark betiği (`real_patient_benchmark.py`) üretim
   modelini YANLIŞ fizik ve YANLIŞ okumayla ölçüyordu -- düzeltilmiş
   sürümü `scripts/faz36_gercek_hasta_topluluk.py`.
3. **`faz23`/`faz39`:** Cliff δ, ilacın hiçbir şey yapmadığı trajectory'yi
   belirgin etki yapanla aynı ağırlıkta sayıyor; "büyük etkide kazan,
   sıfır etkide kaybet" sınıfı iyileşmeler yapısal olarak reddediliyor.

### SIRADAKİ İŞ (öncelik sırasıyla)

1. **Topluluğu Streamlit'e bağla** (kod ve testler hazır, karar kullanıcının).
   Öneri: 3 üye, ortalama; nabız kritikse 6 üye.
2. **M'in nabzını kesinleştir** -- 6 tohumla tekrar (koşuyor / bitmediyse
   `--variants M_paylasilan_govde --seeds 3 4 5`).
3. **M ve J'yi v3_lag'de tekrarla** (ikinci veri seti doğrulaması yapılmadı).
4. **M'i gerçek hastalarda ölç** (`faz36` artık kovaryat-decoder'ları
   destekliyor).
5. **Benimseme ölçütüne etki-ağırlıklı varyant ekle** (`faz39` verisi hazır).
6. lr taraması (3e-6, 5e-6) -- bu gece sıraya alındı ama daha yüksek
   öncelikli işler yüzünden koşturulmadı.


### ⭐⭐⭐ SON ÖLÇÜM: M + topluluk BİRLEŞİYOR (`faz47`)

Gecenin iki bağımsız bulgusu (mimari: M, ve yöntem: tohum topluluğu)
birlikte ölçüldü. v5, 6 tohum, üretim okuması, 285 test trajectory:

| Yapılandırma | EF | CO | Nabız | EDV | ESV |
|---|---|---|---|---|---|
| A_temel tek model | 0.0478 | 0.0161 | 0.0564 | 0.1356 | 0.1308 |
| A_temel 6'lı topluluk | 0.0442 | 0.0161 | 0.0381 | 0.1294 | 0.1284 |
| M tek model | 0.0483 | 0.0161 | 0.0585 | 0.1307 | 0.1260 |
| **M 6'lı topluluk** | **0.0434** | 0.0161 | **0.0208** | **0.1166** | **0.1162** |

**Canlı tariften (A_temel tek model) M+topluluğa:**
nabız **−%63.1**, EDV **−%14.0**, ESV **−%11.2**, EF **−%9.2**, CO ~0.

İki bulgu birbirini engellemiyor, üst üste biniyor. Dahası **M topluluktan
A'dan DAHA ÇOK fayda görüyor** (nabızda −%64.5 vs −%32.4; EDV'de −%10.8 vs
−%4.6): M'in yanlılığı daha düşük, varyansı daha yüksek -- ve topluluk tam
olarak varyansı siler (`faz32` mekanizması). İkisi birbirini tamamlıyor.

**DİKKAT -- bu sayılar SENTETİK test kümesinden.** `faz36` gösterdi ki
gerçek hastalarda topluluk kazancı alanlara göre değişiyor (nabızda
korunuyor, EDV'de tersine dönüyor). M gerçek hastalarda HİÇ ölçülmedi.
Benimseme kararı öncesi `faz36` M ile tekrar koşturulmalı (betik artık
kovaryat-decoder'ları destekliyor, `--model-dirs` ile M checkpoint'leri
verilmesi yeterli).


### ⭐⭐⭐ `faz48` — M GERÇEK HASTALARDA: kazanç da bedel de sentetikten BÜYÜK

M, 6 gerçek hastada (Docker/CircAdapt, doğru fizik + doğru D-JEPA okuması,
3 tohum A vs 3 tohum M, tek modellerin ortalaması) ölçüldü.

**beta bloker (modelin eğitildiği ilaç sınıfı):**

| Alan | A_temel | **M** | değişim | kaç hastada M kazandı |
|---|---|---|---|---|
| **ESV** | 0.2236 | **0.1481** | **−%33.8** | **6/6** |
| **EDV** | 0.1947 | **0.1512** | **−%22.3** | **5/6** |
| Nabız | 0.0869 | 0.1244 | **+%43.2** | 0/6 |
| CO | 0.0171 | 0.0208 | +%21.3 | 0/6 |
| EF | 0.0859 | 0.0903 | +%5.1 | 2/6 |

dobutamin (eğitilmemiş sınıf): tüm alanlarda fark ~%0-4 -- model orada
zaten persistence'ın altında, kovaryat düzeltmesi bir şey değiştirmiyor.
Beklenen ve zararsız.

**SENTETİK vs GERÇEK -- ikisi de kaydırıyor, ters yönlerde:**

| Alan | sentetik (v5, 6 tohum) | GERÇEK hasta (beta bloker) |
|---|---|---|
| EDV | −%10.7 (6/6) | **−%22.3** (5/6) |
| ESV | −%5.2 (4/6) | **−%33.8** (6/6) |
| Nabız | +%14.5 (4/6 M lehine, belirsiz) | **+%43.2 (0/6, TUTARLI HASAR)** |
| CO | −%0.1 | +%21.3 (0/6) |

Sentetik küme hem KAZANCI hem BEDELİ olduğundan küçük gösterdi. Özellikle
nabız: sentetikte "belirsiz" (M 6 tohumun 4'ünde daha iyiydi), gerçek
hastada 6/6 KÖTÜ. **Bu, `faz36`'nın dersinin M için de geçerli olduğunun
kanıtı: sentetik test kümesi tek başına benimseme kararına yetmez.**

#### Uygulanabilir sonuç: ALAN-SEÇİCİ okuma

M ve A_temel aynı beş alanı üretiyor. Kazanç ve bedel farklı alanlarda
olduğu için ikisini karıştırmak mümkün ve önemsiz maliyetli:

    EDV, ESV  <- M'den oku      (gerçek hastada −%22 / −%34)
    EF, CO, nabız <- A_temel'den oku   (M'in hasar verdiği alanlar)

Bu, `faz36`'da topluluk için ve `faz39`'da etki-büyüklüğü için ortaya çıkan
"alan-seçici" temasının üçüncü tekrarı. Bu projede kazançlar alan-özgü;
tek bir modeli beş alanda birden kazandırmaya çalışmak, ölçümlerin
tekrar tekrar reddettiği bir hedef.

**DOĞRULANMADI:** alan-seçici birleşim bir bütün olarak ölçülmedi (M'in
EDV/ESV'si + A'nın diğerleri), 6 hastalık örneklem küçük, ve M'in
topluluğu gerçek hastada denenmedi. Benimseme öncesi bunlar yapılmalı.

#### Alan-seçici okuma ÖLÇÜLDÜ: bedelsiz kazanç (6 gerçek hasta, beta bloker)

Decoder beş alanı BAĞIMSIZ okuduğu için, her alan istenen modelden
alınabilir; alanlar arası etkileşim yoktur. Ölçüldü:

| Alan | persistence | A_temel (canlı tarif) | **alan-seçici (EDV/ESV←M)** | değişim |
|---|---|---|---|---|
| **ESV** | 0.3089 | 0.2236 (%72) | **0.1481 (%48)** | **−%33.8** |
| **EDV** | 0.6027 | 0.1947 (%32) | **0.1512 (%25)** | **−%22.3** |
| EF | 0.4515 | 0.0859 (%19) | 0.0859 (%19) | %0.0 |
| CO | 0.0871 | 0.0171 (%20) | 0.0171 (%20) | %0.0 |
| Nabız | 2.2666 | 0.0869 (%4) | 0.0869 (%4) | %0.0 |

**Üç alanda TAM SIFIR değişim, iki alanda büyük kazanç.** M'in nabız/CO
hasarı, o alanlar M'den okunmadığı için hiç ortaya çıkmıyor.

ESV, projenin en zayıf alanıydı (bu ölçümde persistence'ın %72'si, önceki
ölçümde %77 ve bazı koşullarda %100'ün üstü). Alan-seçici okumayla **%48**.

Maliyet: iki modeli birden koşturmak (rollout 2×0.059 sn); baseline
CircAdapt çağrısı paylaşıldığı için toplam süre 0.50 → 0.56 sn, yani
CircAdapt'e göre hızlanma 98.7× → ~89×.

**YİNE DE BENİMSEME İÇİN YETERSİZ:** 6 hasta küçük bir örneklem, tek ilaç
sınıfı, ve alan-seçici birleşim ayrı tohumlarla tekrarlanmadı. Ama bu,
iki gecenin sonunda elde edilen EN GÜÇLÜ ve en doğrudan uygulanabilir
sonuçtur: gerçek hastalarda, gerçek fizikle, hiçbir alanda gerileme
olmadan ESV −%34 ve EDV −%22.


---

## EK 6 — 9 Eylül 2026 (gündüz): JEPA v6 canlıya alındı

EK 5'teki `M` mimarisi (paylaşılan gövde + EDV/ESV'ye kovaryat düzeltmesi)
ve tohum topluluğu (ensemble) bulguları, `streamlit_app.py`'ye **JEPA v6**
olarak bağlandı. Bu ek, o sürecin tamamını -- isim çakışması kararından
uçtan uca doğrulamaya -- kaydediyor.

### İsim çakışması: eski "v5" (dual-stream) ile karışmasın

`streamlit_app.py`'de commit edilmemiş, bekleyen bir değişiklik bulundu:
başka bir oturum, terk edilmiş "dual-stream encoder" mimarisini (EK 5'te
katastrofik bulunan) "JEPA v5" adıyla canlıya bağlamaya çalışmıştı. Bu işe
**dokunulmadı** (kullanıcı kararı: "eski v5'i koru, yenisine farklı isim
ver") -- yeni sistem **JEPA v6** olarak eklendi. Eski v5 (dual-stream) hâlâ
seçenekler arasında duruyor ama varsayılan DEĞİL.

### Mimari: JEPA v6 tam olarak ne çalıştırıyor

6 checkpoint, JEPA v4 (jepa21) ile **birebir aynı fizik ve D-JEPA (fark-
gömülü) tarifiyle** eğitilmiş:

* `models/faz23_v5/A_temel_seed{0,1,2}` -- JEPA v4 mimarisinin ta kendisi, 3 bağımsız tohum
* `models/faz23_v5/M_paylasilan_govde_seed{0,1,2}` -- `SharedTrunkCovariateDecoderHead`, 3 bağımsız tohum

Okuma kuralı (`JEPA_V6_M_FIELDS = ("edv", "esv")`):

```
EF, CO, nabız  <- A grubunun 3 üyesinin FİZİKSEL BİRİMDEKİ ortalaması
EDV, ESV       <- M grubunun 3 üyesinin FİZİKSEL BİRİMDEKİ ortalaması
```

`run_jepa_v6_rollout()` her üyeyi KENDİ encoder'ı ve KENDİ z-durumuyla
bağımsız yuvarlıyor (embedding uzayında ortalama YOK -- farklı tohumların
gömülü uzayları hizalı değil, bu EK 5'te vurgulanan kısıt). Fizik dispatch'i
JEPA v4 ile aynı sabitleri (`JEPA21_WINDOW_MIN`, `JEPA21_FRAME_INTERVAL_MIN`,
`JEPA21_EFFECT_LAG_TAU_S`, BSA/q0 + PFC-kapalı bayrakları) kullanıyor --
ayrı bir fizik rejimi icat edilmedi.

Değiştirilen dosyalar: `streamlit_app.py` (model yükleme bloğu, rollout
fonksiyonu, radio-buton seçeneği + yardım metni, tek-model ve çoklu-model
karşılaştırma dispatch'leri, önbellek anahtarları, etiket sözlükleri).

### Doğrulama -- dört aşamalı, her biri gerçekten çalıştırıldı

1. **Sözdizimi:** `compile()` ile hem yerelde hem Docker'da (macOS'ta
   `circadapt` bulunmadığı için asıl doğrulama Docker'da).
2. **Duman testi (sahte veri):** `/tmp/v6_smoke_test.py` -- 6 checkpoint
   gerçekten yüklendi, uydurma (CircAdapt'siz) ama yapısal olarak doğru
   241 karelik bir trajectory üzerinde tüm adımlar NaN/inf üretmeden koştu.
3. **Docker'da tam modül içe aktarma:** `klinik-pkpd-worldmodel:v4-local`
   imajında `import streamlit_app` hatasız tamamlandı; ardından
   `load_jepa_bundle()` DOĞRUDAN çağrılıp `v6_a`/`v6_m` listelerinin 3'er
   üyeyle, doğru sınıflarla (A: `DecoderHead`, M:
   `SharedTrunkCovariateDecoderHead`) yüklendiği teyit edildi.
4. **Uçtan uca, GERÇEK veriyle:** `configs/patients.yaml`'daki `hasta_a` ve
   `beta_bloker` ile GERÇEK bir CircAdapt trajectory'si (241 kare) üretilip
   hem `run_jepa_v6_rollout` hem `run_jepa21_rollout` üzerinde koşturuldu:

   | Alan | v4 (canlı, tek model) MAE | v6 MAE |
   |---|---|---|
   | EF | 0.0684 | **0.0517** |
   | CO | 0.0108 | **0.0025** |
   | Nabız | 0.1984 | **0.0498** |
   | EDV | 0.1185 | **0.0627** |
   | ESV | 0.1584 | **0.0282** |

   Bu TEK hastalık bir örnek (genelleme kanıtı değil) ama kodun doğru
   çalıştığının ve sayıların klinik olarak makul çıktığının kanıtı.

Test paketi: `243 geçti, 19 başarısız (hepsi önceden var olan macOS/
circadapt import kısıtı, bu değişiklikle ilgisiz)`.

Uygulama Docker'da `localhost:8501`'de başlatılıp health-check ile (`HTTP
200`) ve gerçek tarayıcı kullanımıyla doğrulandı.

### Kullanıcı testinde çıkan iki bulgu (canlı kullanım sırasında)

**1) "Kötü sonuç" — kullanıcı hatası, model hatası değil.** Kullanıcı bir
denemede EC50'yi (etki eşiği) yanlışlıkla kalibre edilmiş varsayılan
değerden (0.737 mg/L) 0.53654'e çekmişti. Hesaplandı: bu, aynı doz için
etkiyi Emax eğrisinin çok daha doygun/doğrusal-olmayan bölgesine kaydırıyor
-- modelin hiç görmediği bir rejim. EC50 varsayılana dönülünce sorun
kayboldu. **Ders: arayüzde EC50 slider'ının yanlışlıkla oynatılması
sessizce büyük tahmin hatasına yol açabiliyor** -- gelecekte EC50 varsayılan
değerden saptığında bir uyarı eklenmesi düşünülebilir (YAPILMADI, öneri).

**2) CircAdapt eğrisindeki "testere dişi" (sawtooth) deseni -- sayısal
artefakt, gerçek fizyoloji DEĞİL.** Kullanıcı, mavi (CircAdapt) eğrilerdeki
periyodik küçük sıçramaları sordu. Kaynağı `transient_integration.py`'de
bulundu:

```python
n_beats = max(1, round((frame_interval_min * 60.0) / model["General"]["t_cycle"]))
model.run(n_beats=n_beats, stable=False)
```

Her 10 saniyelik kare, TAM SAYI kadar kalp atımı (`n_beats`) simüle
ediyor. Nabız (`t_cycle`, bir atımın süresi) ilaç etkisiyle sürekli
değiştiği ve 10 saniyeye tam bölünmediği için, `round()` bazen yukarı
bazen aşağı yuvarlıyor -- bu, biriken küçük bir zaman kaymasının periyodik
olarak sıçramayla düzelmesine yol açıyor. Model (kırmızı eğri) bu deseni
ÜRETMİYOR çünkü bu saf bir kesikli-örnekleme artefaktı, düzgün
(smooth) konsantrasyon girdisinden öğrenilebilir bir şey değil -- model
altındaki gerçek eğilimi doğru yakalıyor, gürültüyü doğru biçimde
görmezden geliyor. **Değerlendirme: sonuç mantıklı ve doğru** -- mutlak
hatalar küçük (CO ~0.01 L/dk, EF ~0.1-0.2 puan, LVEDV ~0.2 mL), tek
dikkat çeken nokta LVEDV/LVESV'de ~20. dakikadan sonra biriken küçük bir
sapma (uzun-ufuk rollout'un bilinen sınırlaması, felaket değil).

### Sıradaki iş (güncellendi)

1. ~~JEPA v6'yı canlıya al~~ YAPILDI (bu ek).
2. M ve J'yi v3_lag'de tekrarla, alan-seçici birleşimi daha çok hasta/ilaçla
   doğrula (hâlâ yapılmadı -- yalnızca 6 hasta, tek ilaç sınıfı).
3. EC50 slider'ı için "varsayılandan sapma" uyarısı eklenmesi düşünülebilir.
4. Daha fazla veriyle eğitim (kullanıcının bir sonraki isteği, henüz
   başlanmadı).

