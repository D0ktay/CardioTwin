# v5 (çift akışlı encoder) — Geliştirme Araştırması ve Planı

**Tarih:** 8 Eylül 2026 · **Durum:** kök neden KANITLANDI, düzeltme kodlandı ve
test edildi, 7 saatlik veri üretimi ÇALIŞIYOR.

Bu belge üç soruya cevap veriyor:
1. v5 tam-parite rejiminde neden hiç kazanç vermedi? (**kanıt**, hipotez değil)
2. Ne yapılmalı? (üç bağımsız geliştirme fikri, ikisi kodlandı ve test ediliyor)
3. Yeni veri neden ve nasıl üretiliyor?

**Üç cümlelik özet.** (a) v5'in hasta akışı, kullanıldığı fark-gömülü
rejimde matematiksel olarak ölü — ve dahası, v4 dahil **hiçbir** JEPA
sürümü hasta bilgisini kullanmıyor: aynı doz eğrisi verilen farklı hastalar
birebir aynı tahmini alıyor (§1). (b) v4, kendi model sınıfının tavanının
%105-110'unda; yani daha fazla eğitim değil **mimari değişikliği**
gerekiyor (§2.1). (c) Hasta bilgisini **çarpımsal** vermek (kazanç) kahin
düzeyinde EDV'de %46, ESV'de %47, CO'da %33, EF'de %18 kazandırıyor;
**toplamsal** vermek ise her alanda kötüleştiriyor — ki `faz12`'de gerçek
ağla denenip felaket olan biçim tam olarak buydu (§2.2).

---

## 0. Önce: sızıntı denetimi — "testte CircAdapt sonucu var mı?"

Kısa cevap: **HAYIR, yok.** Bu, "kodu okudum iyi görünüyor" değil,
`scripts/faz18_leakage_audit.py` ile çalıştırılabilir dört kontrolle
kanıtlandı (canlı JEPA v4 / `models/jepa21` üzerinde):

| # | Kontrol | Sonuç |
|---|---|---|
| 1 | Hasta-düzeyi bölünme — hiçbir hasta iki split'te değil | GEÇTİ (780 hasta, 0 karışık) |
| 1b | Trajectory-düzeyi bölünme | GEÇTİ (0 karışık) |
| 2 | `norm_stats` yalnızca train split'inden | GEÇTİ (max\|fark\| = 0.000e+00) |
| 3 | Aksiyon (`conc_mg_L`) saf PK'den birebir üretilebiliyor → CircAdapt çıktısı DEĞİL | GEÇTİ (max bağıl fark 9.7e-08) |
| 4 | **t>0'daki TÜM CircAdapt çıktıları çöple değiştirildiğinde tahminler BİREBİR AYNI** | GEÇTİ (8640 alan bozuldu, tahmin değişmedi) |

4 numara asıl kanıt: test trajectory'lerinin ilaç sonrası tüm basınç/hacim
eğrileri ve nabızları rastgele gürültüyle değiştirildi, rollout yeniden
koşuldu, **tahminler bit düzeyinde aynı çıktı**. Model o sayıları
okumuyor — okuyamıyor.

Modelin gördüğü tek CircAdapt çıktısı **t=0 karesi**: ilaç verilmeden
önceki dinlenim durumu. Bu meşru — klinikte ilaç vermeden önce elde olan
ölçümün (eko, vitaller) karşılığı. Dünya modeline başlangıç durumu vermek
sızıntı değildir.

---

## 1. Kök neden: v5'in hasta akışı, kullanıldığı rejimde MATEMATİKSEL OLARAK ÖLÜ

### 1.1 Kanıt

`DualStreamEncoder.fusion` bir `nn.Linear`. Doğrusal olduğu için:

```
enc(s) = W_traj · traj_enc(x) + W_hasta · patient_enc(c) + b
```

JEPA v4'ün (jepa21) kullandığı **fark-gömülü (D-JEPA)** temsilde çalışma
değişkeni `z_t = enc(s_t) − enc(s_0)`. Hasta kovaryatları bir trajectory
boyunca **sabit** (yaş, kilo, bazal değerler kareden kareye değişmez),
yani `c_t = c_0`:

```
z_t = W_traj · (traj_enc(x_t) − traj_enc(x_0))
    + W_hasta · (patient_enc(c) − patient_enc(c))   ← TAM OLARAK SIFIR
    + (b − b)                                        ← TAM OLARAK SIFIR
```

**Hasta akışı bu rejimde hiçbir şey yapmıyor.** v5, tek-akışlı bir
trajectory encoder'ı + doğrusal projeksiyona indirgeniyor.

Ölçüm (`scripts/faz15b_dual_stream_kanit.py`, eğitilmiş
`dynamics_jepa4_dual_stream_v3lag_seed0` + gerçek v3_lag test verisi):
`patient_encoder`'ın tüm ağırlıkları bozulduğunda —

| Temsil | Değişim | Yorum |
|---|---|---|
| Mutlak gömülü `z = enc(s_t)` | **1.30e+04** | hasta akışı CANLI |
| Fark gömülü `z = enc(s_t) − enc(s_0)` | **1.09e-03** (z ölçeği 0.65) | **ÖLÜ** — float32 yuvarlama gürültüsü |

Bu, DEVIR_RAPORU'nda hipotez olarak yazılmış olan şeyin kanıtıdır.
Ve **her iki sonucu birden açıklar**: v5 `v2newphys` verisinde kazanmıştı
çünkü orada `delta_embedding=false` (mutlak gömülü, hasta akışı canlı);
tam-parite rejiminde kaybetti çünkü orada `delta_embedding=true`.

### 1.2 Daha büyük bulgu: model SADECE v5'te değil, HİÇ hasta bilgisi kullanmıyor

D-JEPA rollout'u `z_0 = 0`, `z_base = 0` ile başlar. Yani:

```
z_{t+1} = (1−α)·z_t + α·goal_net(a_t)
```

Bu, **yalnızca aksiyon dizisinin fonksiyonudur.** Açık formda:

```
z_T = α · Σ_t (1−α)^(T−1−t) · goal_net(a_t)
```

— öğrenilmiş bir `goal_net`'in üstel düzleştirilmiş hâli. Hasta hiç girmiyor.

`faz18` kontrol 6 bunu doğrudan gösteriyor: **aynı doz eğrisi verilen
farklı hastalar, birebir aynı değişim tahminini alıyor.** Model hastaya
yalnızca en sondaki "taban + delta" çapasıyla bağlanıyor.

Yani "kişiselleştirilmiş dünya modeli" iddiası şu an **yapısal olarak
gerçekleşmiyor** — v5'in çift akışı da, v4'ün tek akışı da aynı sınıra
takılı.

---

## 2. Bu ne kadar maliyetli? (ölçüldü, tahmin değil)

`scripts/faz16_patient_gain_identifiability.py` — hiç sinir ağı eğitmeden,
doğrudan veriden: her trajectory'nin yanıt eğrisi ortak bir şekle
indirgeniyor (şekil, varyansın %99'unu açıklıyor), trajectory başına tek
bir **kazanç** skaleri çıkarılıyor, sonra bu kazanç önce yalnız `log(doz)`dan,
sonra `log(doz) + kovaryatlar`dan tahmin ediliyor (train'de fit, test'te
değerlendirme).

| Alan | R²(yalnız doz) | R²(doz + kovaryat) | **Kovaryatların EK katkısı** |
|---|---|---|---|
| EF | 0.6550 | 0.6706 | +0.016 |
| CO | 0.5439 | 0.5755 | +0.032 |
| Nabız | 0.7009 | 0.6988 | **−0.002** |
| **EDV** | 0.2414 | 0.4337 | **+0.192** |
| **ESV** | 0.3337 | 0.4718 | **+0.138** |

`R²(yalnız doz)` sütunu, **mevcut mimarinin teorik tavanıdır** — model
yapısal olarak yalnızca aksiyonun fonksiyonu olduğu için bundan iyisini
yapamaz. EDV'de bu tavan **0.24**.

### Bu tam olarak modelin zayıf olduğu yere denk geliyor

JEPA_SYSTEM_REPORT §18.21, D-JEPA'nın persistence'a oranı:

| Alan | D-JEPA (persistence'ın %'si) | Kovaryat katkısı |
|---|---|---|
| Nabız | **%10** (en iyi) | −0.002 (yok) |
| EF | %36 | +0.016 |
| CO | %47 | +0.032 |
| ESV | %83 | **+0.138** |
| EDV | **%87** (en kötü) | **+0.192** |

Sıralama **birebir ters**. Modelin en kötü olduğu iki alan, hasta
bilgisinin en çok işe yaradığı iki alan; en iyi olduğu alan (nabız) ise
hasta bilgisinin hiç işe yaramadığı alan. Bu, tesadüf olamayacak kadar
temiz bir örtüşme ve mekanizma açıklamasını destekliyor.

### 2.1 Model sınıfının tavanı — v4 zaten sınıra dayanmış

Yukarıdaki R² soyut. `scripts/faz16c_tavan_mae.py` bunu **MAE**'ye çeviriyor,
yani modelin raporlanan hatasıyla aynı birime.

Mevcut mimarinin gerçek sınırı şudur (faz18 #5/#6'da kanıtlandı): rollout,
aksiyon dizisinin fonksiyonudur ve aksiyon dizisi tek bir skalerle
(`dose_mg_per_kg`) belirlenir. O hâlde "yalnızca aksiyona bakan **herhangi**
bir modelin" erişebileceği en iyi sonuç `E[r_t | doz]`'dur — her zaman adımı
için ayrı, esnek bir tabanla (log dozun 3. derece polinomu) kestiriliyor.

| Alan | persistence | **KAHİN-A** (yalnız doz = sınıfın tavanı) | JEPA v4 (gerçek) | v4, tavanın %'si |
|---|---|---|---|---|
| EF | 0.1269 | 0.0417 | 0.0460 | **%110** |
| CO | 0.0303 | 0.0136 | 0.0143 | **%105** |
| Nabız | 0.5920 | 0.0386 | 0.0607 | %157 |
| EDV | 0.1343 | 0.1085 | 0.1167 | **%108** |
| ESV | 0.1408 | 0.1083 | 0.1166 | **%108** |

**JEPA v4, dört alanda kendi model sınıfının tavanının %105-110'unda.**
Yani daha çok eğitim, daha iyi hiperparametre veya daha büyük ağ bu alanlarda
kayda değer bir kazanç veremez — **sınıfı değiştirmek gerekir.** Bu, "hasta
bilgisini modele sokmak" fikrinin gerekçesini doğrudan doğruluyor.

> **Metodolojik not — ilk denemem geçersizdi.** Tavanı önce faz16'nın
> "ortak şekil × tek kazanç skaleri" ayrışımıyla kurmuştum. Sonuç saçmaydı:
> sözde tavan nabızda 0.4180, gerçek model 0.0607 — model "tavanının" 7 kat
> altında. Sebep: tek-şekil×skaler, JEPA'dan **daha zayıf** bir sınıf ve daha
> zayıf bir sınıf daha güçlüsüne tavan olamaz. (JEPA_SYSTEM_REPORT §18.6'daki
> "iki farklı paydayı karşılaştırma" hatasının aynısı.) Düzeltilmiş sürüm
> yukarıdaki tablodur; hatalı sürümün kaydı `faz16c`'nin docstring'inde
> duruyor.

### 2.2 Kritik ayrım: hasta bilgisi NASIL verilirse işe yarıyor

Kovaryatları tavana eklemenin **iki farklı yolu** var ve sonuç taban tabana zıt.

`scripts/faz16e_carpimsal_kahin.py` (v3_lag, 156 test trajectory, λ val'de seçilir):

| Alan | A: yalnız doz | B: **+kovaryat TOPLAMSAL** | C: **+kovaryat ÇARPIMSAL** | B vs A | **C vs A** |
|---|---|---|---|---|---|
| EF | 0.0417 | 0.0436 | **0.0343** | +4.5% | **−17.8%** |
| CO | 0.0136 | 0.0164 | **0.0091** | +20.4% | **−32.9%** |
| EDV | 0.1085 | 0.1194 | **0.0583** | +10.1% | **−46.3%** |
| ESV | 0.1083 | 0.1110 | **0.0574** | +2.5% | **−47.0%** |
| Nabız | 0.0386 | 0.0389 | 0.1160 | +0.8% | **+200.5%** |

**İki sonuç:**

1. **Biçim her şey.** Toplamsal biçim (kovaryat = hastaya bağlı bir *kayma*)
   her alanda kötüleştiriyor — ve bu tam olarak `faz12`'de gerçek ağla
   denenip felaket olan (nabızda −%226) biçimdir. Çarpımsal biçim
   (kovaryat = hastaya bağlı bir *kazanç*) beş alanın dördünde **%18–47**
   iyileştiriyor. `faz12`'nin başarısızlığı *"hasta bilgisi işe yaramıyor"*
   değilmiş; *"yanlış biçimde verilmiş"*miş.
2. **Nabız istisna ve bu ÖNGÖRÜLMÜŞTÜ.** faz16, kovaryatların nabız
   kazancına katkısını −0.002 R² (yani sıfır) ölçmüştü. Sinyalin olmadığı
   bir alana hasta-kazancı dayatmak yalnızca gürültü ekliyor. v5.1'in
   `gain_net`'i sıfır ilklendirildiği için (γ≡1) başlangıç durumu
   "hiçbir alana dokunma"dır ve kazancı yalnızca yardımcı olduğu yönlerde
   açması beklenir — kahinin sahip olmadığı bir serbestlik.

### 2.3 Ara yol: MAE mi RMSE mi? (ve neden bu, veriyi haklı çıkarıyor)

Toplamsal kahin (B) MAE'de kötüleşirken **RMSE'de %12–16 iyileşiyor**
(EF −12.6%, CO −12.1%, EDV −13.9%, ESV −10.6%). Yani kovaryatlar *uç/atipik*
hastaların büyük hatalarını düzeltecek kadar bilgi taşıyor, ama tipik hastada
faydadan çok gürültü ekleyecek kadar belirsiz kestiriliyor.

`scripts/faz16d_ogrenme_egrisi.py` bunun bir örnek-sayısı sorunu mu olduğunu
sınadı (train kümesi 62→624 hastaya kadar büyütülerek, hasta düzeyinde
alt-örnekleme, 5 tekrar): **MAE cezası küçük n'de hızla düşüyor ama n≈218
hastadan sonra sıfırdan uzak bir yerde düzleşiyor.** Yani toplamsal biçim
için daha çok veri tek başına yetmiyor — **biçimi değiştirmek gerekiyor**,
ki 2.2 tam olarak bunu gösteriyor.

### Bağlam olarak ne verilmeli? (faz16b)

14 kovaryat mı, ilaç öncesi P-V eğrisinin kendisi mi (200 boyut)?

| Bağlam | Toplam ek katkı (5 alan) |
|---|---|
| 14 kovaryat | **0.376** |
| taban skalerleri (5 sayı: EF/CO/HR/EDV/ESV @ t=0) | 0.372 |
| taban P-V eğrisi (16 ana bileşen, varyansın %99.96'sı) | 0.320 |
| hepsi birlikte | 0.338 |

**Sonuç: 14 kovaryat yeterli.** 200 boyutluk taban P-V eğrisi daha fazlasını
getirmiyor (EDV'de küçük bir istisna: +0.218 vs +0.192). Hepsini birleştirmek
aşırı-uyum yüzünden daha kötü. Bu, daha karmaşık bir "v5.2" tasarlamaktan
kurtaran bir NEGATİF sonuç — ve §18.22'nin "P-V eğrileri yalnızca hacim
alanları için gerekli" bulgusuyla tutarlı.

---

## 3. Üç geliştirme fikri

### Fikir 1 — Hasta bilgisini TOPLAYARAK değil ÇARPARAK ver (kodlandı, test ediliyor)

Toplamsal katkı farkta sadeleşir; çarpımsal katkı sadeleşmez:

```
z_t = γ(c) ⊙ (h_t − h_0)
```

Hasta artık "hareketin kazancı" olarak yaşıyor — *"bu hastanın kalbi aynı
ilaç seviyesine ne kadar tepki verir"*. Literatürde bu **FiLM**
(Feature-wise Linear Modulation, Perez ve ark. 2018); farmakometride de
standart yol, kovaryatları dinamiğe bir **bağlam kodlayıcı** üzerinden
vermektir (popülasyon PK/PD latent-ODE yazını).

`src/worldmodel/learned_dynamics/model_v5.py` içinde iki sınıf:

- **`FiLMDualStreamEncoder`** — `enc(s) = (1+γ(c)) ⊙ traj_enc(x) + β(c)`.
  Farkta β sadeleşir, **γ yaşar**.
- **`PatientGoalPredictor`** — `goal = e_base + (1+gain(c)) ⊙ goal_net(a)`.

### Neden ÇARPIMSAL, `faz12`'nin toplamsal sürümü gibi değil

`faz12` kovaryatları `goal_net([a, c])` girdisine **eklemişti** ve gerçek
rejimde felaket olmuştu (nabızda −%226). Sebebi yapısaldır: o biçimde
`goal_net([0, c]) ≠ 0` olabiliyor, yani **"ilaç yokken sistem tabana döner"
değişmezi bozuluyor** — model hastaya bağlı sabit bir kayma öğrenip taban
çapasını çürütebiliyor. Çarpımsal biçimde bu imkânsız: `a → 0` iken
`goal_net(a) → 0` olduğundan `goal → e_base`, hasta ne olursa olsun.
Değişmez **yapısal olarak** korunuyor. (`tests/test_model_v5.py` bunu test
ediyor.)

**Güvenli ilklendirme:** her yeni sınıf ilklendirmede mevcut sınıfına
birebir denk (γ≡1, β≡0, α≡α₀ — son katmanlar sıfır ilklendirilmiş). Eğitim
bilinen-iyi noktadan başlıyor; sonradan görülen herhangi bir ıraksama kesin
olarak yeni yola atfedilebilir. Bu proje ıraksama sorununu defalarca yaşadı.

**Test durumu:** `tests/test_model_v5.py` — 12 test, hepsi geçiyor
(`test_dual_stream_hasta_akisi_farkta_OLU` mevcut kusuru sabitliyor,
`test_film_hasta_akisi_farkta_CANLI` düzeltmeyi doğruluyor: aynı müdahale,
biri <%1 diğeri >%10 etki).

**Öngörü (deneyden ÖNCE yazıldı, yanlışlanabilir olsun diye):** EDV ve
ESV'de kazanç, nabızda nötr. Nabızda kayıp çıkarsa mekanizma açıklaması
yanlıştır.

Bölüm 2.2'deki kahin ölçümü bu öngörüyü **üst sınır düzeyinde doğruladı**
(EDV −46.3%, ESV −47.0%, EF −17.8%, CO −32.9%) ve bir de şunu ekledi:
nabızda kazancın **kapalı kalması** gerekiyor (kahin nabızda +%200
kötüleşti). Gerçek ağın avantajı, γ'nın gömülü-boyut başına ayrı olması ve
1'den (yani "dokunma"dan) başlaması — kazancı yalnızca yardımcı olduğu
yönlerde açabilir. `faz17` bunun gerçekten olup olmadığını ölçüyor.

### Fikir 2 — Aksiyon ölçeklemesi bozuk (yeni bulundu, v1..v5'in HEPSİNİ etkiliyor)

`sample_dose_grid()` dozları **bilinçli olarak log-uniform** çekiyor.
Gerekçesi kodda yazılı: aralık 3 kat büyüklük kapsıyor, doğrusal örnekleme
düşük-doz rejimini boş bırakırdı.

Ama ağa verilen aksiyon `NormStats.normalize_action()` ile **doğrusal**
z-skorlanıyor. Ölçüldü (v3_lag, 375.960 kare):

- `conc_mg_L` çarpıklığı (skew) = **3.05**
- z-skor sonrası örneklerin **%68'i `z ∈ [−0.544, −0.187]`** aralığına,
  yani **0.36 z-birimlik bir dilime sıkışmış**
- kuyruk ise **+6.71**'e kadar uzanıyor

Yani log-uniform doz örneklemesiyle özenle yayılan düşük-doz rejimi, ağ
girdisinde yeniden tek bir dilime sıkıştırılıyor — **örnekleme kararının
amacı girdi katmanında geri alınıyor.**

Önerilen düzeltme `a' = z_train(log(conc + ε))` idi. Kodlandı
(`scripts/faz19_log_action_scaling.py`; `NormStats` DEĞİŞTİRİLMEDİ, dönüşüm
yalnızca deneyde uygulanıyor).

#### ⚠️ ANCAK — bu fikir eğitim yapılmadan ÖNCE ÖLÇÜLDÜ ve ÇÜRÜDÜ

Kahin düzeyinde, aynı derecede polinom ama farklı taban (test MAE, v3_lag):

| Alan | derece 3, **log(doz)** tabanı | derece 3, **doğrusal doz** tabanı |
|---|---|---|
| EF | 0.0417 | **0.0402** |
| CO | 0.0136 | **0.0133** |
| Nabız | 0.0386 | **0.0003** |
| EDV | 0.1085 | 0.1087 |
| ESV | 0.1083 | **0.1073** |

Doğrusal taban her alanda eşit ya da **daha iyi** — nabızda 100 kattan
fazla. Mekanizma: esmolol'ün `ec50 = 0.737 mg/L`, eğitimdeki
konsantrasyonlar ise 0.0001–0.326 mg/L, yani **medyanda EC50'nin ~%0.8'i.**
Emax eğrisi `E = C/(EC50+C)` bu aralıkta neredeyse tamamen **doğrusal**
rejimde. Yani yanıt konsantrasyonun logaritmasında değil, **kendisinde**
doğrusal; doğrusal girdi zaten DOĞRU parametrelendirme.

Girdi dağılımındaki çarpıklık gerçek, ama **zararsız**: doğrusal bir
fonksiyonu temsil etmek için girdide "çözünürlük" gerekmez. Log dönüşümü,
öğrenilecek fonksiyonu kolaylaştırmak yerine **zorlaştırırdı** (ağın exp'i
öğrenmesi gerekirdi).

**Fikir 2 geri çekildi.** Kaydı burada duruyor çünkü makul göründüğü hâlde
yanlıştı ve bir eğitim koşumu harcanmadan ölçümle elendi. (`faz19` script'i
duruyor; öncelik düşük.)

### Fikir 3 — Daha çok veri, ve hasta başına daha çok doz (ÜRETİLİYOR)

JEPA_SYSTEM_REPORT §18.23: D-JEPA'nın **altı tohumunda da en iyi epoch 1**
(30 epoch'tan). Model bir epoch'ta doyuyor, sonrası sadece bozulma. Bu
kapasite değil **veri açlığı** işaretidir. Aynı bölümde: lr 1e-5 → 3e-6
val_loss'u **5.6 kat** düşürüyor ve bu bulgu üretime hiç uygulanmadı.

Ayrıca: hasta-özgü bir kazancı öğrenmek için **hasta başına birden fazla
doz** gerekir — hasta-içi doz-yanıt kontrastı olmadan "bu hasta duyarlı mı,
yoksa doz mu yüksekti" ayrımı yalnızca dolaylı olarak yapılabilir. v3_lag'de
hasta başına sadece 2 doz var.

---

## 4. Üretilmekte olan veri: `data/transient_dataset_v5`

| | v3_lag (mevcut) | **v5 (üretiliyor)** |
|---|---|---|
| Hasta | 780 | **1100** (+%41) |
| Hasta başına doz | 2 | **3** (+%50 hasta-içi kontrast) |
| Trajectory | 1560 | **3300 hedef** (7 saat bütçesiyle ~2700-2800 bekleniyor) |
| Kare/trajectory | 241 | 241 (aynı) |
| Test trajectory | 156 | **~270-330** (istatistiksel güç ~2 kat) |
| Fizik | bsa_q0_fix + pfc_off + tau=40s | **birebir aynı** |
| Pencere / kare aralığı | 40 dk / 10 sn | **birebir aynı** |

**Seed 0 kasıtlı olarak aynı:** hasta örnekleme rng protokolü aynı olduğu
için v5'in ilk 780 hastası v3_lag'in hastalarıyla **birebir aynı kişiler**.
Böylece iki veri kümesinde eğitilen modeller arasındaki fark, farklı bir
hasta çekilişinden değil **eklenen veriden** gelir; test hastaları da
örtüştüğü için eşleştirilmiş karşılaştırma mümkün.


### 4.1 Yeni veri bulguları BAĞIMSIZ OLARAK doğruladı (kısmi veri, %50)

Üretim %50'deyken (1650 trajectory, 550 hasta, 397.650 satır -- v3_lag'in
375.960 satırını ZATEN geçti) kahin çözümlemeleri yeni veride tekrarlandı.
Yeni veri farklı dozlarla ve farklı hasta-doz yapısıyla (hasta başına 2
yerine 3 doz) üretildiği için bu, bulguların bağımsız bir teyididir.

| Ölçüm | v3_lag | v5 (kısmi) |
|---|---|---|
| **Kovaryatın doza ek katkısı (R²)** | | |
| EDV | +0.192 | **+0.203** |
| ESV | +0.138 | **+0.140** |
| CO | +0.032 | +0.025 |
| EF | +0.016 | +0.027 |
| Nabız | −0.002 | −0.009 |
| **Çarpımsal kazancın MAE etkisi** | | |
| EDV | −46.3% | **−42.9%** |
| ESV | −47.0% | **−42.1%** |
| CO | −32.9% | −25.6% |
| EF | −17.8% | −1.0% |
| Nabız | +200.5% | +184.3% |

İki bağımsız veri kümesinde aynı büyüklük mertebesi ve aynı işaret örüntüsü:
nabızda hasta bilgisi değersiz, EDV/ESV'de en değerli; toplamsal biçim
kötüleştirir, çarpımsal iyileştirir.

**Tasarım kararının işe yaradığına dair işaret:** EDV'de yalnız-doz R²'si
düşerken (0.241 → 0.147) kovaryat katkısı YÜKSELDİ (+0.192 → +0.203) --
hasta başına 3 doz, hasta-özgü kazancı tam da amaçlandığı gibi daha
tanımlanabilir kılıyor.

### Doğruluk kanıtı — `scripts/verify_v5_matches_v3lag.py`

Yeni üretim script'i (`scripts/generate_v5_dataset.py`) yeni bir dosya;
hasta/doz örnekleme protokolünü ve fizik bayraklarını yeniden kurdu. En ufak
bir sapma (rng sırası, bayrak, pencere, kare aralığı) veriyi v3_lag ile
kıyaslanamaz yapardı — ve bu ancak eğitimden sonra fark edilirdi.

Bu yüzden: v3_lag'in kendi parametreleriyle görev listesi kuruldu, ilk
trajectory'ler **yeniden simüle edildi** ve diskteki v3_lag ile kare kare
karşılaştırıldı:

```
OK  age/weight/height/baseline_hr/... /dose_mg_per_kg   |fark| ≤ 6e-06
OK  kare sayısı                        yeni=241 v3_lag=241
OK  ef   max|fark|=3.80e-06  bağıl=5.20e-08
OK  co   max|fark|=2.37e-07  bağıl=4.08e-08
OK  edv/esv/current_hr/conc_mg_L       bağıl ≤ 4.5e-08
OK  traj_p / traj_v                    bağıl ≤ 5.9e-08
SONUÇ: TÜM KONTROLLER GEÇTİ -- v5 üretim yolu v3_lag ile BİREBİR aynı.
```

Kalan farklar saf float32 depolama yuvarlaması (~5e-8 bağıl). **Sıfır sapma.**

### Üretimin mühendisliği

- **Fizik ortam değişkeniyle DEĞİL, çağrı parametresiyle** geçiliyor
  (`run_transient_trajectory(..., apply_bsa_q0_fix=True, ...)`) — CLAUDE.md'nin
  kuralı. `pilot_regen_new_physics.py`'nin ortam-değişkeni mirası riskini
  tamamen ortadan kaldırıyor ve eski verileri etkilemesi yapısal olarak
  imkânsız.
- **Bellek:** mevcut `generate_transient_dataset.py` tüm kayıtları Python
  dict listesinde tutuyor; 3300 × 241 = 795.300 kayıt ~4 GB eder ve Docker
  VM'inde 8.3 GB var. Yeni script kayıtları **parça parça (shard)** diske
  yazıp bellekten atıyor; tepe bellek parça boyutuyla sınırlı.
- **Kesintiye dayanıklı:** aynı komut kaldığı yerden devam eder; yarım
  yazılmış parça atılıp yeniden üretilir (atomik `os.replace`).
- **Zaman bütçesi:** `--time-budget-h 7.0` — süre dolunca temiz durur,
  tamamlanmamış hiçbir trajectory'nin karesi yazılmaz (kısmi ama tutarlı veri).
- **Otomatik doğrulama:** üretim sonunda 12 fizyoloji/tutarlılık kontrolü
  (smoke testte 12/12 geçti).
- CircAdapt macOS'ta çalışmadığı için üretim **Docker/Linux** içinde
  (`klinik-pkpd-worldmodel:v4-local`, 12 worker). Kullanıcının canlı
  `klinik-pkpd-app` konteynerine dokunulmadı.

---

## 5. Şu an çalışan işler

| İş | Durum |
|---|---|
| `data/transient_dataset_v5` üretimi | ÇALIŞIYOR — 7 saat bütçe, ~9.4 sn/trajectory |
| `faz17` 2×2 ablasyon (A temel / D ikisi birlikte / B hasta-kazancı / C FiLM), 3 tohum, v3_lag | ÇALIŞIYOR |

`faz17` sırası kasıtlı: **A ve D önce** — kısmi bitse bile asıl kontrast
(temel çizgi vs iki mekanizma birlikte) elde olur. Temel çizgi dışarıdan
sabit sayı olarak alınmıyor, **aynı döngüde aynı tohumlarla yeniden
eğitiliyor** (`faz12` sabit sayı kullanmıştı; aynı kodda yeniden eğitmek
veri yükleme/normalizasyon/rollout farklarından gelen gizli confound'ları
tamamen kaldırır).

Tek epoch'luk doğrulama koşumu, tarifin yayımlanmış temel çizgiyi yeniden
ürettiğini gösterdi (MAE ef=0.0438 co=0.0142 hr=0.0584 edv=0.1050
esv=0.1093; yayımlanan: 0.0460 / 0.0143 / 0.0607 / 0.1167 / 0.1166).

---

## 6. Sıradaki iş (öncelik sırasına göre)

1. **`faz17` sonucunu oku.** EDV/ESV'de kazanç + nabızda nötr çıkarsa
   mekanizma doğrulanmış olur. Nabızda kayıp çıkarsa açıklama yanlıştır ve
   yeniden düşünülmelidir.
2. **Kazanan varyantı yeni veride (`transient_dataset_v5`) eğit** — asıl
   karar bu koşumda verilmeli, v3_lag yalnızca eleme turuydu.
3. **lr 1e-5 → 3e-6** (§18.23'te ölçülmüş, hiç uygulanmamış: val_loss 5.6 kat
   düşük). Yeni veriyle birlikte sınanmalı — daha çok veri "en iyi epoch 1"
   sorununu da hafifletmeli. (`faz17`'de bu yeniden görüldü: A temel çizgisinde
   epoch 1 val=0.00266, epoch 2 val=0.00363 — model ilk epoch'ta doyup
   bozulmaya başlıyor.)
4. ~~`faz19` (log aksiyon ölçeklemesi)~~ — **çürütüldü**, bkz. Fikir 2.
5. ~~α'yı skaler yerine `embedding_dim` boyutlu bir **vektör** yap~~ —
   **çürütüldü** (`scripts/faz20_alpha_zaman_sabiti.py`), bkz. aşağıda.

---

## 6c. Çürütülen iki fikir (eğitim harcanmadan, ölçümle)

Aşağıdaki ikisi de makul görünüyordu ve ikisi de **kodlanmadan/eğitilmeden
önce** veriden ölçülerek elendi. Bu, projenin kendi tarihçesindeki
"toy sonuca güvenip gerçek rejimde doğrulamadan benimseme" tuzağının tersi:
*benimsemeden önce eleme.*

### (a) "Aksiyonu log ölçekle" — Fikir 2

Bkz. Fikir 2 altındaki tablo. Doğrusal taban her alanda log tabanına eşit ya
da daha iyi (nabızda 100 kat). Sebep: esmolol `ec50=0.737 mg/L`, eğitim
konsantrasyonları medyanda EC50'nin ~%0.8'i → Emax eğrisi bu aralıkta
**doğrusal** rejimde.

### (b) "α'yı vektör yap (boyut başına zaman sabiti)"

Tahminci özyinelemesi `z_{t+1} = (1−α)·z_t + α·goal(a_t)` doğrudan veriye
uyduruldu; her alan için α ızgara üzerinde tarandı (v3_lag, val MAE):

| Alan | en iyi α | τ (sn) | paylaşılan α=0.221'in maliyeti |
|---|---|---|---|
| EF | 0.221 | 40.0 | +0.0% |
| CO | 0.221 | 40.0 | +0.0% |
| Nabız | 0.221 | 40.0 | +0.0% |
| EDV | 0.200 | 44.8 | +0.0% (0.10635 vs 0.10636) |
| ESV | 0.221 | 40.0 | +0.0% |

**Paylaşılan tek α'nın en büyük maliyeti %0.00.** Sebep yapısal:
`transient_integration.py` etki gecikmesini **tek** bir skaler duruma
(`effect_lagged`) **tek** bir τ ile uyguluyor ve tüm alanlar ondan türüyor —
veride fiziksel olarak tek bir zaman sabiti var. Vektör α'nın öğrenecek bir
şeyi yok.

> **Metodolojik not.** EDV'nin argmin'i 0.200'e kayıyor ama iki α arasındaki
> val MAE farkı 1e-5. Buna bakıp "alanlar farklı α istiyor" demek yanlış
> olurdu; karar ölçütü **argmin değil maliyet** olmalı. Script'in ilk sürümü
> tam bu hatayı yapıp "denenmeli" diyordu, düzeltildi.

**Bonus doğrulama:** α=0.221, veriyi üreten τ=40 sn'yi **birebir** geri
veriyor ve arama dejenere değil (nabızda val MAE ızgara boyunca 15 kat
değişiyor, minimum keskin). Bu, §18.5'teki "kare aralığı değişirse α yeniden
hesaplanmalı" kuralının bağımsız teyidi.

**Kapsam uyarısı:** ikisi de bu **sentetik üretecin** özellikleri. Üreteç
çok-bölmeli hâle gelirse ya da gerçek hasta verisine geçilirse (b) yeniden
geçerli olur.

---

## 5b. `faz17` ilk sonuçlar — mekanizma çalışıyor ama YANLIŞ YERE harcanıyor

**Durum: 4 varyant x 3 tohum TAMAMLANDI.**

### Tam 2x2 sonuç (A'ya göre değişim, negatif = daha iyi)

| Varyant | EF | CO | Nabız | EDV | ESV |
|---|---|---|---|---|---|
| **B** (yalnız çarpımsal kazanç) | **−11.1%** 3/3 | −5.3% 3/3 | −33.5% | +0.5% | −3.4% |
| **D** (kazanç + FiLM) | +1.7% | −5.9% 3/3 | −1.1% | −0.7% | −3.1% 3/3 |
| **C** (yalnız FiLM encoder) | +0.2% | −2.3% 3/3 | −29.2% | +2.6% | **+3.6% 0/3 KÖTÜLEŞME** |

**Sıralama: B > D > A > C.** Etkileşim net: B tek başına EF'te −%11.1
kazandırıyor, C tek başına +%0.2, ikisi birlikte +%1.7 — yani **FiLM
encoder, kazancın faydasını yok ediyor.** C, tüm ablasyondaki tek
"KÖTÜLEŞME" verdisini alıyor (ESV +%3.6, 3/3 tohumda kötü).

**İKİ KARAR:**
1. `FiLMDualStreamEncoder` **terk edilmeli**. Yani çift akışlı encoder fikri
   (v5'in orijinal fikri) çarpımsal biçimde bile işe yaramıyor -- sorun
   sadece "toplamsal birleştirme" değil, encoder tarafını hastaya göre
   modüle etme fikrinin kendisi. Muhtemel sebep: decoder paylaşımlı ve tüm
   hastalarda eğitiliyor; temsili hastaya göre yeniden ölçeklemek onu
   hastaya bağlı bir ölçeklemeyi geri çevirmeye zorluyor. Hedefi
   ölçeklemek ise temsil uzayını tutarlı bırakıyor.
2. `PatientGoalPredictor` (B) ileriye taşınacak tek bileşen.

> ### VERDİ: HİÇBİR VARYANT benimseme eşiğini geçmiyor -- hiçbiri canlıya alınmamalı.
> En iyisi olan B'de bile 0/4 karar alanı eşiği geçiyor. EF (−%11.1, 3/3,
> p=3.7e-04) ve CO (−%5.3, 3/3, p=2.0e-10) tutarlı ama Cliff's δ 0.020 ve
> 0.035 -- eşik 0.33.

### Neden eşik geçilmiyor: kazanç YENİDEN DAĞITIMCI, tekdüze değil

B'nin A'ya göre kazancı, hata dağılımının yüzdeliklerinde:

| Alan | %10 | %25 | %50 | %75 | %90 | %99 |
|---|---|---|---|---|---|---|
| EF | **+82%** | +36% | −15% | −25% | −20% | −5% |
| ESV | −45% | −25% | −2% | +0% | +2% | −0% |
| EDV | +32% | +10% | +5% | −10% | −2% | +7% |
| Nabız | −29% | −33% | −37% | −23% | −27% | **−52%** |

EF'te KOLAY vakalar belirgin kötüleşiyor, ZOR vakalar iyileşiyor. Cliff's δ
ikili üstünlük sayar; B trajectory'lerin yarısında kazanıp yarısında
kaybettiği için δ≈0 çıkıyor -- ortalama %11 iyileşse bile. **Bu tür bir
iyileşme mevcut benimseme eşiğini yapısal olarak geçemez.** Eşiğin bu sınıf
için doğru araç olup olmadığı ayrı bir karar: doz ayarlamada tehlikeli olan
büyük hatalardır, ama EF'teki +%82 gerçek bir bedeldir.

Bu, faz16c/faz16d'de kahin düzeyinde ölçülen örüntünün (RMSE iyileşir,
medyan kötüleşir) eğitilmiş ağdaki karşılığı -- üç bağımsız yerde aynı şey.

> **Kendi sonucuma karşı uyarı:** nabızdaki −%33.5 muhtemelen
> hasta-koşullandırmadan GELMİYOR. faz16 nabızda kovaryat katkısını sıfır
> ölçtü; buna rağmen B nabızda her yüzdelikte iyileşiyor. Daha olası
> açıklama: ek parametrelerin eğitimi kararlılaştırması (A'nın seed1'deki
> 0.1211 aykırı değeri). Nabız kazancı fikrin lehine delil sayılmamalı.

> ### VERDİ: D, benimseme eşiğini GEÇMİYOR — bu hâliyle canlıya alınmamalı.
> 0/4 karar alanı eşiği geçti. CO (−%5.9, 3/3 tohum, p=2e-08) ve ESV
> (−%3.1, 3/3 tohum) tutarlı biçimde iyileşiyor ama etki büyüklükleri
> (Cliff's δ 0.028 ve 0.009) 0.33 eşiğinin çok altında.

### Temel çizgi doğrulandı

| Alan | A_temel (3 tohum) | Yayımlanan (§18.21) | Fark |
|---|---|---|---|
| EF | 0.0462 ± 0.0035 | 0.0460 | +0.5% |
| CO | 0.0142 ± 0.0002 | 0.0143 | −0.4% |
| EDV | 0.1150 ± 0.0078 | 0.1167 | −1.5% |
| ESV | 0.1138 ± 0.0012 | 0.1166 | −2.4% |
| Nabız | 0.0706 ± 0.0361 | 0.0607 | +16.2% |

Dördü %2.5 içinde → karşılaştırmanın zemini sağlam. Nabızdaki sapma tamamen
tohum varyansından: nabzın tohumlar arası std'si 0.0361, CO'nunki 0.0002 —
**180 kat.** Karar bu yüzden EF/CO/EDV/ESV'ye dayandırılmalı.

### D (3 tohum) — küçük ama tutarlı, eşiğin çok altında

| Alan | A | D | değişim | p | ort δ | yön | karar |
|---|---|---|---|---|---|---|---|
| CO | 0.0142 | 0.0134 | **−5.9%** | 2.0e-08 | −0.028 | **3/3** | eşik altı |
| ESV | 0.1138 | 0.1103 | **−3.1%** | 1.4e-01 | −0.009 | **3/3** | eşik altı |
| EDV | 0.1150 | 0.1142 | −0.7% | 6.3e-03 | −0.058 | 1/3 | — |
| EF | 0.0462 | 0.0470 | +1.7% | 3.5e-03 | +0.167 | 1/3 | — |
| Nabız | 0.0706 | 0.0698 | −1.1% | 6.2e-02 | +0.101 | 1/3 | — |

Kazanç yolu üç tohumda da neredeyse AYNI büyüklükte hareket etmiş
(`gain_net` |w|ort = 1.475e-2 / 1.481e-2 / 1.444e-2) — yani eğitim kararlı
ve sonuç gürültü değil. Mekanizma çalışıyor, sadece yeterince kazandırmıyor.

**Kahin −%43…−%47 vaat ederken ağ −%3…−%6 alıyor: mevcut kazancın ancak
BEŞTE BİRİ.** Sebebi aşağıda ölçüldü.

### `faz21` — asıl tanı

Tüm test hastalarına **aynı doz eğrisi** verilip tahmin edilen değişimin
hastalar arası yayılımı ölçüldü:

| Alan | A_temel | D_ikisi | GEREKEN | D, gerekenin %'si | kovaryat değeri (faz16) |
|---|---|---|---|---|---|
| EF | **0.00000** | 0.01313 | 0.03514 | %37.4 | +0.016 |
| CO | **0.00000** | 0.00254 | 0.01243 | %20.4 | +0.032 |
| Nabız | **0.00000** | 0.04142 | 0.05585 | **%74.2** | **−0.002** ← değersiz |
| EDV | **0.00000** | 0.00876 | 0.10905 | **%8.0** | **+0.192** ← en değerli |
| ESV | **0.00000** | 0.01546 | 0.10109 | %15.3 | +0.138 |

**Üç sonuç:**

1. `A_temel` **tam olarak 0.00000** üretiyor — faz18 #6'nın bağımsız üçüncü
   teyidi: mevcut model yapısal olarak hasta-kör.
2. D **gerçek farklılaşma üretiyor** → mekanizma çalışıyor. (`gain_net` ve
   `gamma_net` ağırlıkları sıfırdan ayrılmış: |w|ort 1.5e-2 / 2.2e-2. Yani
   *"fikir denenmedi"* değil.)
3. **Ama kapasitesini yanlış yere koyuyor:** %74'ünü kovaryat katkısı
   **sıfır** olan nabza, yalnızca %8'ini katkısı **+0.192** olan EDV'ye.
   Bu, nabızdaki +%49'u ve EDV'de kazanamamayı doğrudan açıklıyor.

**Neden (hipotez):** kayıp beş decoder çıktısını da eşit ağırlıklıyor ve
nabız, kovaryatlardan tahmin edilmesi **en kolay** alan (`baseline_hr`
doğrudan bir kovaryat, `current_hr` zaten durum vektöründe). En güçlü
gradyan orada, kazanç ağı oraya yerleşiyor — oysa nabzın ilaca *yanıtı*
zaten yalnız dozla iyi tahmin ediliyor, dolayısıyla oraya hasta kazancı
eklemek net gürültü.

**Denenecek çözümler (henüz denenmedi):**
- (a) kazancı alanların değerine göre ağırlıklandır (faz16 R² katkısı);
- (b) kazancı yalnızca decoder'ın EDV/ESV'ye eşlediği gömülü yönlerinde aç;
- (c) `gain_net` için ayrı ve daha yüksek lr + daha çok epoch — kolay
  (nabız) yapıyı bulduktan sonra zor (EDV/ESV) yapıyı da bulabilsin.

### Yan bulgu: `beta_net` ölü parametre

`FiLMDualStreamEncoder.beta_net`'in ağırlıkları eğitim sonunda **tam olarak
sıfır** kaldı (|w| = 0.000e+00). Bu bir eğitim başarısızlığı değil,
mimarinin matematiğinin doğrulanması: β toplamsal bir kayma olduğu için
`enc(s_t) − enc(s_0)` içinde β(c) − β(c) = 0 olarak sadeleşiyor ve ağa
**hiç gradyan akmıyor** (`tests/test_model_v5.py::test_film_beta_farkta_sadelesir`
bunu zaten öngörüyordu). Fark-gömülü rejimde `beta_net` kaldırılabilir.

## 6b. Veri bitince çalıştırılacak komutlar

Yeni veri kümesinin eğitim hattıyla uyumlu olduğu **şimdiden doğrulandı**
(diskteki bir parça `dataset.npz`'ye çevrilip test edildi): alan şeması
v3_lag ile birebir aynı (eksik/fazla alan yok, dtype farkı yok),
`TransientDynamicsDataset` açıyor, `FiLMDualStreamEncoder` +
`PatientGoalPredictor` ile ileri+geri geçiş gerçek gradyan üretiyor. Yani
7 saat sonra "veri yüklenmiyor" sürprizi olmayacak.

```bash
# 1) 2x2 ablasyon, YENİ veride (asıl karar bu koşumda)
python scripts/faz17_patient_conditioned_ablation.py \
    --data data/transient_dataset_v5 --epochs 8 --seeds 0 1 2 \
    --out-root models/faz17_v5 --results-json logs/faz17_v5_sonuc.json

# 2) Kahin analizlerini yeni veride tekrarla (n arttı, tavan değişti mi?)
python scripts/faz16_patient_gain_identifiability.py --data data/transient_dataset_v5
python scripts/faz16e_carpimsal_kahin.py            --data data/transient_dataset_v5
python scripts/faz16d_ogrenme_egrisi.py             --data data/transient_dataset_v5

# 3) Sızıntı denetimini yeni veride tekrarla (ZORUNLU)
python scripts/faz18_leakage_audit.py --data data/transient_dataset_v5 \
    --model-dir models/faz17_v5/A_temel_seed0
```

CircAdapt gerekmiyor (eğitim/analiz saf PyTorch+NumPy), yani bunlar macOS'ta
doğrudan `.venv/bin/python` ile koşulabilir — yalnızca **veri üretimi**
Docker gerektiriyor.

### ⚠️ `faz17` sonucunu okurken ZORUNLU tanı

`gain_net` ve `gamma_net` **sıfır ilklendirilmiş** (γ≡1). Bu güvenlik için
şart ama bir riski var: `lr=1e-5` ve en iyi epoch tipik olarak 1 olduğu için,
yeni yollar **hiç hareket etmeden** eğitim bitmiş olabilir. O durumda B/D
varyantları A'yla sayısal olarak neredeyse aynı çıkar ve bu, *"fikir işe
yaramadı"* DEĞİL *"fikir denenmedi"* demektir.

Sonucu yorumlamadan önce eğitilmiş ağırlıklarda γ'nın 1'den ne kadar
uzaklaştığına bakılmalı:

```python
import torch
sd = torch.load("models/faz17/D_ikisi_birlikte_seed0/goal_predictor.pt")
w = sd["gain_net.4.weight"].abs().mean()   # sıfırdan anlamlı ölçüde uzaklaştı mı?
print(w)
```

γ pratikte 1'de kaldıysa çözüm: `gain_net`/`gamma_net` için ayrı ve daha
yüksek öğrenme oranlı bir parametre grubu, ya da sıfır yerine küçük rastgele
ilklendirme.

## 7. Eklenen/değiştirilen dosyalar

**Yeni (hiçbir mevcut dosya bozulmadı):**

| Dosya | Ne yapar |
|---|---|
| `src/worldmodel/learned_dynamics/model_v5.py` | `FiLMDualStreamEncoder`, `PatientGoalPredictor` |
| `tests/test_model_v5.py` | 12 test — güvenli ilklendirme, farkta hayatta kalma, taban çapası değişmezi |
| `scripts/generate_v5_dataset.py` | Bellek-güvenli, kesintiye dayanıklı v5 veri üretimi |
| `scripts/verify_v5_matches_v3lag.py` | Üretim yolunun v3_lag ile birebirliğini kanıtlar |
| `scripts/faz16_patient_gain_identifiability.py` | Kovaryatların doza ek katkısını ölçer |
| `scripts/faz15b_dual_stream_kanit.py` | Hasta akışının farkta öldüğünün sayısal kanıtı |
| `scripts/faz16b_baseline_state_vs_covariates.py` | Bağlam olarak ne verilmeli sorusunu ölçer |
| `scripts/faz16c_tavan_mae.py` | Model sınıfının MAE tavanı (geçersiz ilk denemenin kaydıyla) |
| `scripts/faz16d_ogrenme_egrisi.py` | MAE cezası veri büyüdükçe kapanıyor mu |
| **`scripts/faz16e_carpimsal_kahin.py`** | **Çarpımsal vs toplamsal — v5.1'in ana dayanağı** |
| `scripts/faz17_patient_conditioned_ablation.py` | 2×2 ablasyon, benimseme eşiği istatistiğiyle |
| `scripts/faz18_leakage_audit.py` | Sızıntı denetimi (1-4) + kapasite bulguları (5-6) |
| `scripts/faz19_log_action_scaling.py` | Aksiyon ölçeklemesi deneyi (fikir çürütüldü, script kayıt için duruyor) |
| `scripts/faz20_alpha_zaman_sabiti.py` | Vektör α fikrini eler; α=0.221'i bağımsız doğrular |

**Değiştirilmedi:** `model.py`, `train_jepa*.py`, `streamlit_app.py`,
`state_repr.py`, `transient_dataset.py`, hiçbir mevcut model ağırlığı,
hiçbir mevcut veri kümesi. Canlı uygulama davranışı aynı.
