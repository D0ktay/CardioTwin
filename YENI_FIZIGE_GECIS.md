# Yeni fiziğe geçiş — kontrol listesi ve ölçülmüş etkiler

**Durum: HAZIRLIK. Hiçbir varsayılan değiştirilmedi.** Bu belge, kararı
vermek için gereken ölçümleri ve geçişin tam adımlarını içeriyor. Geçişin
kendisi bilinçli bir karar gerektiriyor çünkü **referans fiziği yeniden
tanımlıyor**.

Hazırlayan: 31 Ağustos 2026 gece çalışması.

---

## 1. Neden gerekli

Canlı model (`dynamics_jepa3_goal_joint_seed0`) `transient_dataset_large`
ile eğitildi ve o veride **CO 780 hastanın tamamında neredeyse sabit**
(ortalama 5.094, std 0.004). Bu bir veri hatasıydı, kök nedeni bulundu:

| Bayrak | Ne yapıyor | Ölçülen etki |
|---|---|---|
| `VIVAX_APPLY_BSA_Q0_FIX` | PFC'nin akış hedefi `q0`'ı hastanın vücut yüzey alanına göre ölçekler (önceden tüm hastalarda sabit 5.10 L/dk) | hastalar arası CO farkı **163×** |
| `VIVAX_DISABLE_PFC_DURING_DRUG` | Basınç-akış düzenleyiciyi ilaç penceresinde kapatır (açıkken ilacın etkisini iptal ediyordu) | zaman içi CO hareketi **19×** |

İkisinin ortogonal olduğu `physics_regression_test.py` ile kanıtlandı.

**Sonuç:** canlı uygulamada CO grafiği düz kalıyor. Delta çözme (§18.12)
diğer dört alanı düzeltti ama CO'yu düzeltemez — o bir **okuma**
düzeltmesi, veri sorununu çözmez.

---

## 2. Ölçülmüş etki: ne kırılıyor

Bayraklar açıkken tüm test kümesi koşuldu. **Yalnızca 5 test kırılıyor**,
hepsi aynı dosyada:

```
tests/test_no_regression_n_drug.py
  test_n1_circadapt_no_regression[hasta_a]
  test_n1_circadapt_no_regression[hasta_k]
  test_n2_circadapt_no_regression[hasta_a]
  test_n2_circadapt_no_regression[hasta_k]
  test_n2_opposite_direction_circadapt_no_regression
```

Sapmanın büyüklüğü:

| Tür | Eleman | Maks bağıl fark | Yorum |
|---|---|---|---|
| Gerçek fizik değişimi | 385/385 (%100) | **%19.6** | beklenen |
| Kayan nokta gürültüsü | 6/385 (%1.6) | 1.3e-14 | önemsiz |

Diğer **282 test geçiyor** (hypothesis'e bağlı 34 test hariç — bkz. §6).

### Bu kırılma bir regresyon DEĞİL

`test_no_regression_n_drug.py`'nin kendi docstring'i şöyle diyor:

> *"Bir test kırılırsa bu, N=1/2 davranışında bir REGRESYON olduğu anlamına
> gelir (MUTLAK KURAL #1) — testi gevşetmek değil, kodu düzeltmek doğru
> tepki."*

Burada durum farklı: kırılma **kasıtlı bir fizik düzeltmesinden**
kaynaklanıyor. Snapshot'ları yeniden üretmek meşru, ama bu "testi
gevşetmek" değil **referansı yeniden tanımlamak** anlamına geliyor ve
bilinçli bir karar gerektiriyor. Bu yüzden otomatik yapılmadı.

---

## 3. Kritik bağımlılık: model de değişmeli

**Bayrakları tek başına açmak sonuçları BOZAR.** Bu hata daha önce bir kez
yapıldı: fizik canlı koda uygulandı ama veri yeniden üretilmedi, uygulama
yeni-fizikli gerçeği eski-fizikle eğitilmiş modele karşı karşılaştırdı ve
model bozulmuş gibi göründü.

Bayraklar ve model **birlikte** değişmeli.

### Mevcut yeni-fizikli modeller

| Model | Eğitim verisi | Kare aralığı | Uygulamayla uyumlu mu |
|---|---|---|---|
| `dynamics_jepa3_v2newphys_{0,1,2}` | `transient_dataset_v2_newphys` | 150 s | **evet** |
| `dj_k1_seed{0..5}` (D-JEPA) | `transient_dataset_v3_lag` | 10 s | hayır — uygulama 150 s üretiyor |

D-JEPA modelleri daha iyi (bkz. §18.21) ama **10 saniyelik kare aralığı**
bekliyorlar. Onları canlıya almak, uygulamanın trajectory üretimini de
değiştirmeyi gerektirir (`DEFAULT_FRAME_INTERVAL_MIN` 2.5 → 0.1667) ve bu
her koşumu ~14 kat daha fazla kare üretir hâle getirir.

**Önerilen geçiş: `dynamics_jepa3_v2newphys_seed0` + delta çözme.**

Ölçülmüş performans (kendi verisi, 3 tohum, 30 adım, persistence'ın yüzdesi):

| Alan | Mutlak çözme | **Delta çözme** |
|---|---|---|
| EF | %191 | **%40** |
| CO | %136 | **%45** |
| Nabız | %96 | **%26** |
| EDV | — | %122 |
| ESV | — | %69 |

Delta çözme zaten canlıda ve varsayılan açık.

---

## 4. Geçiş adımları

1. **Bayrakları varsayılan aç.**
   `integrate_drug_with_circadapt.APPLY_BSA_Q0_FIX` ve
   `transient_integration.DISABLE_PFC_DURING_DRUG` ortam değişkeni
   varsayılanlarını `"0"` → `"1"` yap.

2. **Uygulamanın modelini değiştir.**
   `streamlit_app.JEPA_MODEL_DIR_V3` → `models/dynamics_jepa3_v2newphys_seed0`.

3. **Golden snapshot'ları yeniden üret** (bilinçli karar):
   ```
   VIVAX_APPLY_BSA_Q0_FIX=1 VIVAX_DISABLE_PFC_DURING_DRUG=1 \
     python tests/golden/generate_golden_snapshots.py
   ```
   Üretilen `tests/golden/n1_n2_golden.npz` ve
   `n1_n2_golden_scalars.json` dosyalarını commit'e alırken commit
   mesajında **neden** yeniden üretildiğini açıkça yaz — aksi hâlde
   gelecekte gerçek bir regresyon bu şekilde gizlenebilir.

4. **Testleri koş** ve 5 testin geçtiğini, başka hiçbir şeyin kırılmadığını
   doğrula.

5. **`app.py --patient hasta_a --drug beta_bloker` CLI'sini koş**
   (CLAUDE.md kuralı) ve çıktının makul kaldığını gör.

6. **Uygulamada gözle doğrula:** CO grafiği artık düz olmamalı.

---

## 5. Geri alma

Adım 1'deki iki varsayılanı `"0"`'a çevirmek ve adım 2'yi geri almak
yeterli. Golden snapshot'lar için eski sürüm git geçmişinde duruyor.

---

## 6. Bilinen ortam sorunu (bu geçişle ilgisiz)

`tests/test_n_drug_statistical.py` şu an koşmuyor: `hypothesis`
kütüphanesinin yerel DLL'ini Windows Uygulama Denetimi ilkesi engelliyor
(`ImportError: DLL load failed while importing _native`). `import
hypothesis` bile başarısız oluyor, yani kod kaynaklı değil.

Geçici çözüm:
```
pytest tests/ --ignore=tests/test_n_drug_statistical.py -p no:hypothesispytest
```

Kalıcı çözüm, o DLL'i Uygulama Denetimi ilkesinde beyaz listeye almak.
