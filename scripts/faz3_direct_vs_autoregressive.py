"""
FAZ 3 -- TEŞHİS: otoregresif çerçeve bu veri için doğru mu?
==============================================================

HİPOTEZ: Veri üretimi tasarım gereği HAFIZASIZ.
`transient_integration.compute_absolute_targets()` docstring'i açıkça
söylüyor: "HER ZAMAN baseline_* referanslarından hesaplar, önceki bir
çağrının SONUCUNU asla girdi olarak almaz -- biriktirmenin (compounding)
YAPISAL OLARAK imkansız olduğunu garanti eder."

Yani her karenin hedefi (ilaç öncesi baseline, o anki konsantrasyon)
ikilisinden belirleniyor; bir önceki kareden DEĞİL. Derin veri denetimi
bunu ampirik olarak da doğruladı: trajectory içi korelasyon(konsantrasyon,
CO) medyanı -0.995, yani ilişki neredeyse deterministik.

Ama JEPA OTOREGRESİF: 16 adım boyunca kendi tahminini besliyor. Eğer hedef
hafızasızsa, bu hiçbir fayda sağlamadan hata biriktirir.

BU TEŞHİS: hiç otoregresif rollout kurmadan, DOĞRUDAN bir eşleme öğrenir:
    (baseline skalerler + 11 hasta kovaryatı + o anki konsantrasyon)
        -> baseline'dan FARK

Model bilerek KÜÇÜK ve BASİT (2 gizli katmanlı MLP) ve JEPA'dan DAHA AZ
bilgi kullanıyor -- basınç/hacim eğrilerini (200 boyut) hiç görmüyor.
Buna rağmen açık ara kazanıyorsa, sorun kapasitede değil MİMARİDE demektir.

ÖLÇÜLEN SONUÇ (yeni fizikli veri, 2496 test tahmini):

    alan   DOĞRUDAN   otoregresif JEPA   persistence   kazanç
    EF     0.0305     0.1360             0.1261        4.1x
    CO     0.0050     0.0310             0.0301        6.0x
    HR     0.0487     0.6113             0.5881        12.1x
    EDV    0.0572     0.1720             0.1332        2.3x
    ESV    0.0391     0.1623             0.1402        3.6x

SONUÇ: Otoregresif çerçeve BU VERİ İÇİN yanlış. Doğrudan eşleme hem
persistence'i hem JEPA'yı 2-12 kat geçiyor.

NOT -- bu bir "dünya modeli" değil: durum yuvarlamıyor, yalnızca
(baseline, aksiyon) -> sonuç eşlemesi öğreniyor. Gerçek fizyolojide
hafıza VARDIR; burada yokluğu, veri üretiminin `compute_absolute_targets`
tasarımından geliyor. Yani seçim şu: (a) bu veriyi modellemek istiyorsak
doğrudan eşleme açık ara üstün, (b) gerçek hafızalı bir dünya modeli
istiyorsak veri üretiminin kendisi değişmeli.
"""
import sys, os, json
sys.path.insert(0,'src'); sys.path.insert(0,'scripts'); sys.path.insert(0,'.')
import numpy as np, torch, torch.nn as nn
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS

DATA='data/transient_dataset_v2_newphys'
d=np.load(os.path.join(DATA,'dataset.npz'),allow_pickle=True)
tid=d['trajectory_id']; fi=d['frame_idx']
o=np.lexsort((fi,tid))
cols={k:d[k][o] for k in ['trajectory_id','frame_idx','conc_mg_L','current_hr','ef','co','edv','esv','split',
                           'age','weight_kg','height_cm','baseline_hr','baseline_sbp','baseline_dbp',
                           'baseline_spo2','renal_function','hepatic_function','potassium_mEqL','calcium_mgdL']}
tid=cols['trajectory_id']
sin=np.where(np.diff(tid)!=0)[0]+1; dil=np.split(np.arange(len(tid)),sin)

COV=['age','weight_kg','height_cm','baseline_hr','baseline_sbp','baseline_dbp',
     'baseline_spo2','renal_function','hepatic_function','potassium_mEqL','calcium_mgdL']
TARGETS=['ef','co','current_hr','edv','esv']

def build(split):
    X,Y,B=[],[],[]
    for s in dil:
        if str(cols['split'][s[0]])!=split: continue
        b=np.array([cols[t][s[0]] for t in TARGETS],dtype=np.float64)
        cov=np.array([cols[c][s[0]] for c in COV],dtype=np.float64)
        for i in s[1:]:
            X.append(np.concatenate([b,cov,[cols['conc_mg_L'][i]]]))
            Y.append(np.array([cols[t][i] for t in TARGETS],dtype=np.float64))
            B.append(b)
    return np.array(X),np.array(Y),np.array(B)

Xtr,Ytr,Btr=build('train'); Xte,Yte,Bte=build('test')
print('egitim ornegi:',len(Xtr),' test:',len(Xte))
mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd<1e-9]=1
# HEDEF: baseline'dan FARK
Dtr=Ytr-Btr; Dte=Yte-Bte
dmu,dsd=Dtr.mean(0),Dtr.std(0); dsd[dsd<1e-12]=1

torch.manual_seed(0)
net=nn.Sequential(nn.Linear(Xtr.shape[1],128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,len(TARGETS)))
opt=torch.optim.Adam(net.parameters(),lr=1e-3)
xt=torch.tensor(((Xtr-mu)/sd),dtype=torch.float32); yt=torch.tensor(((Dtr-dmu)/dsd),dtype=torch.float32)
xe=torch.tensor(((Xte-mu)/sd),dtype=torch.float32)
for ep in range(300):
    idx=torch.randperm(len(xt))
    for i in range(0,len(xt),256):
        b=idx[i:i+256]; opt.zero_grad()
        nn.functional.mse_loss(net(xt[b]),yt[b]).backward(); opt.step()
with torch.no_grad():
    pred=net(xe).numpy()*dsd+dmu+Bte

print()
print('%-6s %-12s %-14s %-12s %s'%('alan','DOGRUDAN','otoregresif','persistence','durum'))
oto={'ef':0.1360,'co':0.0310,'current_hr':0.6113,'edv':0.1720,'esv':0.1623}
pers_mae={}
for j,t in enumerate(TARGETS):
    pers_mae[t]=np.mean(np.abs(Yte[:,j]-Bte[:,j]))
for j,t in enumerate(TARGETS):
    m=np.mean(np.abs(Yte[:,j]-pred[:,j]))
    p=pers_mae[t]
    print('%-6s %-12.4f %-14.4f %-12.4f %s'%(t,m,oto[t],p,'GECTI' if m<p else 'gecemedi'))
