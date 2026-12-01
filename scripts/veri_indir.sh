#!/usr/bin/env bash
# Egitim veri setlerini GitHub Release'den indirir.
#
# NEDEN RELEASE, NEDEN GIT DEGIL: GitHub'in dosya basina 100 MB sert siniri
# var; transient_dataset_v3_lag/dataset.npz 246 MB, yani dogrudan push
# REDDEDILIR. Git LFS de olurdu ama ucretsiz kotasi 1 GB/ay bant genisligi
# -- birkac klon tuketir. Release varliklari dosya basina 2 GB'a izin verir
# ve LFS kotasina girmez.
#
# manifest.csv dosyalari indirilmiyor: kod yalnizca dataset.npz okuyor,
# manifest yalnizca YAZILIYOR (insan-okunur kopya). v3_lag icin tek basina
# 130 MB, yani gereksiz.
#
# Kullanim (depo kokunden):
#     bash scripts/veri_indir.sh            # hepsini indir
#     bash scripts/veri_indir.sh v3_lag     # sadece guncel modelinkini
set -euo pipefail

DEPO="D0ktay/Klinik-PKPD-World-Model-Base"
ETIKET="veri-2026-08-31"
KOK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# varlik adi -> hedef klasor
declare -a ADLAR=(
  "transient_dataset_v3_lag"
  "transient_dataset_v2_newphys"
  "transient_dataset_large"
)

SECIM="${1:-hepsi}"

indir() {
  local ad="$1"
  local hedef="$KOK/data/$ad"
  local dosya="$hedef/dataset.npz"

  if [ -f "$dosya" ]; then
    echo "  zaten var, atlaniyor: data/$ad/dataset.npz"
    return
  fi

  mkdir -p "$hedef"
  echo "  indiriliyor: $ad.npz"

  if command -v gh >/dev/null 2>&1; then
    gh release download "$ETIKET" --repo "$DEPO" \
       --pattern "$ad.npz" --output "$dosya" --clobber
  else
    # gh yoksa dogrudan indirme baglantisi (yalnizca public depoda calisir)
    curl -L --fail --progress-bar \
      "https://github.com/$DEPO/releases/download/$ETIKET/$ad.npz" \
      -o "$dosya"
  fi

  echo "  tamam: data/$ad/dataset.npz ($(du -h "$dosya" | cut -f1))"
}

echo "Veri setleri indiriliyor -- $DEPO / $ETIKET"
echo

for ad in "${ADLAR[@]}"; do
  if [ "$SECIM" = "hepsi" ] || [[ "$ad" == *"$SECIM"* ]]; then
    indir "$ad"
  fi
done

echo
echo "Bitti. Dogrulama:"
echo "  python -c \"import numpy as np; d=np.load('data/transient_dataset_v3_lag/dataset.npz'); print(len(d['trajectory_id']), 'kare')\""
echo "  (beklenen: 375960 kare)"
