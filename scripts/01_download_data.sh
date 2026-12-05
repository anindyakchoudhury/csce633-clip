#!/bin/bash
# =====================================================================================
#  STEP 1 (login node, needs internet):   bash scripts/01_download_data.sh
#  Downloads + extracts the course data into $DATA_ROOT with the layout the code expects:
#     $DATA_ROOT/clip_train/cc3m_train_subset.json, coco_val.json
#     $DATA_ROOT/datasets/cc3m_subset_100k/...
#     $DATA_ROOT/datasets/mscoco_val/mscoco_val2014_subset_5k/...
#     $DATA_ROOT/datasets/imagenet/val/<1000 class folders>/...
#  File IDs = the Google-Drive links of the official course README.
#  If gdown fails (Drive quota), download the 4 files in a browser, upload them with
#  MobaXterm into $DATA_ROOT/downloads/ and run this script again (it skips downloads
#  that already exist).
# =====================================================================================
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

DL="$DATA_ROOT/downloads"
mkdir -p "$DL" "$DATA_ROOT/datasets/imagenet" "$DATA_ROOT/clip_train"

declare -A FILES=(
  ["cc3m_subset_100k.tar.gz"]="142zQjlOw0Xw4tKzXMrQjYE6NtGRTeasT"
  ["mscoco_val.tar.gz"]="142tMsnclHTTPpnTXHSeNgTUlBk4She6o"
  ["clip_train.tar.gz"]="142xxRoMaHxX3BIfCw_1b_G_dgu-02Yq3"
  ["val.tar"]="1NXhfhwFy-nhdABACkodgYqm9pomDKE39"
)

# ---- 1. download (skip files that are already there) ----
for f in "${!FILES[@]}"; do
  if [ -s "$DL/$f" ]; then echo "[data] $f already downloaded"; continue; fi
  echo "[data] downloading $f ..."
  gdown "https://drive.google.com/uc?id=${FILES[$f]}" -O "$DL/$f" || {
    echo "[data] gdown FAILED for $f. Download it manually from the course Drive folder and put it in $DL/"; exit 1; }
done

# ---- 2. extract into the expected places (skip if already extracted) ----
[ -d "$DATA_ROOT/clip_train" ] && [ -f "$DATA_ROOT/clip_train/cc3m_train_subset.json" ] || tar -xzf "$DL/clip_train.tar.gz" -C "$DATA_ROOT"
[ -d "$DATA_ROOT/datasets/cc3m_subset_100k" ] || tar -xzf "$DL/cc3m_subset_100k.tar.gz" -C "$DATA_ROOT/datasets"
[ -d "$DATA_ROOT/datasets/mscoco_val" ] || tar -xzf "$DL/mscoco_val.tar.gz" -C "$DATA_ROOT/datasets"
[ -d "$DATA_ROOT/datasets/imagenet/val" ] || tar -xf "$DL/val.tar" -C "$DATA_ROOT/datasets/imagenet"

# ---- 3. repair the layout if an archive had an extra top-level folder ----
fix() {  # fix <expected path> <name to search for>
  if [ ! -e "$1" ]; then
    found=$(find "$DATA_ROOT" -path "$DL" -prune -o -name "$2" -print -quit)
    if [ -n "$found" ]; then mkdir -p "$(dirname "$1")"; ln -sfn "$found" "$1"; echo "[data] linked $1 -> $found"; fi
  fi
}
fix "$DATA_ROOT/clip_train/cc3m_train_subset.json" cc3m_train_subset.json
fix "$DATA_ROOT/clip_train/coco_val.json" coco_val.json
fix "$DATA_ROOT/datasets/cc3m_subset_100k" cc3m_subset_100k
fix "$DATA_ROOT/datasets/mscoco_val/mscoco_val2014_subset_5k" mscoco_val2014_subset_5k

# ---- 4. verify ----
python - <<EOF
import json, os
R = "$DATA_ROOT"
ok = True
def chk(p, what):
    global ok
    e = os.path.exists(p); ok &= e
    print(("  OK   " if e else "  MISSING ") + what + " -> " + p)
chk(f"{R}/clip_train/cc3m_train_subset.json", "train captions")
chk(f"{R}/clip_train/coco_val.json", "coco captions")
chk(f"{R}/datasets/cc3m_subset_100k", "train images")
chk(f"{R}/datasets/mscoco_val/mscoco_val2014_subset_5k", "coco images")
chk(f"{R}/datasets/imagenet/val", "imagenet val")
if ok:
    tr = json.load(open(f"{R}/clip_train/cc3m_train_subset.json"))
    co = json.load(open(f"{R}/clip_train/coco_val.json"))
    n_cls = len([d for d in os.listdir(f"{R}/datasets/imagenet/val") if os.path.isdir(os.path.join(f"{R}/datasets/imagenet/val", d))])
    n_img = sum(len(fs) for _, _, fs in os.walk(f"{R}/datasets/imagenet/val"))
    print(f"  train pairs: {len(tr)} | coco images: {len(co)} | imagenet classes: {n_cls}, images: {n_img}")
    assert n_cls == 1000, "ImageNet val must have 1000 class folders for zero-shot evaluation"
    first = os.path.join(f"{R}/datasets/cc3m_subset_100k", tr[0]["image"])
    print("  first train image exists:", os.path.exists(first), first)
print("DATA READY" if ok else "DATA NOT READY - see MISSING lines above")
EOF
