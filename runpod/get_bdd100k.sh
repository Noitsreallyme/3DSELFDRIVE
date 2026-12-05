#!/usr/bin/env bash
# Download BDD100K images + labels onto the RunPod volume, verify them, unpack them,
# and make sure the label files our converters read exist.
#
#   bash runpod/get_bdd100k.sh /workspace/data/bdd100k
#
# Sources, tried in order:
#   1. ETH Zurich (official since bdd100k/bdd100k commit 9ac17c6): https://dl.cv.ethz.ch/bdd100k/data/
#      -> 2020 detection labels (det_20) + lane labels
#   2. Berkeley's file server (plain HTTP): http://128.32.162.150/bdd100k/
#      -> bdd100k_images_100k.zip + bdd100k_labels.zip (2018 per-image labels, adapted below)
# Plain HTTP can be tampered with in transit, so archives are checked against known md5s:
#  - "official": published in BDD100K's docs,
#    https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst
#    (these describe the ETH-era packaging).
#  - "pinned": Berkeley's server re-packaged the zips (dated Feb 2025), so they don't match the
#    official md5s. These hashes are what our pod downloaded on 2026-12-05 (trust on first use:
#    they detect any *later* change, not a change before that day). Contents were sanity-checked
#    (expected file counts, JSON parses, no unsafe paths).
# Any other hash stops the script. Every archive is also scanned for unsafe paths before unpacking.
# Downloading means you accept the BDD100K license (non-commercial research use).
set -euo pipefail
OUT="${1:-/workspace/data/bdd100k}"
PARENT="$(dirname "$OUT")"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ETH=https://dl.cv.ethz.ch/bdd100k/data
BERK=http://128.32.162.150/bdd100k
mkdir -p "$OUT" && cd "$OUT"

# Official md5s (bdd100k/bdd100k doc/source/download.rst). Empty = not published: zip test only.
declare -A MD5=(
  # official (BDD100K docs)        pinned (Berkeley server, Feb 2025 packaging)
  [bdd100k_images_100k.zip]="5a0359c86a0b8713adab1eee9a3041cb c7a1d4db9af5a4691d5f6fee2a62e132"
  [bdd100k_labels.zip]="e21be3e7d6a07ee439faf61e769667e4 2d0165fd89b11025206e21a25ae1089d"
)

fetch() {  # url file
  if command -v aria2c >/dev/null; then
    aria2c -q -x16 -s16 -c -o "$2" "$1"
  else
    curl -fL -C - -o "$2" "$1"
  fi
}

verify() {  # file -> 0 if ok
  local f="$1" want="${MD5[$1]:-}"
  if [ -n "$want" ]; then
    local got; got=$(md5sum "$f" | cut -d' ' -f1)
    case " $want " in
      *" $got "*) echo "md5 ok: $f ($got)" ;;
      *) echo "MD5 MISMATCH for $f: got $got, expected one of: $want" >&2; return 1 ;;
    esac
  else
    unzip -tq "$f" >/dev/null || { echo "zip test failed: $f" >&2; return 1; }
    echo "zip ok: $f"
  fi
}

get() {  # url file: reuse a valid existing file, else download and verify (fails the script on mismatch)
  if [ -f "$2" ] && verify "$2"; then return 0; fi
  echo "downloading $2"
  fetch "$1" "$2"
  verify "$2"
}

have_images() { [ -d "$OUT/images/100k/train" ] && [ -d "$OUT/images/100k/val" ]; }

# Unpack so that images end up in $OUT/images/100k/{train,val} and labels in $OUT/labels/,
# whatever the archive's top folder is (bdd100k/..., images/..., 100k/..., or bare json files).
unpack() {  # zip
  local z="$1" first dest
  if unzip -Z1 "$z" | grep -qE '(^/|(^|/)\.\.(/|$))'; then
    echo "unsafe paths in $z, refusing to unpack" >&2; return 1
  fi
  first=$(unzip -Z1 "$z" | grep -v '^__MACOSX' | head -1)
  case "$first" in
    bdd100k/*)            dest="$PARENT" ;;
    images/*|labels/*)    dest="$OUT" ;;
    100k/*|10k/*)         dest="$OUT/images" ;;
    *.json)               dest="$OUT/labels" ;;
    *) echo "unknown layout in $z (first entry: $first)" >&2; return 1 ;;
  esac
  mkdir -p "$dest"
  echo "unpacking $z -> $dest"
  unzip -q -n "$z" -d "$dest"
}

# Earlier runs may have unpacked the Berkeley images zip to $PARENT/100k: adopt it.
if ! have_images && [ -d "$PARENT/100k/train" ]; then
  mkdir -p "$OUT/images" && ln -sfn "$PARENT/100k" "$OUT/images/100k"
  echo "linked $PARENT/100k -> $OUT/images/100k"
fi
# Same for label json files unpacked somewhere under $PARENT.
if [ ! -f "$OUT/labels/bdd100k_labels_images_train.json" ]; then
  for f in $(find "$PARENT" -maxdepth 4 -name 'bdd100k_labels_images_*.json' -not -path "$OUT/labels/*" 2>/dev/null); do
    mkdir -p "$OUT/labels" && ln -sfn "$f" "$OUT/labels/$(basename "$f")" && echo "linked $f"
  done
fi

# ---------- source 1: ETH ----------
eth_ok=0
if INDEX=$(curl -fsSL --max-time 20 "$ETH/" 2>/dev/null); then
  pick() { echo "$INDEX" | grep -oE "href=\"[^\"]*$1[^\"]*\.zip\"" | sed -E 's/href="([^"]+)"/\1/' | head -1; }
  IT=$(pick '100k_images_train'); IV=$(pick '100k_images_val'); DET=$(pick 'det_20_labels'); LANE=$(pick 'lane_labels')
  if [ -n "$IT" ] && [ -n "$IV" ] && [ -n "$DET" ]; then
    for f in "$DET" $LANE "$IV" "$IT"; do
      b=$(basename "$f"); get "$ETH/$b" "$b"; unpack "$b"
    done
    eth_ok=1
  fi
else
  echo "ETH mirror unreachable, falling back to Berkeley's server (md5-verified)"
fi

# ---------- source 2: Berkeley (plain HTTP, md5-verified) ----------
if [ $eth_ok -eq 0 ]; then
  if ! have_images; then
    get "$BERK/bdd100k_images_100k.zip" bdd100k_images_100k.zip
    unpack bdd100k_images_100k.zip
  elif [ -f bdd100k_images_100k.zip ]; then
    verify bdd100k_images_100k.zip   # already unpacked: still check what it came from
  fi
  if [ ! -f "$OUT/labels/bdd100k_labels_images_train.json" ] && [ ! -f "$OUT/labels/det_20/det_train.json" ]; then
    get "$BERK/bdd100k_labels.zip" bdd100k_labels.zip
    unpack bdd100k_labels.zip
  elif [ -f bdd100k_labels.zip ]; then
    verify bdd100k_labels.zip
  fi
fi

# 2018 per-image labels -> det_20 + lane files (no-op if they already exist)
if [ ! -f "$OUT/labels/det_20/det_train.json" ] || [ -z "$(find "$OUT/labels" -name 'lane_train.json' 2>/dev/null | head -1)" ]; then
  python3 "$HERE/data/bdd_perimage_to_det20.py" --root "$OUT"
fi

have_images || { echo "images missing under $OUT/images/100k" >&2; exit 1; }
# sanity: BDD100K has 70,000 train and 10,000 val images
NT=$(find -L "$OUT/images/100k/train" -name '*.jpg' | wc -l); NV=$(find -L "$OUT/images/100k/val" -name '*.jpg' | wc -l)
if [ "$NT" -lt 69000 ] || [ "$NV" -lt 9900 ]; then echo "warning: expected ~70000/10000 images, found $NT/$NV" >&2; fi
echo "ready: $NT train images, $NV val images"
echo "detection labels: $(ls "$OUT"/labels/det_20/det_*.json | tr '\n' ' ')"
echo "lane labels:      $(find "$OUT/labels" -name 'lane_*.json' | tr '\n' ' ')"
