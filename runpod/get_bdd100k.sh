#!/usr/bin/env bash
# Download BDD100K images + detection labels onto the RunPod volume.
# Official host (moved from Berkeley to ETH Zurich, see bdd100k/bdd100k commit 9ac17c6):
#   https://dl.cv.ethz.ch/bdd100k/data/
# No login. Downloading means you accept the BDD100K license (non-commercial research use).
#
#   bash runpod/get_bdd100k.sh /workspace/data/bdd100k
set -euo pipefail
BASE=https://dl.cv.ethz.ch/bdd100k/data
OUT="${1:-/workspace/data/bdd100k}"
mkdir -p "$OUT" && cd "$OUT"

# Read the directory index so we don't depend on guessed filenames.
INDEX=$(curl -fsSL "$BASE/")
pick() { echo "$INDEX" | grep -oE "href=\"[^\"]*$1[^\"]*\.zip\"" | sed -E 's/href="([^"]+)"/\1/' | head -1; }

IMGS_TRAIN=$(pick '100k_images_train')
IMGS_VAL=$(pick '100k_images_val')
DET=$(pick 'det_20_labels')
LANE=$(pick 'lane_labels')   # lane markings, same images (for the lane model)
for f in "$IMGS_TRAIN" "$IMGS_VAL" "$DET"; do
  if [ -z "$f" ]; then
    echo "couldn't find an expected file in $BASE/ ; listing what's there:"; echo "$INDEX" | grep -oE 'href="[^"]+\.zip"'
    exit 1
  fi
done

[ -z "$LANE" ] && echo "note: no lane label zip found in the index; lane training will need it"
for f in "$DET" $LANE "$IMGS_VAL" "$IMGS_TRAIN"; do   # ~5.3 GB train images, ~0.8 GB val
  echo "downloading $f"
  curl -fL -C - -o "$(basename "$f")" "$BASE/$(basename "$f")"
  unzip -q -n "$(basename "$f")" -d "$OUT/.."
done
echo "done. Expect $OUT/images/100k/{train,val}, $OUT/labels/det_20/det_{train,val}.json"
echo "      and lane labels: $(find "$OUT/labels" -name 'lane_train.json' | head -1)"
ls "$OUT/images/100k" "$OUT/labels/det_20" || true
