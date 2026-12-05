#!/usr/bin/env bash
# Lane model: convert BDD100K lane labels -> train SDLane from scratch -> export -> INT8 -> check.
# Run after runpod/get_bdd100k.sh. Can run on the same pod as the detector (one after the other),
# or on a second pod sharing the network volume.
#
#   bash runpod/pipeline_lanes.sh
set -euo pipefail
cd "$(dirname "$0")/.."
W=/workspace/data
EPOCHS=${EPOCHS:-60}
BATCH=${BATCH:-128}
WK="${WORKERS:+--workers $WORKERS} ${GPU_MEM:+--gpu-mem $GPU_MEM}"
L=$W/lanes
# v2 format (6 slots incl. curbs, 7 line types, stop lines + crosswalks): new dirs so old v1 JSONs are not reused

# a .done marker means the conversion finished (an interrupted one is redone)
conv() { [ -f $L/$1.done ] || { rm -rf $L/$1; python data/convert_lanes.py "${@:2}" --out $L/$1 && touch $L/$1.done; }; }
conv v2_bdd_train bdd --root $W/bdd100k --split train
conv v2_bdd_val   bdd --root $W/bdd100k --split val
if [ -d $W/tusimple ]; then conv v2_tusimple tusimple --root $W/tusimple; fi
python data/convert_lanes.py stats $L/v2_bdd_train

# lists (absolute paths); TuSimple, if present, joins training only
find $L/v2_bdd_train -name '*.json' > $L/train.txt
[ -d $L/v2_tusimple ] && find $L/v2_tusimple -name '*.json' >> $L/train.txt
find $L/v2_bdd_val -name '*.json' > $L/val.txt
echo "lanes: train $(wc -l < $L/train.txt), val $(wc -l < $L/val.txt)"

python train/train_lanes.py --list-dir $L --epochs $EPOCHS --batch $BATCH $WK --out runs/lanes

CAL=$W/own; [ -d $CAL ] || CAL=$W/bdd100k/images/100k/val
python export/export_lanes.py runs/lanes/best.pt --out deploy_lanes --calib-src $CAL --calib-n 200
bash export/quantize.sh deploy_lanes lanes
python export/export_lanes.py runs/lanes/best.pt --out deploy_lanes --check-list $L/val.txt
echo "copy deploy_lanes/sdlane-int8.ncnn.{param,bin} and deploy_lanes/sdlane.json into android/models/"
