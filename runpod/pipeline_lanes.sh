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
BATCH=${BATCH:-64}
L=$W/lanes

[ -d $L/bdd_train ] || python data/convert_lanes.py bdd --root $W/bdd100k --split train --out $L/bdd_train
[ -d $L/bdd_val ]   || python data/convert_lanes.py bdd --root $W/bdd100k --split val   --out $L/bdd_val
if [ -d $W/tusimple ] && [ ! -d $L/tusimple ]; then python data/convert_lanes.py tusimple --root $W/tusimple --out $L/tusimple; fi

# lists (absolute paths); TuSimple, if present, joins training only
find $L/bdd_train -name '*.json' > $L/train.txt
[ -d $L/tusimple ] && find $L/tusimple -name '*.json' >> $L/train.txt
find $L/bdd_val -name '*.json' > $L/val.txt
echo "lanes: train $(wc -l < $L/train.txt), val $(wc -l < $L/val.txt)"

python train/train_lanes.py --list-dir $L --epochs $EPOCHS --batch $BATCH --workers 12 --out runs/lanes

CAL=$W/own; [ -d $CAL ] || CAL=$W/bdd100k/images/100k/val
python export/export_lanes.py runs/lanes/best.pt --out deploy_lanes --calib-src $CAL --calib-n 200
bash export/quantize.sh deploy_lanes lanes
python export/export_lanes.py runs/lanes/best.pt --out deploy_lanes --check-list $L/val.txt
echo "copy deploy_lanes/sdlane-int8.ncnn.{param,bin} and deploy_lanes/sdlane.json into android/models/"
