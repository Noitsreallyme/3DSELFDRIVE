#!/usr/bin/env bash
# Full train -> export -> INT8 run on RunPod. Edit the paths at the top.
#
#   bash runpod/pipeline.sh
# Stage A trains from random init on public data; stage B adapts to your own footage.
set -euo pipefail
cd "$(dirname "$0")/.."
W=/workspace/data            # where raw datasets live
EPOCHS_A=${EPOCHS_A:-120}
EPOCHS_B=${EPOCHS_B:-40}
IMGSZ=${IMGSZ:-320}   # Galaxy A16 tier; use 416 on a Snapdragon 7/8-class phone
BATCH=${BATCH:-128}
WK="${WORKERS:+--workers $WORKERS} ${GPU_MEM:+--gpu-mem $GPU_MEM}"   # loader workers (train_all.sh splits the CPUs)

# 1. public data -> our class space
[ -d $W/public/bdd_train ] || python data/convert_public.py bdd  --root $W/bdd100k --split train --out $W/public/bdd_train
[ -d $W/public/bdd_val ]   || python data/convert_public.py bdd  --root $W/bdd100k --split val   --out $W/public/bdd_val
if [ -d $W/lisa ] && [ ! -d $W/public/lisa ]; then python data/convert_public.py lisa --root $W/lisa --out $W/public/lisa; fi

PUB="$W/public/bdd_train $W/public/bdd_val"; [ -d $W/public/lisa ] && PUB="$PUB $W/public/lisa"
# Optional (SHRINK=1): one-time 640-px copies. JPEG decoding already runs on the GPU, so this
# mainly saves disk reads; useful on slow network volumes.
if [ "${SHRINK:-0}" = "1" ]; then
  python data/shrink.py det $PUB --suffix _640
  PUB=$(for d in $PUB; do printf "%s_640 " "$d"; done)
fi
python data/build_dataset.py --public $PUB --out $W/ds_public --val 0.05

# 2. stage A: from scratch
python train/train.py --data $W/ds_public/data.yaml --imgsz $IMGSZ --batch $BATCH --epochs $EPOCHS_A \
    $WK --out runs/stageA

# 3. stage B: your footage (skip if none labeled yet)
if [ -d $W/own ]; then
  python data/build_dataset.py --own $W/own --public $W/public/bdd_val --public-cap 3000 --out $W/ds_own --val 0.15
  python train/train.py --data $W/ds_own/data.yaml --init runs/stageA/best.pt --imgsz $IMGSZ --batch $BATCH \
      --epochs $EPOCHS_B --lr 5e-4 --mosaic 0.3 --warmup 1 $WK --out runs/stageB
  BEST=runs/stageB/best.pt; CAL=$W/own; VAL=$W/ds_own/val.txt
else
  BEST=runs/stageA/best.pt; CAL=$W/bdd100k/images/100k/val; VAL=$W/ds_public/val.txt
fi

# 4. export + INT8 + accuracy check
python export/export.py $BEST --out deploy --imgsz $IMGSZ --calib-src $CAL --calib-n 200
bash export/quantize.sh deploy
python export/check_quant.py deploy --list $VAL --n 1000
echo "copy deploy/sdnet-int8.ncnn.{param,bin} and deploy/sdnet.json into the app's assets/"
