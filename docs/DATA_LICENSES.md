# Data licenses

| Data | Used for | License | Commercial use |
|---|---|---|---|
| BDD100K images + labels (bdd-data.berkeley.edu, ETH mirror) | detector + lane training | UC Regents, deposited in the BAIR Open Research Commons (2021) | **No**, except for BDD / BAIR Commons members, or with a license from UC Berkeley's Office of Technology Licensing |
| BDD100K toolkit code (github.com/bdd100k/bdd100k) | not used (we wrote our own converters) | BSD 3-Clause | yes |
| TuSimple lane benchmark (optional) | lane training | check before use | check before use |
| Your own dashcam footage, labeled by you | stage B fine-tune | yours | yes |
| Zenseact Open Dataset (ZOD Frames), zod.zenseact.com (access on request) | detector yaw + 3D size heads (data/convert_zod.py) | CC BY-SA 4.0 (data); devkit MIT | **yes**, with attribution; share-alike applies to the data and adaptations of it; Zenseact's privacy notice must accompany public display; "not intended for military use" |
| comma.ai openpilot driving model (driving_supercombo.onnx) | lanes, road edges, lead car, path on the phone (tools/openpilot/prepare_openpilot.py) | MIT (openpilot repo) | yes, keep the MIT notice; not trained by us (the owner chose to add it) |

The BDD100K data license (doc/source/license.rst in the toolkit repo) grants use "for educational,
research, and not-for-profit purposes, without fee"; commercial rights are granted only to BDD and
BAIR Commons members and their affiliates, and it points everyone else to UC Berkeley's Office of
Technology Licensing.

What this means here:
- Training and testing this prototype on BDD100K is fine (research / not for profit).
- A product sold with weights trained on BDD100K needs a commercial license from UC Berkeley first,
  or the models retrained only on data you have commercial rights to (your own footage, plus
  datasets licensed for commercial use).
- The pipeline already supports the second path: label your own footage (data/autolabel.py → CVAT),
  then train with `build_dataset.py --own` and no `--public`. Keep the data sources of each released
  model written down.

This is a reading of the license text, not legal advice.
