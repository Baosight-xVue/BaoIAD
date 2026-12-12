# Evaluate SuperSimpleNet on MVTec AD

Use the Carpet checkpoint from the [ICPR implementation](https://github.com/blaz-r/SuperSimpleNet/tree/60d1e742c836bdd5cd24388ffb2250059faa2ec4). Extract the [authors’ archive](https://drive.google.com/file/d/1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5/view?usp=sharing) and locate `weights/0/mvtec/carpet/weights.pt`. Prepare MVTec AD and cache the torchvision Wide ResNet-50-2 weights before going offline. Run from the repository root after editing both paths.

```bash
export BAOIAD_DATA_ROOT=/path/to/datasets    # containing mvtec_ad/carpet/test
export SSN_CARPET_WEIGHT=/path/to/weights/0/mvtec/carpet/weights.pt
(
set -e
python - "$SSN_CARPET_WEIGHT" <<'PYTHON'
import hashlib
import sys
from pathlib import Path

digest = hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
if digest != "d22c1516d7143f03756d1cb78dc3d9417e50ed9b5e7dda410ffa62bb3eaa5274":
    raise SystemExit(f"Unexpected Carpet checkpoint SHA-256 {digest}")
PYTHON
python tools/test.py configs/supersimplenet/supersimplenet_256_mvtec_icpr_release.py \
  --cpu --offline --work-dir work_dirs/ssn_icpr_carpet \
  --cfg-options "model.release_checkpoint=$SSN_CARPET_WEIGHT"
)
```

The checksum identifies the ICPR run 0 checkpoint. The command evaluates 117 Carpet images with BaoIAD’s AU-PRO@0.30 metric. To use the authors’ scoring protocol, see the [SuperSimpleNet configuration guide](../../../configs/supersimplenet/README.md). The JIMS variant requires separate weights and configuration.
