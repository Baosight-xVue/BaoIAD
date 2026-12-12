## RAD

> Is Task-Specific Training Necessary for Anomaly Detection?

- **Paper**: [ICML'2026](https://proceedings.mlr.press/v306/zhang26ck.html)
- **Original code**: [longkukuhi/RAD](https://github.com/longkukuhi/RAD)
- **Implementation source**: [Anomalib · rad](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/rad)
- **Category**: Feature-memory / density

RAD retrieves normal images and compares their patches with the query at corresponding locations. Build the shared memory bank before scoring individual categories.

### Configs

| Config | Description |
|--------|-------------|
| [`rad.py`](rad.py) | Fit a shared bank for carpet and grid |
| [`rad_author_shared_deploy.py`](rad_author_shared_deploy.py) | Deploy the frozen 15-category bank |
| [`rad_author_shared_mvtec.py`](rad_author_shared_mvtec.py) | Evaluate one category against the shared MVTec AD bank |
