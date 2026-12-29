"""Deploy a fitted MVTec AnomalyDINO bank with GPU FAISS."""
default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.anomalydino_author_runtime'], allow_failed_imports=False)
native_require_cls_name = True
model = dict(
    type='AnomalyDINOAuthorDeployDetector', asset_root='anomalydino-assets',
    model_name='dinov2_vitb14', category='bottle', bank_receipt_sha256='',
)
test_pipeline = [dict(type='AnomalyDINOAuthorInput')]
