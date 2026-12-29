"""Author AnomalyCLIP VisA epoch-15 release, evaluated on MVTec."""

default_scope = "baoiad"
custom_imports = dict(imports=["baoiad.deploy.anomalyclip_author_runtime"], allow_failed_imports=False)
source_variant = "anomalyclip-author-visa-epoch15-mvtec-dpam20-sigma4"
model = dict(type="AnomalyCLIPAuthorDeployDetector", reference_source="anomalyclip-author-source")
test_pipeline = [dict(type="AnomalyCLIPAuthorInput"), dict(type="PackADInputs")]
