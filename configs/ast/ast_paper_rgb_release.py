"""Inference configuration for the AST RGB student."""

_base_ = ['./ast_effnet_b5_768_mvtec_strict.py']
custom_imports = dict(imports=['baoiad.deploy.ast_rgb'], allow_failed_imports=False)
model = dict(type='ASTPaperRGBDetector', channels_hidden_teacher=1024, clamp=3.0,
             backbone=dict(weights_path='ast-author-backbone'))
