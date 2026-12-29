"""Runtime options shared by command-line entry points."""
import os
from pathlib import Path


def select_cpu():
    # MMEngine caches the selected device on import, including MPS on macOS.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from mmengine.device import utils
    utils.DEVICE = "cpu"
    if utils.get_device() != "cpu":
        raise RuntimeError("MMEngine did not select the requested CPU device.")


def check_launcher(cfg):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and cfg.get("launcher", "none") == "none":
        raise ValueError("Multi-process training requires a distributed launcher. "
                         "For torchrun use --cfg-options launcher=pytorch.")


def resume_checkpoint(work_dir):
    pointer = Path(work_dir) / "last_checkpoint"
    if not pointer.is_file():
        raise FileNotFoundError(f"Cannot resume without {pointer}")
    value = pointer.read_text().strip()
    checkpoint = Path(value)
    if not checkpoint.is_absolute() and not checkpoint.is_file():
        checkpoint = pointer.parent / checkpoint
    if not value or not checkpoint.is_file():
        raise FileNotFoundError(f"Invalid checkpoint recorded in {pointer}: {value!r}")
    return str(checkpoint)


def apply_runtime_overrides(cfg) -> None:
    """Apply compile settings after resolving command-line overrides."""
    disable_compile = bool(
        cfg.get('runtime_disable_compile', False)
        or cfg.get('train_disable_compile', False)
        or cfg.get('benchmark_disable_compile', False)
    )
    if not disable_compile:
        return

    os.environ['TORCH_COMPILE_DISABLE'] = '1'
    os.environ['TORCHDYNAMO_DISABLE'] = '1'
    for key in ['compile', 'compile_cfg', 'compile_options']:
        cfg.pop(key, None)
    model_wrapper_cfg = cfg.get('model_wrapper_cfg', None)
    if isinstance(model_wrapper_cfg, dict):
        wrapper_type = str(model_wrapper_cfg.get('type', ''))
        if 'compile' in wrapper_type.lower():
            cfg.pop('model_wrapper_cfg', None)
