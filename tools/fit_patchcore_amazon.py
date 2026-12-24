"""Fit one Amazon WR50-224 PatchCore FAISS index from normal MVTec Train data."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--category', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    import faiss
    import torch
    from mmengine import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner

    from baoiad import register_all_modules
    from baoiad.registry import MODELS
    from baoiad.runtime import configure_offline_mode
    from baoiad.utils.alignment_probe import set_global_seed

    configure_offline_mode(args.offline)
    register_all_modules()
    init_default_scope('baoiad')
    cfg = Config.fromfile(ROOT/'configs/patchcore/patchcore_wrn50_224_mvtec_amazon_release.py')
    loader = cfg.test_dataloader
    loader.update(batch_size=2, num_workers=args.num_workers, persistent_workers=False, pin_memory=True)
    loader.dataset.update(data_root=str(args.data_root), cls_names=[args.category], split='train')
    dataloader = Runner.build_dataloader(loader)

    set_global_seed(args.seed)
    if args.device == 'cuda':
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    model = MODELS.build(dict(cfg.model, category=args.category, index_path=None)).to(args.device).eval()
    total_patches, index = model.fit_normal_index(dataloader)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as pending:
        faiss.write_index(index, pending.name)
        os.link(pending.name, args.output)
    print(json.dumps(dict(
        recipe=cfg.source_variant, category=args.category, device=args.device, seed=args.seed,
        train_images=len(dataloader.dataset), patches=total_patches, vectors=index.ntotal,
        index=str(args.output.resolve()),
    )))


if __name__ == '__main__':
    main()
