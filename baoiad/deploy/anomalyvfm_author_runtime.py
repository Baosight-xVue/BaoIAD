"""The accepted AnomalyVFM RADIO/DoRA graph and its author host boundary."""

import ast
from hashlib import sha256
from importlib.machinery import ModuleSpec
from json import loads
from pathlib import Path
import sys
from types import FunctionType, ModuleType, SimpleNamespace

from mmengine.model import BaseModel
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import torchvision.transforms as T
import torchvision.transforms.v2 as T2

from baoiad.deploy.bundle import file_sha256
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS, TRANSFORMS


AUTHOR_SHA = '0703e256804b51967047939ece4280b43d2168c282452ae7bafe77496716bde8'
RADIO_SHA = 'efc6dcb3a6fa676b4dc73f9914f85fd249f22dfa170ca170aab91bcd2f00af1f'
BASE_SHA = '50324e8cb086885126a896ad9ecbac46355cf0e4c1d8363763b01693a4618ff1'
BASE_BYTES = 1104806006
BASE_URL = 'https://huggingface.co/nvidia/RADIO/resolve/main/radio-v2.5-l_half.pth.tar?download=true'
IMAGE_SIZE, FEATURE_SIDE, MASK_SIZE = 768, 48, 96


def verified_sources(root: str, manifest: str, identity: str) -> Path:
    root = Path(root).resolve(strict=True)
    manifest = Path(manifest).resolve(strict=True)
    if file_sha256(manifest) != identity:
        raise ValueError('AnomalyVFM source manifest drifted.')
    files = loads(manifest.read_text())['files']
    members = {file.relative_to(root).as_posix() for file in root.rglob('*')
               if file.is_file() and '__pycache__' not in file.parts and file.suffix != '.pyc'}
    if members != set(files):
        raise ValueError('AnomalyVFM source membership drifted.')
    for name, proof in files.items():
        file = (root / name).resolve(strict=True)
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError(f'AnomalyVFM source path escaped its configured root: {name}')
        if file.stat().st_size != proof['bytes'] or file_sha256(file) != proof['sha256']:
            raise ValueError(f'AnomalyVFM source bytes drifted: {name}')
    return root


def source_package(name, path):
    package = sys.modules.get(name)
    if package is None:
        package = ModuleType(name)
        package.__package__ = name
        package.__path__ = [str(path)]
        package.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        sys.modules[name] = package
    return package


def execute_source(name, path, renamed_import=None):
    cached = sys.modules.get(name)
    if cached is not None:
        return cached
    tree = ast.parse(path.read_text(), filename=str(path))
    if renamed_import is not None:
        old, new = renamed_import
        for statement in tree.body:
            if isinstance(statement, ast.ImportFrom) and (statement.module or '').startswith(old + '.'):
                statement.module = new + statement.module[len(old):]
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = name.rpartition('.')[0]
    sys.modules[name] = module
    try:
        exec(compile(tree, str(path), 'exec'), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def author_modules(author_src, author_manifest, radio_src, radio_manifest, radio_base):
    author = verified_sources(author_src, author_manifest, AUTHOR_SHA)
    radio = verified_sources(radio_src, radio_manifest, RADIO_SHA)
    base = Path(radio_base).resolve(strict=True)
    if base.stat().st_size != BASE_BYTES or file_sha256(base) != BASE_SHA:
        raise ValueError('AnomalyVFM pinned NVIDIA RADIO base weights drifted.')

    key = sha256(f'{author}\n{radio}'.encode()).hexdigest()[:20]
    author_package, radio_package = f'_bao_vfm_author_{key}', f'_bao_vfm_radio_{key}'
    source_package(author_package, author)
    source_package(f'{author_package}.peft_local', author / 'peft_local')
    source_package(radio_package, radio)
    hub = execute_source(f'{radio_package}.hubconf', radio / 'hubconf.py',
                         ('radio', f'{radio_package}.radio'))
    for name in ('peft_wrapper', 'peft_func'):
        source = author / 'peft_local' / f'{name}.py'
        peft = execute_source(f'{author_package}.peft_local.{name}', source,
                              ('peft_local', f'{author_package}.peft_local'))
    heads = execute_source(f'{author_package}.decoder', author / 'decoder.py')

    def load_hub(repo, entry, **options):
        if (repo, entry, options) != (
            'NVlabs/RADIO', 'radio_model', {'version': 'radio_v2.5-l', 'skip_validation': True}
        ):
            raise RuntimeError('AnomalyVFM author requested an unexpected Hub entry.')
        local_loads = []

        def load_base(url, **kwargs):
            if url != BASE_URL or kwargs != {'progress': True, 'map_location': 'cpu'} or local_loads:
                raise RuntimeError('AnomalyVFM author requested an unexpected NVIDIA base asset.')
            local_loads.append(url)
            return torch.load(base, map_location='cpu', weights_only=False)

        # Give this invocation its own globals. The pinned Hub function resolves
        # its unchanged helpers from the verified module and only I/O is replaced.
        environment = {**vars(hub), 'load_state_dict_from_url': load_base}
        original = hub.radio_model
        local_hub = FunctionType(original.__code__, environment, original.__name__, original.__defaults__)
        local_hub.__kwdefaults__ = original.__kwdefaults__
        model = local_hub(version='radio_v2.5-l')
        if local_loads != [BASE_URL] or not type(model).__module__.startswith(f'{radio_package}.radio.'):
            raise RuntimeError('AnomalyVFM Hub did not load the specified NVIDIA RADIO base.')
        return model

    source = author / 'models' / 'radio.py'
    tree = ast.parse(source.read_text(), filename=str(source))
    backbone, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'RADIO']
    names = dict(__name__=__name__, nn=nn, T=T2, add_peft=peft.add_peft,
                 torch=SimpleNamespace(hub=SimpleNamespace(load=load_hub)))
    exec(compile(ast.Module(body=[backbone], type_ignores=[]), str(source), 'exec'), names)
    model = names['RADIO'](IMAGE_SIZE)
    model.add_peft(r=64, peft_type='dora')
    return model, heads.SimpleDecoder(1024, 1, 1), heads.SimplePredictor(3072)


@TRANSFORMS.register_module()
class AnomalyVFMAuthorDeployInput:
    def __init__(self):
        self.image = T2.Compose([T2.Resize((IMAGE_SIZE, IMAGE_SIZE)), T2.ToTensor()])
        self.mask = T.Compose([T.ToTensor(), T.Resize((MASK_SIZE, MASK_SIZE))])

    def __call__(self, row):
        with Image.open(row['img_path']) as image:
            row['ori_shape'] = (image.height, image.width)
            row['img'] = self.image(image.convert('RGB'))
        if row.get('gt_mask_path'):
            with Image.open(row['gt_mask_path']) as image:
                row['gt_mask'] = (self.mask(image.convert('L')) > 0.5).float().squeeze(0)
        else:
            row['gt_mask'] = torch.zeros((MASK_SIZE, MASK_SIZE))
        row['img_shape'] = (IMAGE_SIZE, IMAGE_SIZE)
        return row


class AnomalyVFMAuthorGraph(nn.Module):
    def __init__(self, model, decoder, predictor):
        super().__init__()
        self.model = model
        self.decoder = decoder
        self.predictor = predictor

    def _apply(self, fn, recurse=True):
        # The exporter applies .float() recursively to its PackedModule. Keep
        # the Hub-authored parameter dtypes while allowing device moves.
        def preserve_dtype(tensor):
            converted = fn(tensor)
            if converted.dtype == torch.float32 and tensor.is_floating_point():
                return converted.to(dtype=tensor.dtype)
            return converted

        return super()._apply(preserve_dtype, recurse)

    def forward(self, images):
        if not images.is_cuda or images.dtype != torch.float32:
            raise ValueError('AnomalyVFM author graph requires CUDA with an FP32 input and source FP16 autocast.')
        with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=True), \
                torch.autocast('cuda', dtype=torch.float16, cache_enabled=not torch.jit.is_tracing()):
            summary, features = self.model(images)
            features = features.permute(0, 2, 1).reshape(images.shape[0], -1, FEATURE_SIDE, FEATURE_SIDE)
            mask, _ = self.decoder(features)
            return mask, self.predictor(summary).reshape(-1).sigmoid()


def final_outputs(mask, score):
    # The source runs these stages after its FP16 autocast context.
    mask = F.interpolate(mask.sigmoid(), (MASK_SIZE, MASK_SIZE), mode='nearest').squeeze(1)
    return score.float(), F.avg_pool2d(mask, (5, 5), 1, 2).float()


@MODELS.register_module()
class AnomalyVFMAuthorDeployDetector(BaseModel):
    def __init__(self, author_src, author_manifest, radio_src, radio_manifest, radio_base,
                 data_preprocessor=None, init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.core = AnomalyVFMAuthorGraph(*author_modules(author_src, author_manifest, radio_src,
                                                        radio_manifest, radio_base))

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if isinstance(inputs, (list, tuple)):
            inputs = torch.stack(inputs)
        with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=True):
            outputs = self.core(inputs)
        if mode == 'tensor':
            return outputs
        if mode != 'predict':
            raise ValueError('AnomalyVFM author deployment only supports inference.')
        scores, masks = final_outputs(*outputs)
        return build_predict_results(data_samples, scores, masks.unsqueeze(1))
