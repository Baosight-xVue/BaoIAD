"""Inference from the UniNet author graph at revision 0c211bac."""
import copy
from types import SimpleNamespace

from PIL import Image
import torch
import torch.nn.functional as F
from mmengine.model import BaseModel
from torchvision import transforms as T

from baoiad.checkpoint import load_checkpoint
from baoiad.registry import MODELS, TRANSFORMS


@TRANSFORMS.register_module()
class UniNetAuthorInput:
    """Use the author's Lanczos image and nearest-neighbor mask transforms."""

    def __init__(self):
        self.image_transform = T.Compose([
            T.Resize((256, 256), T.InterpolationMode.LANCZOS),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.mask_transform = T.Compose([
            T.Resize((256, 256), T.InterpolationMode.NEAREST),
            T.ToTensor(),
        ])

    def __call__(self, row):
        with Image.open(row['img_path']) as image:
            row['img'] = self.image_transform(image.convert('RGB'))
        if row['gt_label']:
            with Image.open(row['gt_mask_path']) as mask:
                row['gt_mask'] = self.mask_transform(mask)
        else:
            row['gt_mask'] = torch.zeros(1, 256, 256)
        return row


@MODELS.register_module()
class UniNetAuthorDetector(BaseModel):
    """Run the author OC graph one image at a time and score one category."""

    requires_full_test_postprocess = True

    def __init__(self, category, task_checkpoint, source_teacher_checkpoint,
                 alpha=0.01, beta=3e-5):
        super().__init__()
        from UniNet_lib.de_resnet import de_wide_resnet50_2
        from UniNet_lib.mechanism import weighted_decision_mechanism
        from UniNet_lib.model import UniNet
        from UniNet_lib.resnet import wide_resnet50_2

        if not task_checkpoint or not source_teacher_checkpoint:
            raise ValueError('Specify the UniNet task and source teacher checkpoints.')
        state = load_checkpoint(task_checkpoint, trusted=False)
        if state['dfs']:
            raise ValueError('This inference graph expects the author training-only DFS state.')
        teacher_state = load_checkpoint(source_teacher_checkpoint, trusted=False)
        recipe = SimpleNamespace(_class_=category, T=2.0)
        teacher, bottleneck = wide_resnet50_2(recipe, pretrained=False)
        teacher.load_state_dict(teacher_state, strict=True)
        teacher.layer4 = None
        teacher.fc = None
        target = copy.deepcopy(teacher)
        student = de_wide_resnet50_2(pretrained=False)
        for module, name in ((target, 'tt'), (bottleneck, 'bn'), (student, 'st')):
            module.load_state_dict(state[name], strict=True)
        self.source = UniNet(recipe, teacher, target, bottleneck, student, None)
        self.source.train_or_eval(type='eval')
        self._decide = weighted_decision_mechanism
        self.category = category
        self.alpha = alpha
        self.beta = beta
        self._pending = []

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict' or self.training:
            raise ValueError('UniNet author inference requires eval mode and predict.')
        if len(inputs) != 1 or len(data_samples) != 1 or data_samples[0].cls_name != self.category:
            raise ValueError('UniNet author inference expects batches of one from the bound category.')
        if not isinstance(inputs, torch.Tensor):
            inputs = torch.stack(inputs)
        teacher, student = self.source(inputs)
        distances = tuple(1 - F.cosine_similarity(t, s) for t, s in zip(teacher, student, strict=True))
        self._pending.append((data_samples[0], distances))
        return data_samples

    @torch.no_grad()
    def score_all(self):
        pending, self._pending = self._pending, []
        if not pending:
            raise ValueError('UniNet needs at least one image before scoring.')
        samples, distances = zip(*pending)
        by_scale = list(zip(*distances, strict=True))
        scores, maps = self._decide(len(samples), by_scale, self.alpha, self.beta)
        for sample, score, anomaly_map in zip(samples, scores, maps, strict=True):
            sample.pred_score = float(score.item())
            sample.pred_anomaly_map = torch.from_numpy(anomaly_map[None])
