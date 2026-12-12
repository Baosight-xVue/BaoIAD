"""Tensor extraction for the Amazon PatchCore WR50-224 release."""

from copy import deepcopy

from torch import Tensor, nn


class AmazonPatchCoreEncoder(nn.Module):
    """Expose the two tensors consumed by the original PatchCore embedding."""

    def __init__(self, stem: nn.Sequential, layer2: nn.Module, layer3: nn.Module) -> None:
        super().__init__()
        self.stem = stem
        self.layer2 = layer2
        self.layer3 = layer3

    @classmethod
    def from_author_aggregator(cls, aggregator: nn.Module) -> "AmazonPatchCoreEncoder":
        """Copy the loaded, eval-mode encoder with its post-probe BN buffers."""
        aggregator_type = type(aggregator)
        if (
            aggregator_type.__module__ != "patchcore.common"
            or aggregator_type.__name__ != "NetworkFeatureAggregator"
            or tuple(aggregator.layers_to_extract_from) != ("layer2", "layer3")
        ):
            raise ValueError("Expected the Amazon layer2/layer3 release feature aggregator.")

        backbone = aggregator.backbone
        backbone_type = type(backbone)
        if (backbone_type.__module__, backbone_type.__name__) != ("torchvision.models.resnet", "ResNet"):
            raise ValueError("Expected the torchvision ResNet release backbone.")
        stages = (
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
        )
        if aggregator.training or any(module.training for stage in stages for module in stage.modules()):
            raise ValueError("Load the Amazon release and set it to eval before copying the encoder.")

        # Amazon hooks the final blocks of its captured stages. The layer3
        # callback stops the full ResNet forward by raising an exception.
        capture_ids = {}
        hook_memo = {}
        for name, stage in (("layer2", backbone.layer2), ("layer3", backbone.layer3)):
            [(hook_id, hook)] = list(stage[-1]._forward_hooks.items())
            if (
                type(hook).__module__ != "patchcore.common"
                or type(hook).__name__ != "ForwardHook"
                or hook.hook_dict is not aggregator.outputs
                or hook.layer_name != name
                or hook.raise_exception_to_break != (name == "layer3")
            ):
                raise ValueError(f"Unexpected Amazon capture hook on {name}.")
            capture_ids[stage[-1]] = hook_id
            hook_memo[id(hook)] = hook

        for module in (backbone, *(module for stage in stages for module in stage.modules())):
            capture_id = capture_ids.get(module)
            expected = set() if capture_id is None else {capture_id}
            if module._forward_pre_hooks or set(module._forward_hooks) != expected:
                raise ValueError("Unexpected forward hook on the Amazon release encoder.")

        conv1, bn1, relu, maxpool, layer1, layer2, layer3 = deepcopy(stages, hook_memo)
        del layer2[-1]._forward_hooks[capture_ids[backbone.layer2[-1]]]
        del layer3[-1]._forward_hooks[capture_ids[backbone.layer3[-1]]]
        return cls(nn.Sequential(conv1, bn1, relu, maxpool, layer1), layer2, layer3).eval()

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        layer2 = self.layer2(self.stem(images))
        layer3 = self.layer3(layer2)
        return {"layer2": layer2, "layer3": layer3}
