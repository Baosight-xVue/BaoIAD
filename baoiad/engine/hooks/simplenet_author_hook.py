"""Checkpoint selection for the pinned SimpleNet training recipe."""

from operator import ge

from baoiad.engine.hooks.safe_logging_checkpoint_hook import SafeLoggingCheckpointHook
from baoiad.registry import HOOKS


@HOOKS.register_module()
class SimpleNetAuthorCheckpointHook(SafeLoggingCheckpointHook):
    """Select by image AUROC, using pixel AUROC to break exact ties."""

    _image_metric = 'ad/image_auroc'
    _pixel_metric = 'ad/pixel_auroc'
    _pixel_state_key = 'simplenet_best_pixel_auroc'

    def __init__(self, **kwargs):
        super().__init__(save_best=self._image_metric, rule='greater', **kwargs)
        # The parent may replace a checkpoint on an image tie once the
        # two-metric comparison below has accepted the candidate.
        self.is_better_than[self._image_metric] = ge

    def _save_best_checkpoint(self, runner, metrics):
        image = float(metrics[self._image_metric])
        pixel = float(metrics[self._pixel_metric])
        state = runner.message_hub.runtime_info
        best_image = state.get('best_score', float('-inf'))
        best_pixel = state.get(self._pixel_state_key, float('-inf'))
        if not (image, pixel) > (best_image, best_pixel):
            return
        runner.message_hub.update_info(self._pixel_state_key, pixel)
        super()._save_best_checkpoint(runner, {**metrics, self._image_metric: image})
