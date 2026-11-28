"""Optional train-camera RGB calibration for datasets with mismatched cameras."""

import json
import hashlib
import math
from copy import copy
from pathlib import Path

from torch.utils.data import Dataset


def load_train_color_transforms(path):
    """Load finite per-camera affine RGB transforms from a calibration record."""
    record = json.loads(Path(path).read_text())
    if not isinstance(record, dict):
        raise ValueError('Training color calibration must be a JSON object')
    if record.get('color_recipe_version') != 'single_affine_rgb_clip_v1':
        raise ValueError('Training color calibration must specify single_affine_rgb_clip_v1')
    values = record.get('training_camera_transforms')
    if not isinstance(values, dict) or not values:
        raise ValueError('Training color calibration needs nonempty camera transforms')
    result = {}
    for name, transform in values.items():
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError('Training color calibration keys must be camera filenames')
        if not isinstance(transform, dict):
            raise ValueError(f'Invalid training color transform for {name}')
        gain, offset = transform.get('gain'), transform.get('offset')
        if (not isinstance(gain, (list, tuple)) or len(gain) != 3 or
                not isinstance(offset, (list, tuple)) or len(offset) != 3):
            raise ValueError(f'Training color transform for {name} needs three RGB values')
        numbers = (*gain, *offset)
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or
               not math.isfinite(x) for x in numbers) or any(x <= 0 for x in gain):
            raise ValueError(f'Training color transform for {name} must be finite with positive gains')
        result[name] = (tuple(float(x) for x in gain), tuple(float(x) for x in offset))
    return result


def train_color_transform_digest(transforms):
    """Hash transform values independently of JSON layout and metadata."""
    payload = {name: {'gain': list(gain), 'offset': list(offset)}
               for name, (gain, offset) in sorted(transforms.items())}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


class TrainColorDataset(Dataset):
    """Apply color correction to newly loaded training views, leaving source RGB intact."""

    def __init__(self, dataset, transforms):
        self.dataset = dataset
        self.transforms = transforms

    @property
    def items(self):
        return self.dataset.items

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        view = copy(self.dataset[index])
        name = Path(view.path).name
        if name not in self.transforms:
            raise ValueError(f'No training color calibration for {name}')
        gain, offset = self.transforms[name]
        if view.image.ndim != 3 or view.image.shape[0] != 3:
            raise ValueError(f'Training view {name} must be an RGB image')
        gain = view.image.new_tensor(gain).view(3, 1, 1)
        offset = view.image.new_tensor(offset).view(3, 1, 1)
        view.image = (view.image * gain + offset).clamp(0, 1)
        return view
