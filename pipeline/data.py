"""场景数据与逐帧视角加载。

负责读取数据集、图像和相机信息，构建训练与验证数据加载器，
并保存场景元数据和恢复当前帧；训练调度和模型计算由其他模块负责。
"""

import json
from functools import partial
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Subset

from libgs.data import Dataset, SceneInfo, load_scene
from libgs.pipeline import DataConfig as BaseDataConfig
from libgs.pipeline import DataModule as BaseDataModule
from libgs.data.dataset import base as _libgs_dataset_base

from .train_color import (TrainColorDataset, load_train_color_transforms,
                          train_color_transform_digest)


_libgs_original_resolution_warning = _libgs_dataset_base.warning

def _safe_resolution_warning():
    """Keep libgs' warning behavior when dataset access is in the main process."""
    if _libgs_dataset_base.get_worker_info() is not None:
        return _libgs_original_resolution_warning()
    with _libgs_dataset_base.WARNED.get_lock():
        if _libgs_dataset_base.WARNED.value != 0:
            return
        _libgs_dataset_base.WARNED.value += 1
    print('[WARNING] Rescale large image to 1.6K. Set resolution=1 to use original size.')


# resolve_size uses this module global; do not alter its resize calculation.
_libgs_dataset_base.warning = _safe_resolution_warning


def _collate_single_view(batch, expected_image_size=None):
    view = batch[0]
    if expected_image_size is not None:
        width, height = expected_image_size
        if tuple(view.image.shape[-2:]) != (height, width):
            raise ValueError(f'Loaded image size {tuple(view.image.shape[-2:])} '
                             f'does not match expected height/width {(height, width)}')
    return view


@dataclass
class DataConfig(BaseDataConfig):
    root: str = ""
    resolution: int = -1
    expected_image_size: Optional[List[int]] = None  # [width, height] after loading
    white_background: bool = False
    split_train_test: bool = True
    shuffle: bool = True
    training_view_seed: Optional[int] = None
    canonical_training_view_order: bool = False
    training_color_calibration: str = ""  # single-affine RGB recipe; empty disables
    eval_train: bool = True
    first_frame_eval_train: Optional[bool] = None
    eval_test: bool = True
    extra_dataset_kwargs: Dict[str, Any] = field(default_factory=dict)
    extra_dataloader_kwargs: Dict[str, Any] = field(default_factory=dict)


class DataModule(BaseDataModule):
    scene: SceneInfo
    eval_names: List[str]
    current_frame: int = -1

    def __init__(self, config: DataConfig):
        super().__init__(config)
        if config.training_color_calibration is None:
            config.training_color_calibration = ''
        elif isinstance(config.training_color_calibration, Path):
            config.training_color_calibration = str(config.training_color_calibration)
        elif not isinstance(config.training_color_calibration, str):
            raise ValueError('training_color_calibration must be a recipe path or empty')
        if not config.split_train_test:
            raise ValueError('The dataset must use its official training/test camera split')
        if 'eval_pose_indices' in config.extra_dataset_kwargs:
            raise ValueError('Test cameras must follow the dataset protocol')
        expected = config.expected_image_size
        if expected is not None and (len(expected) != 2 or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 1
                for value in expected)):
            raise ValueError('expected_image_size must contain positive integer width/height')

        args = (Path(config.root), config.resolution)
        kwargs = {
            "split_train_test": config.split_train_test,
            "white_background": config.white_background,
            **config.extra_dataset_kwargs,
        }
        self.scene = load_scene(*args, **kwargs)
        self._training_color_transforms = (
            None if not config.training_color_calibration else
            load_train_color_transforms(config.training_color_calibration))
        self._training_color_digest = (None if self._training_color_transforms is None else
                                       train_color_transform_digest(self._training_color_transforms))

    @property
    def cameras_extent(self) -> float:
        return self.scene.nerf_normalization["radius"]

    @property
    def num_frames(self) -> int:
        return self.scene.train_dataset.num_frames

    def setup(self, save_dir: Optional[Path] = None):
        self.scene.train_dataset.setup()
        if self.scene.test_dataset is not None:
            self.scene.test_dataset.setup()
        if not self.scene.train_dataset or not self.scene.test_dataset:
            raise ValueError('The dataset must contain both training and test cameras')
        training_names = {item.path.name for item in self.scene.train_dataset.items}
        test_names = {item.path.name for item in self.scene.test_dataset.items}
        if training_names & test_names:
            raise ValueError('Dataset training and test cameras overlap')
        if self._training_color_transforms is not None:
            calibrated = set(self._training_color_transforms)
            if calibrated != training_names:
                raise ValueError('Training color calibration must match training cameras exactly; '
                                 f'missing={sorted(training_names - calibrated)}, '
                                 f'extra={sorted(calibrated - training_names)}')
        if self.config.shuffle:  # Multi-res consistent random shuffling
            self.scene.train_dataset.shuffle()
            if self.scene.test_dataset is not None:
                self.scene.test_dataset.shuffle()
        if save_dir:
            self.save_scene_info(save_dir)

    def on_save_checkpoint(self, ckpt: dict):
        ckpt["current_frame"] = self.current_frame
        if self._training_color_digest is not None:
            ckpt['training_color_transform_sha256'] = self._training_color_digest

    def on_load_checkpoint(self, ckpt: dict):
        saved_digest = ckpt.get('training_color_transform_sha256')
        if saved_digest is not None and saved_digest != self._training_color_digest:
            raise ValueError('Training color calibration differs from the checkpoint')
        if (saved_digest is None and self._training_color_digest is not None and
                ckpt.get('current_frame', 0) > 0):
            raise ValueError('Cannot enable training color calibration when resuming an uncalibrated dynamic checkpoint')
        if "current_frame" in ckpt:
            self.current_frame = ckpt["current_frame"]

    def save_scene_info(self, save_dir: Path):
        if not self.scene.ply_path.exists():
            print(f"[WARNING] ply file not exists: {self.scene.ply_path}")
            return

        input_ply_path = save_dir / "input.ply"
        input_ply_path.write_bytes(self.scene.ply_path.read_bytes())

        json_cams, camlist = [], []
        if self.scene.test_dataset:
            camlist.extend(self.scene.test_dataset.items)
        if self.scene.train_dataset:
            camlist.extend(self.scene.train_dataset.items)

        json_cams = [camera.to_json(id=id) for id, camera in enumerate(camlist)]
        with (save_dir / "cameras.json").open("w") as file:
            json.dump(json_cams, file)

    def get_train_dataset(self, scale: float = 1.0) -> Dataset:
        frame = self.current_frame if self.current_frame >= 0 else None
        return self.get_train_dataset_for_frame(frame, scale)

    def get_train_dataset_for_frame(self, frame: Optional[int], scale: float = 1.0) -> Dataset:
        train_dataset = self.scene.train_dataset
        if frame is not None:
            train_dataset = train_dataset.get_frame_dataset(frame)

        if scale != 1:
            train_dataset = deepcopy(train_dataset)
        train_dataset.resolution_scale = scale
        if self._training_color_transforms is not None:
            return TrainColorDataset(train_dataset, self._training_color_transforms)
        return train_dataset

    def get_test_dataset(self, scale: float = 1.0) -> Optional[Dataset]:
        test_dataset = self.scene.test_dataset
        if self.current_frame >= 0:
            test_dataset = test_dataset.get_frame_dataset(self.current_frame)
        if test_dataset:
            if scale != 1:
                test_dataset = deepcopy(test_dataset)
            test_dataset.resolution_scale = scale
        return test_dataset

    def _view_collate(self):
        return partial(_collate_single_view,
                       expected_image_size=getattr(self.config, 'expected_image_size', None))

    def train_dataloader(
        self,
        scale: float = 1.0,
        random: bool = True,
    ) -> DataLoader:
        dataset = self.get_train_dataset(scale)
        seed = self.config.training_view_seed
        if getattr(self.config, 'canonical_training_view_order', False):
            if random and seed is None:
                raise ValueError('Canonical training order requires training_view_seed')
            if not hasattr(dataset, 'items'):
                raise ValueError('Canonical training order requires camera metadata')
            # The parent dataset shuffles all frames before filtering this one.
            # Sort a Subset index, preserving its cached views and source order.
            def camera_key(index):
                item = dataset.items[index]
                frame = getattr(item, 'frame', self.current_frame)
                path = Path(item.path)
                return frame, path.name, str(path)

            indices = sorted(range(len(dataset)), key=camera_key)
            dataset = Subset(dataset, indices)
        collate_fn = self._view_collate()
        kwargs = dict(num_workers=8, pin_memory=True, collate_fn=collate_fn)
        generator = (torch.Generator().manual_seed(seed + max(self.current_frame, 0))
                     if seed is not None else None)
        if random:
            kwargs["sampler"] = RandomSampler(dataset, generator=generator)
        else:
            kwargs["sampler"] = SequentialSampler(dataset)
        kwargs = {**kwargs, **self.config.extra_dataloader_kwargs}
        if generator is not None:
            kwargs['generator'] = torch.Generator().manual_seed(seed + max(self.current_frame, 0))
        return DataLoader(dataset, **kwargs)

    def test_dataloader(self, scale: float = 1.0) -> Optional[DataLoader]:
        if dataset := self.get_test_dataset(scale):
            collate_fn = self._view_collate()
            kwargs = dict(num_workers=8, pin_memory=True, collate_fn=collate_fn)
            kwargs = {**kwargs, **self.config.extra_dataloader_kwargs}
            return DataLoader(dataset, **kwargs)

    def val_dataloader(self, scale: float = 1.0) -> List[DataLoader]:
        datasets, eval_names = [], []
        eval_train = self.config.eval_train
        if self.current_frame == 0 and self.config.first_frame_eval_train is not None:
            eval_train = self.config.first_frame_eval_train
        if eval_train:
            datasets.append(self.train_dataloader(scale, random=False))
            eval_names.append("train")
        if self.config.eval_test and (dataset := self.test_dataloader(scale)):
            datasets.append(dataset)
            eval_names.append("test")
        self.eval_names = eval_names
        return datasets
