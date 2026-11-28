"""Run a complete Meeting Rooms sequence with its selected frame-zero assets.

For the two calibrated scenes the same image-space camera warp used for the
selected first frame must also wrap dynamic training and evaluation renders.
Run one scene per process because the renderer patch is process-wide.
"""

import hashlib
import importlib.util
import json
import runpy
import sys
import gc
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data" / "meetroom" / "first_frames"
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_frame_zero(folder, info, use_color):
    """Validate the actual dynamic renderer and record its frame-zero metric."""
    import numpy as np
    import torch
    from PIL import Image
    from libgs.metric import psnr
    from libgs.renderer import RendererConfig
    from pipeline.data import DataConfig, DataModule
    from pipeline.model.contribution_renderer import ContributionRenderer
    from pipeline.model.gaussian import GaussianModel
    from pipeline.module import GaussianConfig

    options = dict(root=str(folder / "dataset"), resolution=-1, shuffle=False,
                   extra_dataset_kwargs={"num_frames": 1},
                   extra_dataloader_kwargs={"num_workers": 0})
    if use_color:
        options["training_color_calibration"] = str(folder / "dynamic_color_recipe.json")
    data = DataModule(DataConfig(**options))
    data.setup()
    data.current_frame = 0
    view = data.get_test_dataset()[0].to("cuda")
    if Path(view.path).name != "cam00.png":
        raise ValueError("Unexpected test camera")
    packet = torch.load(folder / "ckpt-0-15000.pth", map_location="cuda", weights_only=False)
    if packet["global_step"] != 15000 or packet["current_frame"] != 0:
        raise ValueError("Selected checkpoint is not a completed first frame")
    model = GaussianModel(1)
    model.restore(packet["gaussians"], GaussianConfig())
    model.noise_scale = None
    if len(model.get_xyz) != info["gaussians"]:
        raise ValueError("Unexpected frame-zero Gaussian count")
    renderer = ContributionRenderer(RendererConfig(), model)
    with torch.no_grad():
        image = renderer(view, torch.zeros(3, device="cuda"))["render"].clamp(0, 1)
        score = float(psnr(image, view.image))
        pixels = (image * 255 + .5).floor().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    if not np.array_equal(pixels, np.asarray(Image.open(folder / "cam00.png").convert("RGB"))):
        raise ValueError("Frame-zero render differs from the saved selected image")
    del renderer, model, packet, image, view, data
    gc.collect()
    torch.cuda.empty_cache()
    return score


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("discussion", "trimming", "vrheadset"):
        raise SystemExit("Usage: python scripts/run_meetroom_sequence.py <scene> <config.yaml>")
    scene, config_arg = sys.argv[1:]
    config_path = Path(config_arg).resolve(strict=True)
    cfg = OmegaConf.load(config_path)
    info = json.loads((ASSETS / "manifest.json").read_text())["scenes"][scene]
    folder = ASSETS / scene
    checkpoint = folder / "ckpt-0-15000.pth"
    if Path(cfg.ckpt_path).resolve(strict=True) != checkpoint.resolve(strict=True):
        raise ValueError("Configuration must load this scene's selected frame zero")
    if digest(checkpoint) != info["checkpoint_sha256"]:
        raise ValueError("Selected frame-zero checkpoint hash changed")
    if Path(cfg.data.root).resolve(strict=True) != (folder / "dataset").resolve(strict=True):
        raise ValueError("Configuration must use this scene's calibrated dataset")
    if int(cfg.data.extra_dataset_kwargs.num_frames) != 300:
        raise ValueError("This entry point is for the complete 300-frame sequence")
    if float(cfg.module.initial_opacity_threshold) != 0:
        raise ValueError("The selected frame zero must not be pruned on load")
    if cfg.module.rigid_tree.spatial_gate.reference_layout is not None:
        raise ValueError("Initialize the spatial reference from this selected frame zero")
    if scene == "discussion":
        expected_color = (folder / "dynamic_color_recipe.json").resolve(strict=True)
        if Path(cfg.data.training_color_calibration).resolve(strict=True) != expected_color:
            raise ValueError("Discussion requires its selected training-camera color recipe")
    elif cfg.data.get("training_color_calibration"):
        raise ValueError("Unexpected training color transform for this scene")

    grid_hashes = {}
    if info["camera_calibration_warp_required"]:
        script = folder / "calibration_warp_renderer.py"
        for camera in range(13):
            path = folder / "grids" / f"cam{camera:02d}.npy"
            grid_hashes[path.name] = digest(path)
        spec = importlib.util.spec_from_file_location("meetroom_calibration_warp", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.install(folder)

    frame0_metric = check_frame_zero(folder, info, scene == "discussion")
    destination = ROOT / Path(cfg.output_dir) / cfg.experiment_name
    destination.mkdir(parents=True, exist_ok=False)
    record = {
        "scene": scene,
        "config": str(config_path),
        "config_sha256": digest(config_path),
        "first_frame": str(checkpoint),
        "first_frame_sha256": info["checkpoint_sha256"],
        "dataset": str((folder / "dataset").resolve()),
        "frame_count": 300,
        "frame0_png_joint_rgb_psnr": info["psnr_png_rgb"],
        "frame0_dynamic_evaluation_psnr": frame0_metric,
        "frame0_dynamic_evaluation_metric": "libgs.metric.psnr on float CHW images, same as dynamic-frame evaluation",
        "frame0_gaussians": info["gaussians"],
        "initial_opacity_threshold": 0.0,
        "train_camera_color_recipe": (str(expected_color) if scene == "discussion" else None),
        "camera_warp_renderer": str(script) if grid_hashes else None,
        "camera_warp_grid_sha256": grid_hashes,
        "motion_observation_note": (
            "Contribution visibility is collected in the virtual raster before the image warp."
            if grid_hashes else None
        ),
    }
    (destination / "launch_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Starting full Meeting Rooms sequence: {scene}; experiment={destination}", flush=True)
    sys.argv = [str(ROOT / "main.py"), f"--config={config_path}"]
    runpy.run_path(str(ROOT / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
