"""Train a YOLOv8 model on the dataset defined in database/data.yaml.

This script downloads the pretrained yolov8n weights on first run via
Ultralytics, trains on the local dataset split under database/, and saves
the run artifacts inside models/trained/.
"""

from __future__ import annotations

from pathlib import Path

import yaml
import torch


ROOT = Path(__file__).resolve().parents[1]
from ultralytics import YOLO


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path).resolve()


def resolve_device(requested_device: str) -> str:
    device = str(requested_device).strip().lower()
    if device in {"auto", ""}:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return device


def main() -> int:
    config_path = ROOT / "config.yaml"
    config = load_config(config_path)

    dataset_yaml = resolve_path(config["training"]["dataset_yaml"])
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}")

    models_dir = resolve_path(config["paths"]["models_dir"])
    project_dir = resolve_path(config["training"].get("project_dir", models_dir / "trained"))
    project_dir.mkdir(parents=True, exist_ok=True)

    run_name = config["training"].get("run_name", "helmet_yolov8n")
    weights = config["model"].get("pretrained_weights", "yolov8n.pt")
    device = resolve_device(config["training"].get("device", "auto"))

    model = YOLO(weights)
    model.train(
        data=str(dataset_yaml),
        epochs=int(config["training"]["epochs"]),
        batch=int(config["training"]["batch_size"]),
        imgsz=int(config["training"]["img_size"]),
        device=device,
        workers=int(config["training"]["workers"]),
        patience=int(config["training"]["patience"]),
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    trainer = getattr(model, "trainer", None)
    save_dir = Path(trainer.save_dir) if trainer and getattr(trainer, "save_dir", None) else project_dir / run_name
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    print(f"Training run directory: {save_dir}")
    print(f"Best weights: {best_weights}")
    print(f"Last weights: {last_weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())