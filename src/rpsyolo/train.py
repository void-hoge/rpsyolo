import torch
import tomllib
from torch import nn
from ultralytics import YOLO


def main():
    with open("configs.toml", "rb") as f:
        configs = tomllib.load(f)
    train_configs = configs["train"]

    model = YOLO(train_configs["model"])
    results = model.train(
        data=train_configs["data"],
        epochs=train_configs["epochs"],
        batch=train_configs["batch"],
        imgsz=train_configs["imgsz"],
        device=train_configs["device"],
        project=train_configs["project"],
        name=train_configs["name"],
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
