import numpy as np
from pathlib import Path
import torch
from torch import nn
import tomllib
from hailo_sdk_client import ClientRunner
from ultralytics import YOLO
import random
from PIL import Image

def export_model_to_onnx(model: YOLO, imgsz: int, opset: int) -> Path:
    exported = model.export(format="onnx", imgsz=imgsz, opset=opset, dynamic=False, simplify=True, nms=False)
    onnx_path = Path(exported)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX export failed: {onnx_path}")
    return onnx_path


def build_model_script(compression_level, optimization_level) -> str:
    lines = []
    lines = ["normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])"]
    for layer in ["conv54", "conv65", "conv80"]:
        lines += [f"change_output_activation({layer}, sigmoid)"]
    lines.append("allocator_param(width_splitter_defuse=disabled)")
    lines.append(f"model_optimization_flavor({compression_level=}, {optimization_level=})")
    return "\n".join(lines) + "\n"

def build_calibration_set(image_dir: Path, imgsz: int, count: int) -> np.ndarray:
    files = sorted(
        path.name for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )
    rng = random.Random(0)
    selected = rng.sample(files, count) if len(files) >= count else [rng.choice(files) for _ in range(count)]

    calibset = np.empty((count, imgsz, imgsz, 3), dtype=np.float32)
    for index, path in enumerate(selected):
        image = Image.open(image_dir / path).convert("RGB")
        calibset[index] = np.asarray(image)
    return calibset


def compile_model(
        model_path: Path,
        out_dir: Path,
        imgsz,
        opset,
        hw_arch,
        model_name,
        end_node_names,
        calib_dir,
        calib_count,
        compression_level,
        optimization_level,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    # load model
    if not model_path.exists() and model_path.name != "yolo11n.pt":
        raise FileNotFoundError(f"PT file not found: {model_path}")
    model = YOLO(str(model_path))

    # export onnx
    onnx_path = export_model_to_onnx(model, imgsz, opset)

    # parse onnx
    runner = ClientRunner(hw_arch=hw_arch)
    runner.translate_onnx_model(str(onnx_path), model_name, end_node_names=end_node_names)
    parsed_har = out_dir / f"{model_name}_parsed.har"
    runner.save_har(str(parsed_har))

    # load model script
    model_script = build_model_script(compression_level, optimization_level)
    script_path = out_dir / f"{model_name}.alls"
    script_path.write_text(model_script)
    runner.load_model_script(model_script)

    # build calibration set
    calibset = build_calibration_set(calib_dir, imgsz, calib_count)

    # optimize
    runner.optimize(calibset)
    quantized_har = out_dir / f"{model_name}_quantized.har"
    runner.save_har(str(quantized_har))

    # compile
    hef = runner.compile()
    hef = hef or runner.hef
    if hef is None:
        raise RuntimeError("Compiled finished but HEF data was not found.")

    hef_path = out_dir / f"{model_name}.hef"
    hef_path.write_bytes(hef)

    try:
        runner.save_har(str(out_dir / f"{model_name}_compiled.har"), compilation_only=True)
    except TypeError:
        runner.save_har(str(out_dir / f"{model_name}_compiled.har"))

def main():
    with open("configs.toml", "rb") as f:
        configs = tomllib.load(f)
    compile_configs = configs["compile"]
    compile_model(
        model_path = Path(compile_configs["model_path"]),
        out_dir = Path(compile_configs["out_dir"]),
        imgsz = compile_configs["imgsz"],
        opset = compile_configs["opset"],
        hw_arch = compile_configs["hw_arch"],
        model_name = compile_configs["model_name"],
        end_node_names = compile_configs["end_node_names"],
        calib_dir = Path(compile_configs["calib_dir"]),
        calib_count = compile_configs["calib_count"],
        compression_level = compile_configs["compression_level"],
        optimization_level = compile_configs["optimization_level"],
    )

if __name__ == "__main__":
    main()
