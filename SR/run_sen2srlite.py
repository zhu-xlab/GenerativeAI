import argparse
import os
import sys
import time
import random
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path



# ============================================================
# PATHS
# ============================================================

SEN2SR_ROOT = str(Path(__file__).resolve().parent)
MODEL_DIR = os.path.join(SEN2SR_ROOT, "model", "SEN2SRLite_RGBN")
DIFFUSIONSAT_ROOT = ""
DATA_ROOT = "datasets/sr"

DATASET_S2 = os.path.join(DATA_ROOT, "dataset_s2")
DATASET_RGB = os.path.join(DATA_ROOT, "dataset_rgb")

OUTPUT_ROOT = os.path.join(
    SEN2SR_ROOT,
    "outputs_sen2srlite_128to512",
)

CROSS_OUT = os.path.join(
    OUTPUT_ROOT,
    "sen2srlite_s2_10m_to_neon_2p5m",
)

SAME_OUT = os.path.join(
    OUTPUT_ROOT,
    "sen2srlite_s2_40m_to_10m",
)

SEED_MAP_PATH = os.path.join(
    OUTPUT_ROOT,
    "sen2srlite_sr_seed_map.csv",
)

RUN_INFO_PATH = os.path.join(
    OUTPUT_ROOT,
    "sen2srlite_generation_info.csv",
)

METRICS_PATH = os.path.join(
    OUTPUT_ROOT,
    "metrics_summary_sen2srlite_128to512.csv",
)


# ============================================================
# MODEL + BENCHMARK SETTINGS
# ============================================================

MODEL_NAME = "SEN2SRLite NonReference_RGBN_x4"
MODEL_HF_REVISION = "b44156729e7b1b73764c474d5dcbaab0423841a8"

TARGET_COUNT = 1000
LR_SIZE = 128
SR_SIZE = 512

# Prepared 12-band S2 TIFF order:
# 0:B1, 1:B2, 2:B3, 3:B4, 4:B5, 5:B6,
# 6:B7, 7:B8, 8:B8A, 9:B9, 10:B11, 11:B12
#
# Official SEN2SRLite NonReference_RGBN_x4 input:
# [B04, B03, B02, B08] = RGB+NIR
RGBN_BAND_INDEX = [3, 2, 1, 7]

# Unified benchmark rule:
# EACH dataset independently uses sample_id i -> seed i.
BASE_SEED = 0
SEED_INFO = "0-999"

DEVICE = None

SEED_ROWS = []
RUN_ROWS = []


# ============================================================
# BASIC HELPERS
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_runtime_dependencies():
    """Import scientific dependencies only after command-line parsing."""
    global np, pd, torch, F, Image, tqdm
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from tqdm import tqdm


def is_hidden_or_appledouble(name):
    return name.startswith(".") or name.startswith("._")


def list_files(folder, extensions):
    return sorted(
        [
            f
            for f in os.listdir(folder)
            if (
                f.lower().endswith(extensions)
                and not is_hidden_or_appledouble(f)
            )
        ]
    )


def set_sample_seed(seed):
    """
    SEN2SRLite inference itself is deterministic, but all SR models in this
    benchmark use the same sample ID <-> seed bookkeeping.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device_info():
    parts = [
        f"device={DEVICE}",
        f"torch={torch.__version__}",
        f"cuda={torch.version.cuda}",
    ]

    if torch.cuda.is_available():
        parts.extend(
            [
                f"gpu={torch.cuda.get_device_name(0)}",
                f"gpu_count_visible={torch.cuda.device_count()}",
                f"cuda_capability={torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}",
                f"gpu_memory={torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB",
            ]
        )

    return "; ".join(parts)


def get_git_commit(root):
    try:
        return subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def format_parameter_count(n):
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.3f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.3f}M"
    if n >= 1_000:
        return f"{n / 1_000:.3f}K"
    return str(n)


def tensor_to_rgb_pil(x):
    if x.ndim == 4:
        x = x[0]

    rgb = x[:3].detach().float().cpu()
    rgb = torch.clamp(rgb, 0.0, 1.0)

    arr = (
        rgb.permute(1, 2, 0).numpy() * 255.0
    ).round().astype(np.uint8)

    return Image.fromarray(arr, mode="RGB")


# ============================================================
# SENTINEL-2 INPUT
# ============================================================

def load_s2_rgbn_tif(path):
    """
    Read [B4,B3,B2,B8] and normalize reflectance to [0,1].
    Official SEN2SRLite example uses Sentinel-2 reflectance / 10000.
    """
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read()

    if arr.shape[0] <= max(RGBN_BAND_INDEX):
        raise ValueError(
            f"{path}: expected 12-band S2 TIFF, got {arr.shape}"
        )

    arr = arr[RGBN_BAND_INDEX].astype(np.float32)

    if float(np.nanmax(arr)) > 2.0:
        arr = np.clip(arr, 0.0, 10000.0) / 10000.0
    else:
        arr = np.clip(arr, 0.0, 1.0)

    arr = np.nan_to_num(
        arr,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return torch.from_numpy(arr).float()


def resize_to_128_if_needed(x):
    if tuple(x.shape[-2:]) == (LR_SIZE, LR_SIZE):
        return x

    return F.interpolate(
        x.unsqueeze(0),
        size=(LR_SIZE, LR_SIZE),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def area_downsample_to_128(x):
    """
    Same-sensor task definition:
    native S2 10m 512x512 -> area average -> synthetic 40m 128x128.
    """
    return F.interpolate(
        x.unsqueeze(0),
        size=(LR_SIZE, LR_SIZE),
        mode="area",
    ).squeeze(0)


# ============================================================
# DATASET INDEXING
# ============================================================

def load_cross_sensor_samples():
    tif_dir = os.path.join(DATASET_S2, "input", "tif")
    gt_dir = os.path.join(DATASET_S2, "gt")

    if not os.path.isdir(tif_dir):
        raise FileNotFoundError(tif_dir)
    if not os.path.isdir(gt_dir):
        raise FileNotFoundError(gt_dir)

    files = list_files(tif_dir, (".tif", ".tiff"))
    samples = []

    for f in files:
        stem = Path(f).stem
        out_name = stem + ".png"
        gt_path = os.path.join(gt_dir, out_name)

        if not os.path.isfile(gt_path):
            continue

        samples.append(
            {
                "stem": stem,
                "input_path": os.path.join(tif_dir, f),
                "gt_path": gt_path,
                "out_name": out_name,
            }
        )

    if len(samples) < TARGET_COUNT:
        raise RuntimeError(
            f"dataset_s2: only {len(samples)} valid samples; "
            f"need {TARGET_COUNT}."
        )

    return samples[:TARGET_COUNT]


def load_same_sensor_samples():
    ms_dir = os.path.join(
        DATASET_RGB,
        "gt_multispectral_12band",
    )
    gt_dir = os.path.join(DATASET_RGB, "gt")

    if not os.path.isdir(ms_dir):
        raise FileNotFoundError(ms_dir)
    if not os.path.isdir(gt_dir):
        raise FileNotFoundError(gt_dir)

    files = list_files(ms_dir, (".tif", ".tiff"))
    samples = []

    for f in files:
        stem = Path(f).stem
        out_name = stem + ".png"
        gt_path = os.path.join(gt_dir, out_name)

        if not os.path.isfile(gt_path):
            continue

        samples.append(
            {
                "stem": stem,
                "input_path": os.path.join(ms_dir, f),
                "gt_path": gt_path,
                "out_name": out_name,
            }
        )

    if len(samples) < TARGET_COUNT:
        raise RuntimeError(
            f"dataset_rgb: only {len(samples)} valid samples; "
            f"need {TARGET_COUNT}."
        )

    return samples[:TARGET_COUNT]


def load_cross_lr(sample):
    # Cross-sensor:
    # observed Sentinel-2 10m 128x128 RGB+NIR.
    x = load_s2_rgbn_tif(sample["input_path"])
    return resize_to_128_if_needed(x)


def load_same_lr(sample):
    # Same-sensor:
    # native S2 10m 512x512 RGB+NIR -> synthetic 40m 128x128.
    native = load_s2_rgbn_tif(sample["input_path"])

    if tuple(native.shape[-2:]) != (SR_SIZE, SR_SIZE):
        native = F.interpolate(
            native.unsqueeze(0),
            size=(SR_SIZE, SR_SIZE),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    return area_downsample_to_128(native)


# ============================================================
# MODEL
# ============================================================

def load_model():
    import mlstac

    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(
            f"Cannot find model: {MODEL_DIR}\n"
            "Run setup_sen2srlite_server.sh first."
        )

    required = [
        "mlm.json",
        "load.py",
        "model.safetensor",
        "hard_constraint.safetensor",
    ]

    missing = [
        f
        for f in required
        if not os.path.isfile(os.path.join(MODEL_DIR, f))
    ]

    if missing:
        raise RuntimeError(
            f"Incomplete model directory; missing: {missing}"
        )

    print("=" * 72)
    print("Loading official SEN2SRLite NonReference_RGBN_x4...")
    print("Model:", MODEL_DIR)
    print("Device info:", get_device_info())
    print("=" * 72)

    model = mlstac.load(MODEL_DIR).compiled_model(device=DEVICE)
    model = model.to(DEVICE).eval()

    parameter_count = sum(p.numel() for p in model.parameters())
    model_sha = sha256_file(
        os.path.join(MODEL_DIR, "model.safetensor")
    )

    print("Model loaded.")
    print("Parameters:", format_parameter_count(parameter_count))
    print("model.safetensor SHA256:", model_sha)

    return model, parameter_count, model_sha


# ============================================================
# INFERENCE
# ============================================================

def count_expected_outputs(out_dir, samples):
    return sum(
        os.path.isfile(os.path.join(out_dir, s["out_name"]))
        for s in samples
    )


def run_dataset(
    model,
    samples,
    load_lr_fn,
    out_dir,
    dataset_name,
    task_description,
    parameter_count,
    model_sha,
):
    ensure_dir(out_dir)

    existing = count_expected_outputs(out_dir, samples)

    print()
    print("=" * 72)
    print(f"Running {dataset_name}: {TARGET_COUNT} samples")
    print("Task:", task_description)
    print(f"Existing expected outputs: {existing}/{TARGET_COUNT}")
    print("=" * 72)

    inference_times = []

    for sample_id, sample in enumerate(
        tqdm(samples, total=TARGET_COUNT, desc=dataset_name)
    ):
        # Restart from 0 for EACH dataset.
        seed = BASE_SEED + sample_id

        SEED_ROWS.append(
            {
                "dataset": dataset_name,
                "sample_id": sample_id,
                "seed": seed,
                "input_filename": os.path.basename(
                    sample["input_path"]
                ),
                "output_filename": sample["out_name"],
            }
        )

        out_path = os.path.join(out_dir, sample["out_name"])

        if os.path.isfile(out_path):
            continue

        set_sample_seed(seed)

        lr = load_lr_fn(sample)

        if tuple(lr.shape) != (4, LR_SIZE, LR_SIZE):
            raise RuntimeError(
                f"{sample['stem']}: input shape {tuple(lr.shape)}"
            )

        x = lr.unsqueeze(0).to(
            DEVICE,
            dtype=torch.float32,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t0 = time.perf_counter()

        with torch.inference_mode():
            sr = model(x)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        inference_times.append(time.perf_counter() - t0)

        if tuple(sr.shape) != (1, 4, SR_SIZE, SR_SIZE):
            raise RuntimeError(
                f"{sample['stem']}: model output shape {tuple(sr.shape)}"
            )

        tensor_to_rgb_pil(sr).save(out_path)

    final_count = count_expected_outputs(out_dir, samples)

    if final_count != TARGET_COUNT:
        raise RuntimeError(
            f"{dataset_name}: expected {TARGET_COUNT} outputs, "
            f"found {final_count}."
        )

    if inference_times:
        avg = sum(inference_times) / len(inference_times)
        inference_text = (
            f"{avg:.6f} s/image "
            f"({len(inference_times)} newly generated)"
        )
    else:
        inference_text = "N/A (0 newly generated)"

    RUN_ROWS.append(
        {
            "dataset": dataset_name,
            "task": task_description,
            "model": MODEL_NAME,
            "sen2sr_git_commit": get_git_commit(SEN2SR_ROOT),
            "hf_model_revision": MODEL_HF_REVISION,
            "model_sha256": model_sha,
            "generation_date": datetime.now().strftime("%Y-%m-%d"),
            "parameter_count": parameter_count,
            "parameter_size": format_parameter_count(parameter_count),
            "input_channels": "B04,B03,B02,B08",
            "input_size": "4x128x128",
            "output_size": "4x512x512; saved RGB PNG",
            "seed": SEED_INFO,
            "inference_time": inference_text,
            "device_info": get_device_info(),
        }
    )


# ============================================================
# EXACT 1000-FILE METRIC VIEWS
# ============================================================

def prepare_metric_view(source_dir, samples, view_dir, label):
    """
    Build a clean 1000-image symlink view so old 50-image runs and
    macOS ._* AppleDouble files can never enter the metrics.
    """
    ensure_dir(view_dir)

    for name in os.listdir(view_dir):
        path = os.path.join(view_dir, name)
        if os.path.islink(path) or os.path.isfile(path):
            os.unlink(path)

    for sample in samples:
        name = sample["out_name"]
        src = os.path.abspath(os.path.join(source_dir, name))
        dst = os.path.join(view_dir, name)

        if not os.path.isfile(src):
            raise FileNotFoundError(
                f"{label}: missing expected image: {src}"
            )

        try:
            with Image.open(src) as im:
                im.verify()
        except Exception as e:
            raise RuntimeError(
                f"{label}: invalid image {src}: {e}"
            ) from e

        os.symlink(src, dst)

    visible = [
        f
        for f in os.listdir(view_dir)
        if (
            f.lower().endswith((".png", ".jpg", ".jpeg"))
            and not is_hidden_or_appledouble(f)
        )
    ]

    if len(visible) != TARGET_COUNT:
        raise RuntimeError(
            f"{label}: expected exactly {TARGET_COUNT} metric files, "
            f"found {len(visible)}."
        )

    print(
        f"[metric view] {label}: "
        f"{len(visible)} exact benchmark images"
    )


def evaluate_task(
    samples,
    real_dir,
    gen_dir,
    dataset_name,
    metrics_device="cpu",
):
    metric_root = os.path.join(
        OUTPUT_ROOT,
        "_metric_views",
        dataset_name,
    )

    real_view = os.path.join(metric_root, "real")
    gen_view = os.path.join(metric_root, "gen")

    prepare_metric_view(
        real_dir,
        samples,
        real_view,
        dataset_name + " / real",
    )

    prepare_metric_view(
        gen_dir,
        samples,
        gen_view,
        dataset_name + " / generated",
    )

    # Use exactly the same SR metric code as the other benchmark models.
    if DIFFUSIONSAT_ROOT and DIFFUSIONSAT_ROOT in sys.path:
        sys.path.remove(DIFFUSIONSAT_ROOT)
    if DIFFUSIONSAT_ROOT:
        sys.path.insert(0, DIFFUSIONSAT_ROOT)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

    from metrics_utils_sr import ImageMetrics

    metrics = ImageMetrics(device=metrics_device)

    results = metrics.compute(
        real_dir=real_view,
        gen_dir=gen_view,
        dataset_name=dataset_name,
    )

    print()
    print(f"==== {dataset_name} Metrics ====")

    for k, v in results.items():
        if isinstance(
            v,
            (int, float, np.integer, np.floating),
        ):
            print(f"{k}: {float(v):.4f}")
        else:
            print(f"{k}: {v}")

    return results


# ============================================================
# MAIN
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run SEN2SRLite inference, evaluation, or both benchmark stages."
    )
    parser.add_argument(
        "--mode",
        choices=("inference", "metrics", "all"),
        default="all",
        help="inference generates predictions; metrics evaluates existing predictions; all runs both stages.",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("SEN2SR_DATA_ROOT", "datasets/sr"),
        help="Directory containing dataset_s2/ and dataset_rgb/.",
    )
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("SEN2SRLITE_MODEL_DIR", "model/SEN2SRLite_RGBN"),
        help="Directory containing the SEN2SRLite model files.",
    )
    parser.add_argument(
        "--output-root",
        default="outputs_sen2srlite_128to512",
        help="Directory for predictions, metadata, metric views, and metric CSV output.",
    )
    parser.add_argument(
        "--diffusionsat-root",
        default=os.environ.get("DIFFUSIONSAT_ROOT", ""),
        help="Optional external DiffusionSat checkout containing metrics_utils_sr.py.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, for example cuda or cpu. Defaults to CUDA when available.",
    )
    parser.add_argument(
        "--metrics-device",
        default="cpu",
        help="Device used by the metric implementation (default: cpu).",
    )
    return parser.parse_args()


def configure(args):
    global MODEL_DIR, DIFFUSIONSAT_ROOT, DATA_ROOT
    global DATASET_S2, DATASET_RGB, OUTPUT_ROOT
    global CROSS_OUT, SAME_OUT, SEED_MAP_PATH, RUN_INFO_PATH, METRICS_PATH
    global DEVICE

    MODEL_DIR = str(Path(args.model_dir).expanduser().resolve())
    DIFFUSIONSAT_ROOT = str(Path(args.diffusionsat_root).expanduser().resolve()) if args.diffusionsat_root else ""
    DATA_ROOT = str(Path(args.data_root).expanduser().resolve())
    DATASET_S2 = os.path.join(DATA_ROOT, "dataset_s2")
    DATASET_RGB = os.path.join(DATA_ROOT, "dataset_rgb")
    OUTPUT_ROOT = str(Path(args.output_root).expanduser().resolve())
    CROSS_OUT = os.path.join(OUTPUT_ROOT, "sen2srlite_s2_10m_to_neon_2p5m")
    SAME_OUT = os.path.join(OUTPUT_ROOT, "sen2srlite_s2_40m_to_10m")
    SEED_MAP_PATH = os.path.join(OUTPUT_ROOT, "sen2srlite_sr_seed_map.csv")
    RUN_INFO_PATH = os.path.join(OUTPUT_ROOT, "sen2srlite_generation_info.csv")
    METRICS_PATH = os.path.join(OUTPUT_ROOT, "metrics_summary_sen2srlite_128to512.csv")
    DEVICE = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))


def evaluate_benchmark(cross_samples, same_samples, metrics_device):
    cross_results = evaluate_task(
        samples=cross_samples,
        real_dir=os.path.join(DATASET_S2, "gt"),
        gen_dir=CROSS_OUT,
        dataset_name="SEN2SRLite_S2_10m_to_NEON_2p5m_128to512",
        metrics_device=metrics_device,
    )
    same_results = evaluate_task(
        samples=same_samples,
        real_dir=os.path.join(DATASET_RGB, "gt"),
        gen_dir=SAME_OUT,
        dataset_name="SEN2SRLite_S2_40m_to_10m_128to512",
        metrics_device=metrics_device,
    )
    return cross_results, same_results


def main():
    args = parse_args()
    load_runtime_dependencies()
    configure(args)
    ensure_dir(OUTPUT_ROOT)

    print("Device info:", get_device_info())

    cross_samples = load_cross_sensor_samples()
    same_samples = load_same_sensor_samples()

    print("dataset_s2 valid samples:", len(cross_samples))
    print("dataset_rgb valid samples:", len(same_samples))

    if args.mode in ("inference", "all"):
        model, parameter_count, model_sha = load_model()
        run_dataset(
            model=model,
            samples=cross_samples,
            load_lr_fn=load_cross_lr,
            out_dir=CROSS_OUT,
            dataset_name="SEN2SRLite_S2_10m_to_NEON_2p5m",
            task_description="cross_sensor_10m_to_2p5m_reference_enhancement",
            parameter_count=parameter_count,
            model_sha=model_sha,
        )
        run_dataset(
            model=model,
            samples=same_samples,
            load_lr_fn=load_same_lr,
            out_dir=SAME_OUT,
            dataset_name="SEN2SRLite_S2_40m_to_10m",
            task_description="same_sensor_synthetic_40m_to_10m_super_resolution",
            parameter_count=parameter_count,
            model_sha=model_sha,
        )
        pd.DataFrame(SEED_ROWS, columns=[
            "dataset", "sample_id", "seed", "input_filename", "output_filename",
        ]).to_csv(SEED_MAP_PATH, index=False)
        pd.DataFrame(RUN_ROWS).to_csv(RUN_INFO_PATH, index=False)

    if args.mode in ("metrics", "all"):
        cross_results, same_results = evaluate_benchmark(
            cross_samples, same_samples, args.metrics_device
        )

    print()
    print("=" * 72)
    print("DONE")
    print("=" * 72)
    print("Outputs :", OUTPUT_ROOT)
    if args.mode in ("inference", "all"):
        print("Seed map:", SEED_MAP_PATH)
        print("Run info:", RUN_INFO_PATH)
    if args.mode in ("metrics", "all"):
        metrics_df = pd.DataFrame(
            [cross_results, same_results],
            index=[
                "SEN2SRLite_S2_10m_to_NEON_2p5m_128to512",
                "SEN2SRLite_S2_40m_to_10m_128to512",
            ],
        )
        metrics_df.to_csv(METRICS_PATH)
        print("Metrics :", METRICS_PATH)
        print()
        print(metrics_df)


if __name__ == "__main__":
    main()
