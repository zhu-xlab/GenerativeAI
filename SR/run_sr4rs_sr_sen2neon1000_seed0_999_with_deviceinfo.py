import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PIP_CACHE_DIR", "./model_cache/pip")
os.environ.setdefault("XDG_CACHE_HOME", "./model_cache/xdg")

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


# ============================================================
# PATHS
# ============================================================

# Run this script from the SR4RS project root.
SR4RS_ROOT = str(Path(__file__).resolve().parent)

MODEL_DIR = os.path.join(
    SR4RS_ROOT,
    "pretrained",
    "sr4rs_sentinel2_bands4328_france2020_savedmodel",
)

MODEL_ZIP = os.path.join(
    SR4RS_ROOT,
    "pretrained",
    "sr4rs_sentinel2_bands4328_france2020_savedmodel.zip",
)

DIFFUSIONSAT_ROOT = "./DiffusionSat-main"
DIFFUSIONSAT_PYTHON = (
    "./conda_envs/diffusionsat/bin/python"
)

DATA_ROOT = os.path.join(
    DIFFUSIONSAT_ROOT,
    "datasets",
    "sr",
)

DATASET_S2 = os.path.join(
    DATA_ROOT,
    "dataset_s2",
)

DATASET_RGB = os.path.join(
    DATA_ROOT,
    "dataset_rgb",
)

OUTPUT_ROOT = os.path.join(
    SR4RS_ROOT,
    "outputs_sr4rs_128to512",
)

CROSS_OUT = os.path.join(
    OUTPUT_ROOT,
    "sr4rs_s2_10m_to_neon_2p5m",
)

SAME_OUT = os.path.join(
    OUTPUT_ROOT,
    "sr4rs_s2_40m_to_10m",
)

SEED_MAP_PATH = os.path.join(
    OUTPUT_ROOT,
    "sr4rs_sr_seed_map.csv",
)

RUN_INFO_PATH = os.path.join(
    OUTPUT_ROOT,
    "sr4rs_generation_info.csv",
)

METRICS_PATH = os.path.join(
    OUTPUT_ROOT,
    "metrics_summary_sr4rs_128to512.csv",
)


# ============================================================
# BENCHMARK SETTINGS
# ============================================================

MODEL_NAME = (
    "SR4RS Sentinel-2 bands4328 France2020 SavedModel"
)

TARGET_COUNT = 1000

LR_SIZE = 128
SR_SIZE = 512
SCALE = 4

# Prepared 12-band Sentinel-2 TIFF:
# 0:B1, 1:B2, 2:B3, 3:B4, 4:B5, 5:B6,
# 6:B7, 7:B8, 8:B8A, 9:B9, 10:B11, 11:B12
#
# Official SR4RS pretrained Sentinel-2 order:
# red B4, green B3, blue B2, near infrared B8
RGBN_BAND_INDEX = [3, 2, 1, 7]

# Official training defaults scale LR/HR DN by 0.0001 internally,
# so inference input must remain in Sentinel-2 reflectance-DN units
# (approximately 0..10000), NOT pre-normalized to 0..1.
REFLECTANCE_SCALE = 10000.0

# Unified benchmark seed rule:
# sample_id i <-> seed i, independently restarted for EACH dataset.
BASE_SEED = 0
SEED_INFO = "0-999"

SEED_ROWS = []
RUN_ROWS = []


# ============================================================
# BASIC HELPERS
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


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


def set_sample_seed(seed, tf_module=None):
    random.seed(seed)
    np.random.seed(seed)

    if tf_module is not None:
        tf_module.random.set_seed(seed)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def get_git_commit(root):
    try:
        return subprocess.check_output(
            [
                "git",
                "-C",
                root,
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def format_parameter_count(n):
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.3f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.3f}M"
    if n >= 1_000:
        return f"{n / 1_000:.3f}K"
    return str(n)


def raw_rgb_to_pil(sr_hwc):
    """
    SR4RS output is in reflectance-DN units because the network's
    exported graph internally applies lr_scale/hr_scale.
    Save RGB as the same benchmark 8-bit visualization convention.
    """
    rgb = np.asarray(
        sr_hwc[..., :3],
        dtype=np.float32,
    )

    rgb = np.nan_to_num(
        rgb,
        nan=0.0,
        posinf=REFLECTANCE_SCALE,
        neginf=0.0,
    )

    rgb = np.clip(
        rgb / REFLECTANCE_SCALE,
        0.0,
        1.0,
    )

    u8 = np.round(
        rgb * 255.0
    ).astype(
        np.uint8
    )

    return Image.fromarray(
        u8,
        mode="RGB",
    )


# ============================================================
# DATASET INDEXING
# ============================================================

def load_cross_sensor_samples():
    """
    dataset_s2:
      input/tif/*.tif : observed Sentinel-2 10 m, 12-band, 128x128
      gt/*.png        : NEON 2.5 m RGB reference, 512x512
    """
    tif_dir = os.path.join(
        DATASET_S2,
        "input",
        "tif",
    )

    gt_dir = os.path.join(
        DATASET_S2,
        "gt",
    )

    if not os.path.isdir(tif_dir):
        raise FileNotFoundError(tif_dir)

    if not os.path.isdir(gt_dir):
        raise FileNotFoundError(gt_dir)

    files = list_files(
        tif_dir,
        (".tif", ".tiff"),
    )

    samples = []

    for f in files:
        stem = Path(f).stem
        out_name = stem + ".png"
        gt_path = os.path.join(
            gt_dir,
            out_name,
        )

        if not os.path.isfile(gt_path):
            continue

        samples.append(
            {
                "stem": stem,
                "input_path": os.path.join(
                    tif_dir,
                    f,
                ),
                "gt_path": gt_path,
                "out_name": out_name,
            }
        )

    if len(samples) < TARGET_COUNT:
        raise RuntimeError(
            f"dataset_s2 has only {len(samples)} valid samples; "
            f"need {TARGET_COUNT}."
        )

    return samples[:TARGET_COUNT]


def load_same_sensor_samples():
    """
    dataset_rgb:
      gt_multispectral_12band/*.tif : native S2 10m 512x512
      gt/*.png                      : native S2 10m RGB GT

    The model LR is rebuilt from the native multispectral source with
    exactly the benchmark degradation: cv2.INTER_AREA 512 -> 128,
    i.e. synthetic S2 40m.
    """
    ms_dir = os.path.join(
        DATASET_RGB,
        "gt_multispectral_12band",
    )

    gt_dir = os.path.join(
        DATASET_RGB,
        "gt",
    )

    if not os.path.isdir(ms_dir):
        raise FileNotFoundError(ms_dir)

    if not os.path.isdir(gt_dir):
        raise FileNotFoundError(gt_dir)

    files = list_files(
        ms_dir,
        (".tif", ".tiff"),
    )

    samples = []

    for f in files:
        stem = Path(f).stem
        out_name = stem + ".png"

        gt_path = os.path.join(
            gt_dir,
            out_name,
        )

        if not os.path.isfile(gt_path):
            continue

        samples.append(
            {
                "stem": stem,
                "input_path": os.path.join(
                    ms_dir,
                    f,
                ),
                "gt_path": gt_path,
                "out_name": out_name,
            }
        )

    if len(samples) < TARGET_COUNT:
        raise RuntimeError(
            f"dataset_rgb has only {len(samples)} valid samples; "
            f"need {TARGET_COUNT}."
        )

    return samples[:TARGET_COUNT]


# ============================================================
# SR4RS RAW SENTINEL-2 INPUT
# ============================================================

def load_s2_rgbn_raw(path):
    """
    Return B4,B3,B2,B8 in CHW float32 reflectance-DN units.

    If a source happens to be stored as 0..1 reflectance, convert back
    to 0..10000 before SR4RS because the official exported graph was
    trained with lr_scale=hr_scale=0.0001.
    """
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read()

    if arr.shape[0] <= max(RGBN_BAND_INDEX):
        raise ValueError(
            f"{path}: expected 12-band S2 TIFF, got shape {arr.shape}"
        )

    arr = arr[
        RGBN_BAND_INDEX
    ].astype(
        np.float32
    )

    maxv = float(
        np.nanmax(arr)
    )

    if maxv <= 2.0:
        arr = arr * REFLECTANCE_SCALE

    arr = np.nan_to_num(
        arr,
        nan=0.0,
        posinf=REFLECTANCE_SCALE,
        neginf=0.0,
    )

    arr = np.clip(
        arr,
        0.0,
        REFLECTANCE_SCALE,
    )

    return arr


def load_cross_lr(sample):
    import cv2

    x = load_s2_rgbn_raw(
        sample["input_path"]
    )

    if tuple(x.shape[-2:]) != (LR_SIZE, LR_SIZE):
        x = np.stack(
            [
                cv2.resize(
                    band,
                    (LR_SIZE, LR_SIZE),
                    interpolation=cv2.INTER_LINEAR,
                )
                for band in x
            ],
            axis=0,
        )

    return x.astype(np.float32)


def load_same_lr(sample):
    import cv2

    native = load_s2_rgbn_raw(
        sample["input_path"]
    )

    if tuple(native.shape[-2:]) != (SR_SIZE, SR_SIZE):
        native = np.stack(
            [
                cv2.resize(
                    band,
                    (SR_SIZE, SR_SIZE),
                    interpolation=cv2.INTER_LINEAR,
                )
                for band in native
            ],
            axis=0,
        )

    # This exactly matches the dataset preparation notebook:
    # per-band cv2.INTER_AREA downsampling 512 -> 128.
    lr = np.stack(
        [
            cv2.resize(
                band,
                (LR_SIZE, LR_SIZE),
                interpolation=cv2.INTER_AREA,
            )
            for band in native
        ],
        axis=0,
    )

    return lr.astype(np.float32)


# ============================================================
# MODEL
# ============================================================

def choose_output_key(keys):
    preferred = [
        ("output_64:0", 64),
        ("output_64", 64),
        ("output_32:0", 32),
        ("output_32", 32),
    ]

    for key, pad_hr in preferred:
        if key in keys:
            return key, pad_hr

    raise RuntimeError(
        "Expected output_64 or output_32 in SR4RS SavedModel; "
        f"found {keys}"
    )


def get_tf_device_info(tf):
    gpus = tf.config.list_physical_devices("GPU")

    parts = [
        f"tensorflow={tf.__version__}",
        f"visible_gpu_count={len(gpus)}",
    ]

    if gpus:
        parts.append(
            f"gpu={gpus[0].name}"
        )
        parts.append("device=gpu")
    else:
        parts.append("device=cpu")

    return "; ".join(parts)


def load_sr4rs_model():
    import tensorflow as tf

    if not os.path.isfile(
        os.path.join(
            MODEL_DIR,
            "saved_model.pb",
        )
    ):
        raise FileNotFoundError(
            f"Cannot find official SR4RS SavedModel: {MODEL_DIR}\n"
            "Run setup_sr4rs_server.sh first."
        )

    print("=" * 72)
    print("Loading official SR4RS Sentinel-2 x4 SavedModel...")
    print("Model:", MODEL_DIR)
    print("Device info:", get_tf_device_info(tf))
    print("=" * 72)

    module = tf.saved_model.load(
        MODEL_DIR
    )

    if not module.signatures:
        raise RuntimeError(
            "SR4RS SavedModel contains no callable signatures."
        )

    signature_name = list(
        module.signatures.keys()
    )[0]

    infer = module.signatures[
        signature_name
    ]

    keys = list(
        infer.structured_outputs.keys()
    )

    output_key, pad_hr = choose_output_key(
        keys
    )

    if pad_hr % SCALE != 0:
        raise RuntimeError(
            f"Invalid SR4RS HR crop margin: {pad_hr}"
        )

    pad_lr = pad_hr // SCALE

    parameter_count = 0

    for var in getattr(
        module,
        "variables",
        [],
    ):
        shape = var.shape.as_list()

        if all(
            dim is not None
            for dim in shape
        ):
            parameter_count += int(
                np.prod(shape)
            )

    print("Signature:", signature_name)
    print("Output keys:", keys)
    print("Selected output:", output_key)
    print("HR crop margin:", pad_hr)
    print("LR context pad:", pad_lr)
    print(
        "Parameters:",
        format_parameter_count(parameter_count),
    )

    return {
        "tf": tf,
        "module": module,
        "infer": infer,
        "signature_name": signature_name,
        "output_key": output_key,
        "pad_hr": pad_hr,
        "pad_lr": pad_lr,
        "parameter_count": parameter_count,
    }


# ============================================================
# INFERENCE
# ============================================================

def count_expected_outputs(
    out_dir,
    samples,
):
    return sum(
        os.path.isfile(
            os.path.join(
                out_dir,
                s["out_name"],
            )
        )
        for s in samples
    )


def run_sr4rs_one(
    model_info,
    lr_chw,
):
    """
    Official SR4RS sr.py removes a high-resolution border from the
    fully-convolutional model output (default output_64) and requests
    additional LR receptive-field context.

    Our benchmark patches are isolated 128x128 chips, so we provide
    deterministic reflect padding as that missing context:
      output_64 -> 16 LR pixels on each side
      output_32 ->  8 LR pixels on each side

    The resulting cropped model output is exactly 512x512.
    """
    tf = model_info["tf"]
    infer = model_info["infer"]
    output_key = model_info["output_key"]
    pad_lr = model_info["pad_lr"]

    lr_padded = np.pad(
        lr_chw,
        (
            (0, 0),
            (pad_lr, pad_lr),
            (pad_lr, pad_lr),
        ),
        mode="reflect",
    )

    x = np.moveaxis(
        lr_padded,
        0,
        -1,
    )[None].astype(
        np.float32
    )

    pred_dict = infer(
        tf.convert_to_tensor(
            x,
            dtype=tf.float32,
        )
    )

    y = pred_dict[
        output_key
    ].numpy()

    if tuple(y.shape) != (
        1,
        SR_SIZE,
        SR_SIZE,
        4,
    ):
        raise RuntimeError(
            f"Unexpected SR4RS output shape: {tuple(y.shape)}"
        )

    return y[0]


def run_dataset(
    model_info,
    samples,
    load_lr_fn,
    out_dir,
    dataset_name,
    task_description,
):
    ensure_dir(out_dir)

    existing = count_expected_outputs(
        out_dir,
        samples,
    )

    print()
    print("=" * 72)
    print(
        f"Running {dataset_name}: {TARGET_COUNT} samples"
    )
    print("Task:", task_description)
    print(
        f"Existing expected outputs: {existing}/{TARGET_COUNT}"
    )
    print("=" * 72)

    tf = model_info["tf"]
    inference_times = []

    for sample_id, sample in enumerate(
        tqdm(
            samples,
            total=TARGET_COUNT,
            desc=dataset_name,
        )
    ):
        # Restart from seed 0 for EACH dataset.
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

        out_path = os.path.join(
            out_dir,
            sample["out_name"],
        )

        if os.path.isfile(out_path):
            continue

        set_sample_seed(
            seed,
            tf_module=tf,
        )

        lr = load_lr_fn(
            sample
        )

        if tuple(lr.shape) != (
            4,
            LR_SIZE,
            LR_SIZE,
        ):
            raise RuntimeError(
                f"{sample['stem']}: invalid LR shape {tuple(lr.shape)}"
            )

        t0 = time.perf_counter()

        sr = run_sr4rs_one(
            model_info,
            lr,
        )

        dt = time.perf_counter() - t0

        inference_times.append(
            dt
        )

        raw_rgb_to_pil(
            sr
        ).save(
            out_path
        )

    final_count = count_expected_outputs(
        out_dir,
        samples,
    )

    if final_count != TARGET_COUNT:
        raise RuntimeError(
            f"{dataset_name}: expected {TARGET_COUNT} outputs, "
            f"found {final_count}."
        )

    if inference_times:
        avg = sum(
            inference_times
        ) / len(
            inference_times
        )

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
            "sr4rs_git_commit": get_git_commit(
                SR4RS_ROOT
            ),
            "model_zip_sha256": (
                sha256_file(MODEL_ZIP)
                if os.path.isfile(MODEL_ZIP)
                else "missing"
            ),
            "saved_model_pb_sha256": sha256_file(
                os.path.join(
                    MODEL_DIR,
                    "saved_model.pb",
                )
            ),
            "generation_date": datetime.now().strftime(
                "%Y-%m-%d"
            ),
            "parameter_count": model_info[
                "parameter_count"
            ],
            "parameter_size": format_parameter_count(
                model_info["parameter_count"]
            ),
            "signature_name": model_info[
                "signature_name"
            ],
            "output_key": model_info[
                "output_key"
            ],
            "official_hr_crop_margin": model_info[
                "pad_hr"
            ],
            "isolated_patch_lr_context": (
                f"reflect pad {model_info['pad_lr']} px each side"
            ),
            "input_channels": "B4,B3,B2,B8",
            "input_dynamic": "reflectance DN 0..10000",
            "input_size": "4x128x128 before context padding",
            "output_size": "4x512x512; saved RGB PNG",
            "seed": SEED_INFO,
            "inference_time": inference_text,
            "device_info": get_tf_device_info(
                model_info["tf"]
            ),
        }
    )


# ============================================================
# EXACT 1000-FILE METRIC VIEWS
# ============================================================

def prepare_metric_view(
    source_dir,
    samples,
    view_dir,
    label,
):
    ensure_dir(view_dir)

    for name in os.listdir(
        view_dir
    ):
        path = os.path.join(
            view_dir,
            name,
        )

        if (
            os.path.islink(path)
            or os.path.isfile(path)
        ):
            os.unlink(path)

    for sample in samples:
        name = sample["out_name"]

        src = os.path.abspath(
            os.path.join(
                source_dir,
                name,
            )
        )

        dst = os.path.join(
            view_dir,
            name,
        )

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

        os.symlink(
            src,
            dst,
        )

    visible = list_files(
        view_dir,
        (
            ".png",
            ".jpg",
            ".jpeg",
        ),
    )

    if len(visible) != TARGET_COUNT:
        raise RuntimeError(
            f"{label}: metric view should contain exactly "
            f"{TARGET_COUNT}, found {len(visible)}."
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
):
    metric_root = os.path.join(
        OUTPUT_ROOT,
        "_metric_views",
        dataset_name,
    )

    real_view = os.path.join(
        metric_root,
        "real",
    )

    gen_view = os.path.join(
        metric_root,
        "gen",
    )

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

    if DIFFUSIONSAT_ROOT in sys.path:
        sys.path.remove(
            DIFFUSIONSAT_ROOT
        )

    sys.path.insert(
        0,
        DIFFUSIONSAT_ROOT,
    )

    from metrics_utils_sr import ImageMetrics

    metrics = ImageMetrics(
        device="cpu"
    )

    results = metrics.compute(
        real_dir=real_view,
        gen_dir=gen_view,
        dataset_name=dataset_name,
    )

    print()
    print(
        f"==== {dataset_name} Metrics ===="
    )

    for k, v in results.items():
        try:
            print(
                f"{k}: {float(v):.4f}"
            )
        except Exception:
            print(
                f"{k}: {v}"
            )

    return results


def run_metrics_only():
    ensure_dir(
        OUTPUT_ROOT
    )

    cross_samples = load_cross_sensor_samples()
    same_samples = load_same_sensor_samples()

    print(
        "Cross-sensor samples:",
        len(cross_samples),
    )
    print(
        "Same-sensor samples :",
        len(same_samples),
    )

    cross_results = evaluate_task(
        samples=cross_samples,
        real_dir=os.path.join(
            DATASET_S2,
            "gt",
        ),
        gen_dir=CROSS_OUT,
        dataset_name=(
            "SR4RS_S2_10m_to_NEON_2p5m_128to512"
        ),
    )

    same_results = evaluate_task(
        samples=same_samples,
        real_dir=os.path.join(
            DATASET_RGB,
            "gt",
        ),
        gen_dir=SAME_OUT,
        dataset_name=(
            "SR4RS_S2_40m_to_10m_128to512"
        ),
    )

    metrics_df = pd.DataFrame(
        [
            cross_results,
            same_results,
        ],
        index=[
            "SR4RS_S2_10m_to_NEON_2p5m_128to512",
            "SR4RS_S2_40m_to_10m_128to512",
        ],
    )

    metrics_df.to_csv(
        METRICS_PATH
    )

    print()
    print("=" * 72)
    print("METRICS DONE")
    print("=" * 72)
    print(metrics_df)
    print()
    print(
        "Saved:",
        METRICS_PATH,
    )


# ============================================================
# MAIN
# ============================================================

def run_inference_and_metrics():
    ensure_dir(
        OUTPUT_ROOT
    )

    cross_samples = load_cross_sensor_samples()
    same_samples = load_same_sensor_samples()

    print(
        "dataset_s2 valid samples:",
        len(cross_samples),
    )
    print(
        "dataset_rgb valid samples:",
        len(same_samples),
    )

    model_info = load_sr4rs_model()

    # Task 1:
    # observed Sentinel-2 10m 128 -> official x4 SR4RS -> 512,
    # evaluated against NEON 2.5m RGB reference.
    run_dataset(
        model_info=model_info,
        samples=cross_samples,
        load_lr_fn=load_cross_lr,
        out_dir=CROSS_OUT,
        dataset_name="SR4RS_S2_10m_to_NEON_2p5m",
        task_description=(
            "cross_sensor_10m_to_2p5m_reference_enhancement"
        ),
    )

    # Task 2:
    # native S2 10m 512 -> cv2.INTER_AREA 128 synthetic 40m
    # -> official x4 SR4RS -> native S2 10m 512 target.
    run_dataset(
        model_info=model_info,
        samples=same_samples,
        load_lr_fn=load_same_lr,
        out_dir=SAME_OUT,
        dataset_name="SR4RS_S2_40m_to_10m",
        task_description=(
            "same_sensor_synthetic_40m_to_10m_super_resolution"
        ),
    )

    pd.DataFrame(
        SEED_ROWS,
        columns=[
            "dataset",
            "sample_id",
            "seed",
            "input_filename",
            "output_filename",
        ],
    ).to_csv(
        SEED_MAP_PATH,
        index=False,
    )

    pd.DataFrame(
        RUN_ROWS
    ).to_csv(
        RUN_INFO_PATH,
        index=False,
    )

    print()
    print(
        "Inference complete."
    )
    print(
        "Seed map:",
        SEED_MAP_PATH,
    )
    print(
        "Run info:",
        RUN_INFO_PATH,
    )

    # Keep model inference and metrics dependencies separated.
    # The DiffusionSat environment already contains the validated
    # pyiqa / metrics_utils_sr stack used by the other SR models.
    if not os.path.isfile(
        DIFFUSIONSAT_PYTHON
    ):
        raise FileNotFoundError(
            "Cannot find DiffusionSat Python for metrics: "
            f"{DIFFUSIONSAT_PYTHON}"
        )

    print()
    print("=" * 72)
    print(
        "Starting metrics in the validated DiffusionSat environment..."
    )
    print("=" * 72)

    subprocess.run(
        [
            DIFFUSIONSAT_PYTHON,
            str(
                Path(__file__).resolve()
            ),
            "--metrics-only",
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help=(
            "Do not load TensorFlow/SR4RS; only compute metrics "
            "using existing 1000+1000 outputs."
        ),
    )

    args = parser.parse_args()

    if args.metrics_only:
        run_metrics_only()
    else:
        run_inference_and_metrics()


if __name__ == "__main__":
    main()
