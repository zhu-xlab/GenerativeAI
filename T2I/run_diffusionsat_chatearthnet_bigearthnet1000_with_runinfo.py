import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import pandas as pd
from tqdm import tqdm

# Make DiffusionSat and metrics_utils.py importable.
sys.path.append("./DiffusionSat-main")

from metrics_utils import ImageMetrics
from diffusionsat import (
    SatUNet,
    DiffusionSatPipeline,
    metadata_normalize,
)


# ============================================================
# PATH CONFIG
# ============================================================

MODEL_BASE_PATH = (
    "./DiffusionSat-main/"
    "finetune_sd21_sn-satlas-fmow_snr5_md7norm_bs64"
)
CHECKPOINT = "checkpoint-150000"

CHATEARTH_METADATA = (
    "./DiffusionSat-main/T2I/chatearthnettest/metadata.csv"
)
CHATEARTH_IMAGES_DIR = (
    "./DiffusionSat-main/T2I/chatearthnettest/images"
)

BIGEARTHNET_METADATA = (
    "./DiffusionSat-main/T2I/bigearthnettxttest/metadata.csv"
)
BIGEARTHNET_IMAGES_DIR = (
    "./DiffusionSat-main/T2I/bigearthnettxttest/images"
)

OUTPUT_ROOT = "./DiffusionSat-main/diffusionsat_results_1000"


# ============================================================
# SETTINGS
# ============================================================

NUM_IMAGES = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Preserve the original DiffusionSat float32 setting.
DTYPE = torch.float32

NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 7.5

HEIGHT = 512
WIDTH = 512

BASE_SEED = 0

MODEL_VERSION = "DiffusionSat"

RUN_INFO = {}


# ============================================================
# HELPERS
# ============================================================

def load_metadata(path, dataset_name):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{dataset_name}: metadata not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "image_filename",
        "category",
        "caption",
    ]

    missing_columns = [
        c for c in required_columns
        if c not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name}: metadata missing columns: "
            f"{missing_columns}"
        )

    if len(df) < NUM_IMAGES:
        raise ValueError(
            f"{dataset_name}: metadata has only {len(df)} rows, "
            f"but NUM_IMAGES={NUM_IMAGES}"
        )

    # Use exactly the first 1000 samples from each dataset.
    df = df.iloc[:NUM_IMAGES].copy().reset_index(drop=True)

    if df["image_filename"].isna().any():
        raise ValueError(
            f"{dataset_name}: image_filename contains NaN"
        )

    if df["caption"].isna().any():
        raise ValueError(
            f"{dataset_name}: caption contains NaN"
        )

    if df["image_filename"].duplicated().any():
        duplicated = (
            df.loc[
                df["image_filename"].duplicated(keep=False),
                "image_filename",
            ]
            .astype(str)
            .tolist()[:20]
        )

        raise ValueError(
            f"{dataset_name}: duplicated image_filename values: "
            f"{duplicated}"
        )

    return df


def validate_real_images(metadata_df, real_dir, dataset_name):
    if not os.path.isdir(real_dir):
        raise FileNotFoundError(
            f"{dataset_name}: real image directory not found: "
            f"{real_dir}"
        )

    missing = []

    for filename in metadata_df["image_filename"].astype(str):
        real_path = os.path.join(
            real_dir,
            filename,
        )

        if not os.path.isfile(real_path):
            missing.append(filename)

    if missing:
        raise FileNotFoundError(
            f"{dataset_name}: {len(missing)} referenced real images "
            f"are missing. First examples: {missing[:10]}"
        )


def output_filename(source_filename):
    stem = Path(str(source_filename)).stem
    return stem + ".png"


def count_expected_generated_images(
    metadata_df,
    output_dir,
):
    count = 0

    for filename in metadata_df["image_filename"].astype(str):
        save_path = os.path.join(
            output_dir,
            output_filename(filename),
        )

        if os.path.isfile(save_path):
            count += 1

    return count


def get_parameter_size(pipe):
    # DiffusionSat's main generation network is SatUNet / pipe.unet.
    if hasattr(pipe, "unet") and pipe.unet is not None:
        count = sum(
            p.numel()
            for p in pipe.unet.parameters()
        )
    else:
        count = 0
        seen = set()

        for component in pipe.components.values():
            if isinstance(component, torch.nn.Module):
                for p in component.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        count += p.numel()

    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.3f}B"

    if count >= 1_000_000:
        return f"{count / 1_000_000:.3f}M"

    return str(count)


def get_device_info():
    if DEVICE == "cuda":
        gpu_name = torch.cuda.get_device_name(0)

        try:
            capability = torch.cuda.get_device_capability(0)
            capability_text = (
                f"{capability[0]}.{capability[1]}"
            )
        except Exception:
            capability_text = "unknown"

        return (
            f"device={DEVICE}; "
            f"gpu={gpu_name}; "
            f"dtype={DTYPE}; "
            f"cuda={torch.version.cuda}; "
            f"cuda_capability={capability_text}"
        )

    return (
        f"device={DEVICE}; "
        f"dtype={DTYPE}"
    )


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():
    print("=" * 70)
    print("Loading DiffusionSat model...")
    print("Model base:", MODEL_BASE_PATH)
    print("Checkpoint:", CHECKPOINT)
    print("Device:", DEVICE)
    print("dtype:", DTYPE)
    print("=" * 70)

    checkpoint_path = os.path.join(
        MODEL_BASE_PATH,
        CHECKPOINT,
    )

    unet = SatUNet.from_pretrained(
        checkpoint_path,
        subfolder="unet",
        torch_dtype=DTYPE,
    )

    pipe = DiffusionSatPipeline.from_pretrained(
        MODEL_BASE_PATH,
        unet=unet,
        torch_dtype=DTYPE,
    )

    pipe = pipe.to(DEVICE)

    print("Model loaded.")

    global PARAMETER_SIZE
    PARAMETER_SIZE = get_parameter_size(pipe)

    print(
        "Parameter size:",
        PARAMETER_SIZE,
    )

    print(
        "Device info:",
        get_device_info(),
    )

    print()

    return pipe


# ============================================================
# GENERATE DATASET
# ============================================================

def generate_images(
    pipe,
    metadata_df,
    dataset_name,
    output_dir,
):
    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    inference_times = []

    existing = count_expected_generated_images(
        metadata_df,
        output_dir,
    )

    print(
        f"{dataset_name}: "
        f"{existing}/{NUM_IMAGES} expected images already exist."
    )

    if existing >= NUM_IMAGES:
        print(
            f"{dataset_name}: generation already complete, skip."
        )

        RUN_INFO[dataset_name] = {
            "version": MODEL_VERSION,
            "checkpoint": os.path.join(
                MODEL_BASE_PATH,
                CHECKPOINT,
            ),
            "generation date": datetime.now().strftime(
                "%Y-%m-%d"
            ),
            "inference time": (
                "N/A (0 newly generated)"
            ),
            "parameter size": PARAMETER_SIZE,
            "output size": f"{WIDTH}x{HEIGHT}",
            "seed": (
                f"{BASE_SEED}-"
                f"{BASE_SEED + NUM_IMAGES - 1}"
            ),
            "device info": get_device_info(),
        }

        return

    print(
        f"Generating {dataset_name} images..."
    )

    # Preserve the original DiffusionSat metadata conditioning.
    default_metadata_raw = [
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        0,
        0,
    ]

    default_metadata = metadata_normalize(
        default_metadata_raw
    ).tolist()

    for idx, row in tqdm(
        metadata_df.iterrows(),
        total=len(metadata_df),
        desc=dataset_name,
    ):
        caption = str(
            row["caption"]
        ).strip()

        source_filename = str(
            row["image_filename"]
        )

        save_name = output_filename(
            source_filename
        )

        save_path = os.path.join(
            output_dir,
            save_name,
        )

        # Resume safely using the target filename associated with each metadata row.
        if os.path.isfile(save_path):
            continue

        seed = BASE_SEED + int(idx)

        # The original DiffusionSat script has no explicit generator argument;
        # use the global PyTorch seed for per-sample reproducibility.
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()

        inference_start = time.perf_counter()

        with torch.inference_mode():
            image = pipe(
                caption,
                metadata=default_metadata,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                height=HEIGHT,
                width=WIDTH,
            ).images[0]

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        inference_times.append(
            time.perf_counter() - inference_start
        )

        image.save(
            save_path
        )

    final_count = count_expected_generated_images(
        metadata_df,
        output_dir,
    )

    if inference_times:
        avg_inference_time = (
            sum(inference_times)
            / len(inference_times)
        )

        inference_time_text = (
            f"{avg_inference_time:.4f} s/image"
        )
    else:
        inference_time_text = (
            "N/A (0 newly generated)"
        )

    RUN_INFO[dataset_name] = {
        "version": MODEL_VERSION,
        "checkpoint": os.path.join(
            MODEL_BASE_PATH,
            CHECKPOINT,
        ),
        "generation date": datetime.now().strftime(
            "%Y-%m-%d"
        ),
        "inference time": inference_time_text,
        "parameter size": PARAMETER_SIZE,
        "output size": f"{WIDTH}x{HEIGHT}",
        "seed": (
            f"{BASE_SEED}-"
            f"{BASE_SEED + NUM_IMAGES - 1}"
        ),
        "device info": get_device_info(),
    }

    print(
        f"{dataset_name} generation finished. "
        f"Expected generated images: "
        f"{final_count}/{NUM_IMAGES}"
    )

    if final_count != NUM_IMAGES:
        raise RuntimeError(
            f"{dataset_name}: generation incomplete. "
            f"Expected {NUM_IMAGES}, found {final_count}."
        )


# ============================================================
# RUN DATASET
# ============================================================

def run_dataset(
    pipe,
    metrics,
    dataset_name,
    metadata_path,
    real_dir,
):
    print()
    print("=" * 70)
    print(
        f"RUNNING DATASET: {dataset_name}"
    )
    print("=" * 70)

    metadata_df = load_metadata(
        metadata_path,
        dataset_name,
    )

    validate_real_images(
        metadata_df,
        real_dir,
        dataset_name,
    )

    safe_dataset_name = (
        dataset_name
        .replace(".", "")
        .replace(" ", "_")
    )

    gen_dir = os.path.join(
        OUTPUT_ROOT,
        f"{safe_dataset_name}_generated",
    )

    generate_images(
        pipe=pipe,
        metadata_df=metadata_df,
        dataset_name=dataset_name,
        output_dir=gen_dir,
    )

    results = metrics.compute(
        real_dir=real_dir,
        gen_dir=gen_dir,
        metadata_df=metadata_df,
        dataset_name=dataset_name,
    )

    print()
    print(
        f"===== {dataset_name} RESULTS ====="
    )

    for key, value in results.items():
        if isinstance(
            value,
            (int, float),
        ):
            print(
                f"{key}: {value:.4f}"
            )
        else:
            print(
                f"{key}: {value}"
            )

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(
        OUTPUT_ROOT,
        exist_ok=True,
    )

    pipe = load_model()

    # Keep metrics on CPU, matching the original implementation.
    metrics = ImageMetrics(
        device="cpu"
    )

    chatearth_results = run_dataset(
        pipe=pipe,
        metrics=metrics,
        dataset_name="ChatEarthNet",
        metadata_path=CHATEARTH_METADATA,
        real_dir=CHATEARTH_IMAGES_DIR,
    )

    bigearthnet_results = run_dataset(
        pipe=pipe,
        metrics=metrics,
        dataset_name="BigEarthNet.txt",
        metadata_path=BIGEARTHNET_METADATA,
        real_dir=BIGEARTHNET_IMAGES_DIR,
    )

    results_df = pd.DataFrame(
        [
            chatearth_results,
            bigearthnet_results,
        ],
        index=[
            "ChatEarthNet",
            "BigEarthNet.txt",
        ],
    )

    metrics_save_path = os.path.join(
        OUTPUT_ROOT,
        "diffusionsat_metrics_summary.csv",
    )

    results_df.to_csv(
        metrics_save_path
    )

    print()
    print(
        f"Metrics saved to: "
        f"{metrics_save_path}"
    )

    # ========================================================
    # Summarize model and generation settings.
    # ========================================================

    run_info_df = pd.DataFrame(
        [
            RUN_INFO["ChatEarthNet"],
            RUN_INFO["BigEarthNet.txt"],
        ],
        index=[
            "ChatEarthNet",
            "BigEarthNet.txt",
        ],
        columns=[
            "version",
            "checkpoint",
            "generation date",
            "inference time",
            "parameter size",
            "output size",
            "seed",
            "device info",
        ],
    )

    run_info_path = os.path.join(
        OUTPUT_ROOT,
        "diffusionsat_generation_info.csv",
    )

    run_info_df.to_csv(
        run_info_path
    )

    print()
    print("=" * 70)
    print("GENERATION INFO")
    print("=" * 70)

    print(
        run_info_df.to_string()
    )

    print()

    print(
        f"Generation info saved to: "
        f"{run_info_path}"
    )


if __name__ == "__main__":
    main()
