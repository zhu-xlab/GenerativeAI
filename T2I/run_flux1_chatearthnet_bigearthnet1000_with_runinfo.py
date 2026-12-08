import os
import time
from datetime import datetime
import sys
from pathlib import Path

import torch
import pandas as pd
from tqdm import tqdm
from diffusers import FluxPipeline

# Make metrics_utils.py importable.
sys.path.append("./DiffusionSat-main")
from metrics_utils import ImageMetrics


# ============================================================
# PATH CONFIG
# ============================================================

# Local FLUX model path.
FLUX_MODEL_PATH = "./flux.1/FLUX.1-schnell-1"

# Dataset metadata.
CHATEARTH_METADATA = "./DiffusionSat-main/T2I/chatearthnettest/metadata.csv"
BIGEARTHNET_METADATA = "./DiffusionSat-main/T2I/bigearthnettxttest/metadata.csv"

# Ground-truth image directory.
CHATEARTH_IMAGES_DIR = "./DiffusionSat-main/T2I/chatearthnettest/images"
BIGEARTHNET_IMAGES_DIR = "./DiffusionSat-main/T2I/bigearthnettxttest/images"

# Output directory.
OUTPUT_ROOT = "./DiffusionSat-main/flux_results_1000"


# ============================================================
# MODEL / GENERATION CONFIG
# ============================================================

NUM_IMAGES = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

# FLUX.1-schnell configuration.
GUIDANCE_SCALE = 0.0
NUM_INFERENCE_STEPS = 4
MAX_SEQUENCE_LENGTH = 256

HEIGHT = 512
WIDTH = 512

# Use CPU offload when GPU memory is insufficient.
USE_CPU_OFFLOAD = True

# As in the other benchmarks, use a fixed seed per image.
BASE_SEED = 0

# Added: run metadata output.
RUN_INFO = {}

MODEL_VERSION = 'FLUX.1-schnell'


def get_parameter_size(pipe):
    # Count the main generation transformer without double-counting text encoders.
    if hasattr(pipe, "transformer") and pipe.transformer is not None:
        count = sum(p.numel() for p in pipe.transformer.parameters())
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
        path = os.path.join(
            real_dir,
            filename,
        )

        if not os.path.isfile(path):
            missing.append(filename)

    if missing:
        raise FileNotFoundError(
            f"{dataset_name}: {len(missing)} referenced real images "
            f"are missing. First examples: {missing[:10]}"
        )


def output_filename(source_filename):
    stem = os.path.splitext(
        str(source_filename)
    )[0]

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


# ============================================================
# LOAD MODEL
# ============================================================

def load_flux_pipeline():
    print("=" * 70)
    print("Loading FLUX.1-schnell...")
    print("Model:", FLUX_MODEL_PATH)
    print("Device:", DEVICE)
    print("dtype:", DTYPE)
    print("CPU offload:", USE_CPU_OFFLOAD)
    print("=" * 70)

    pipe = FluxPipeline.from_pretrained(
        FLUX_MODEL_PATH,
        torch_dtype=DTYPE,
    )

    if USE_CPU_OFFLOAD:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(DEVICE)

    print("FLUX loaded.")
    print()

    global PARAMETER_SIZE
    PARAMETER_SIZE = get_parameter_size(pipe)
    print("Parameter size:", PARAMETER_SIZE)
    print()

    return pipe


# ============================================================
# GENERATION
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

    # Added: record pure inference time for newly generated images.
    inference_times = []

    already_generated = count_expected_generated_images(
        metadata_df,
        output_dir,
    )

    print(
        f"{dataset_name}: "
        f"{already_generated}/{NUM_IMAGES} expected images "
        f"already exist."
    )

    if already_generated >= NUM_IMAGES:
        print(
            f"{dataset_name}: generation already complete, skip."
        )

        RUN_INFO[dataset_name] = {
            "version": MODEL_VERSION,
            "checkpoint": FLUX_MODEL_PATH,
            "generation date": datetime.now().strftime("%Y-%m-%d"),
            "inference time": "N/A (0 newly generated)",
            "parameter size": PARAMETER_SIZE,
            "output size": f"{WIDTH}x{HEIGHT}",
            "seed": f"{BASE_SEED}-{BASE_SEED + NUM_IMAGES - 1}",
        }
        return

    print(
        f"Generating {dataset_name}..."
    )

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

        # Resume safely using the target filename, as in the SD3.5 version.
        if os.path.isfile(save_path):
            continue

        seed = BASE_SEED + int(idx)

        if DEVICE == "cuda" and not USE_CPU_OFFLOAD:
            generator = torch.Generator(
                device=DEVICE
            ).manual_seed(
                seed
            )
        else:
            generator = torch.Generator(
                "cpu"
            ).manual_seed(
                seed
            )

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        inference_start = time.perf_counter()

        with torch.inference_mode():
            image = pipe(
                prompt=caption,
                guidance_scale=GUIDANCE_SCALE,
                num_inference_steps=NUM_INFERENCE_STEPS,
                max_sequence_length=MAX_SEQUENCE_LENGTH,
                generator=generator,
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
        avg_inference_time = sum(inference_times) / len(inference_times)
        inference_time_text = f"{avg_inference_time:.4f} s/image"
    else:
        inference_time_text = "N/A (0 newly generated)"

    RUN_INFO[dataset_name] = {
        "version": MODEL_VERSION,
        "checkpoint": FLUX_MODEL_PATH,
        "generation date": datetime.now().strftime("%Y-%m-%d"),
        "inference time": inference_time_text,
        "parameter size": PARAMETER_SIZE,
        "output size": f"{WIDTH}x{HEIGHT}",
        "seed": f"{BASE_SEED}-{BASE_SEED + NUM_IMAGES - 1}",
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
# DATASET RUNNER
# ============================================================

def run_dataset(
    pipe,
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

    # Keep the same naming rule as the SD3.5 version.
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

    print()
    print(
        f"Computing metrics for {dataset_name}..."
    )

    metrics = ImageMetrics(
        device="cpu"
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

    pipe = load_flux_pipeline()

    chatearth_results = run_dataset(
        pipe=pipe,
        dataset_name="ChatEarthNet",
        metadata_path=CHATEARTH_METADATA,
        real_dir=CHATEARTH_IMAGES_DIR,
    )

    bigearthnet_results = run_dataset(
        pipe=pipe,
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

    save_path = os.path.join(
        OUTPUT_ROOT,
        "flux_metrics_summary_chatearthnet_bigearthnet.csv",
    )

    results_df.to_csv(
        save_path
    )

    print()
    print("=" * 70)
    print("ALL DATASETS FINISHED")
    print("=" * 70)
    print(
        f"Metrics saved to: {save_path}"
    )

    # ========================================================
    # Added: summarize model and generation settings.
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
        ],
    )

    run_info_path = os.path.join(
        OUTPUT_ROOT,
        'flux_generation_info.csv',
    )

    run_info_df.to_csv(
        run_info_path
    )

    print()
    print("=" * 70)
    print("GENERATION INFO")
    print("=" * 70)
    print(run_info_df.to_string())
    print()
    print(
        f"Generation info saved to: {run_info_path}"
    )


if __name__ == "__main__":
    main()
