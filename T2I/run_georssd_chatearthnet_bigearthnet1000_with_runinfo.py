import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import pandas as pd
from tqdm import tqdm
from diffusers import StableDiffusionPipeline

# metrics
sys.path.append("./DiffusionSat-main")
from metrics_utils import ImageMetrics


# ============================================================
# PATH CONFIG
# ============================================================

GEORSSD_MODEL = "./DiffusionSat-main/22000"

CHATEARTH_METADATA = "./DiffusionSat-main/T2I/chatearthnettest/metadata.csv"
CHATEARTH_IMAGES_DIR = "./DiffusionSat-main/T2I/chatearthnettest/images"

BIGEARTHNET_METADATA = "./DiffusionSat-main/T2I/bigearthnettxttest/metadata.csv"
BIGEARTHNET_IMAGES_DIR = "./DiffusionSat-main/T2I/bigearthnettxttest/images"

OUTPUT_ROOT = "./DiffusionSat-main/georssd_results_1000"


# ============================================================
# SETTINGS
# ============================================================

NUM_IMAGES = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

HEIGHT = 512
WIDTH = 512

GUIDANCE = 7.5
STEPS = 50

NEG_PROMPT = "blurry, distorted, low quality"

BASE_SEED = 0

# Added: run metadata output.
RUN_INFO = {}

MODEL_VERSION = "GeoRSSD"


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


def count_expected_generated_images(metadata_df, output_dir):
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
    # Prefer the UNet count to avoid counting shared components twice.
    if hasattr(pipe, "unet") and pipe.unet is not None:
        count = sum(p.numel() for p in pipe.unet.parameters())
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
            capability_text = f"{capability[0]}.{capability[1]}"
        except Exception:
            capability_text = "unknown"

        return (
            f"device={DEVICE}; "
            f"gpu={gpu_name}; "
            f"dtype={DTYPE}; "
            f"cuda_capability={capability_text}"
        )

    return f"device={DEVICE}; dtype={DTYPE}"


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():
    print("=" * 70)
    print("Loading GeoRSSD...")
    print("Model:", GEORSSD_MODEL)
    print("Device:", DEVICE)
    print("dtype:", DTYPE)
    print("=" * 70)

    pipe = StableDiffusionPipeline.from_pretrained(
        GEORSSD_MODEL,
        torch_dtype=DTYPE,
    )

    pipe = pipe.to(DEVICE)

    pipe.enable_attention_slicing()

    print("GeoRSSD loaded")

    global PARAMETER_SIZE
    PARAMETER_SIZE = get_parameter_size(pipe)
    print("Parameter size:", PARAMETER_SIZE)
    print()

    return pipe


# ============================================================
# GENERATE IMAGE
# ============================================================

def generate_image(pipe, prompt, seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    with torch.inference_mode():
        image = pipe(
            prompt=prompt,
            negative_prompt=NEG_PROMPT,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            height=HEIGHT,
            width=WIDTH,
            generator=generator
        ).images[0]

    if DEVICE == "cuda":
        torch.cuda.synchronize()
    inference_time = time.perf_counter() - start_time

    return image, inference_time


# ============================================================
# GENERATE DATASET
# ============================================================

def generate_dataset(pipe, metadata, dataset_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    inference_times = []

    existing = count_expected_generated_images(metadata, output_dir)

    print(
        f"{dataset_name}: "
        f"{existing}/{NUM_IMAGES} expected images already exist."
    )

    if existing >= NUM_IMAGES:
        print(f"{dataset_name}: generation already complete, skip.")

        RUN_INFO[dataset_name] = {
            "version": MODEL_VERSION,
            "checkpoint": GEORSSD_MODEL,
            "generation date": datetime.now().strftime("%Y-%m-%d"),
            "inference time": "N/A (0 newly generated)",
            "parameter size": PARAMETER_SIZE,
            "output size": f"{WIDTH}x{HEIGHT}",
            "seed": f"{BASE_SEED}-{BASE_SEED + NUM_IMAGES - 1}",
            "device info": get_device_info(),
        }
        return

    print(f"Generating {dataset_name} images...")

    for i, row in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc=dataset_name
    ):
        caption = str(row["caption"]).strip()
        name = Path(str(row["image_filename"])).stem

        save_path = os.path.join(output_dir, name + ".png")

        if os.path.exists(save_path):
            continue

        img, infer_time = generate_image(
            pipe,
            caption,
            seed=BASE_SEED + int(i)
        )

        inference_times.append(infer_time)
        img.save(save_path)

    final_count = count_expected_generated_images(metadata, output_dir)

    if inference_times:
        avg_inference_time = sum(inference_times) / len(inference_times)
        inference_time_text = f"{avg_inference_time:.4f} s/image"
    else:
        inference_time_text = "N/A (0 newly generated)"

    RUN_INFO[dataset_name] = {
        "version": MODEL_VERSION,
        "checkpoint": GEORSSD_MODEL,
        "generation date": datetime.now().strftime("%Y-%m-%d"),
        "inference time": inference_time_text,
        "parameter size": PARAMETER_SIZE,
        "output size": f"{WIDTH}x{HEIGHT}",
        "seed": f"{BASE_SEED}-{BASE_SEED + NUM_IMAGES - 1}",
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

def run_dataset(pipe, name, metadata_path, real_dir):
    print()
    print("=" * 70)
    print(f"RUNNING DATASET: {name}")
    print("=" * 70)

    metadata = load_metadata(metadata_path, name)

    validate_real_images(metadata, real_dir, name)

    safe_dataset_name = (
        name
        .replace(".", "")
        .replace(" ", "_")
    )

    gen_dir = os.path.join(OUTPUT_ROOT, f"{safe_dataset_name}_generated")

    generate_dataset(pipe, metadata, name, gen_dir)

    metrics = ImageMetrics(device="cpu")

    results = metrics.compute(
        real_dir=real_dir,
        gen_dir=gen_dir,
        metadata_df=metadata,
        dataset_name=name
    )

    print(f"\n===== {name} RESULTS =====")

    for k, v in results.items():
        if isinstance(v, (int, float)):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    pipe = load_model()

    chatearth = run_dataset(
        pipe,
        "ChatEarthNet",
        CHATEARTH_METADATA,
        CHATEARTH_IMAGES_DIR
    )

    bigearthnet = run_dataset(
        pipe,
        "BigEarthNet.txt",
        BIGEARTHNET_METADATA,
        BIGEARTHNET_IMAGES_DIR
    )

    df = pd.DataFrame(
        [chatearth, bigearthnet],
        index=["ChatEarthNet", "BigEarthNet.txt"]
    )

    save_path = os.path.join(
        OUTPUT_ROOT,
        "georssd_metrics_summary.csv"
    )

    df.to_csv(save_path)

    print(f"\nMetrics saved: {save_path}")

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
            "device info",
        ],
    )

    run_info_path = os.path.join(
        OUTPUT_ROOT,
        "georssd_generation_info.csv",
    )

    run_info_df.to_csv(run_info_path)

    print()
    print("=" * 70)
    print("GENERATION INFO")
    print("=" * 70)
    print(run_info_df.to_string())
    print()
    print(f"Generation info saved to: {run_info_path}")


if __name__ == "__main__":
    main()
