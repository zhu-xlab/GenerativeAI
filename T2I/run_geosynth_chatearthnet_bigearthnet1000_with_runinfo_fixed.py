import os
import sys
import time
from datetime import datetime

import torch
import pandas as pd
from tqdm import tqdm

from diffusers import StableDiffusionPipeline

# metrics
# IMPORTANT:
# This benchmark must use the SAME metrics_utils.py as Text2Earth/SD3.5/FLUX.
# The script is normally launched from ./GeoSynth-main, which also
# contains a different metrics_utils.py whose compute() signature expects
# mask_dir instead of metadata_df.  Prepend DiffusionSat-main so Python imports
# the benchmark metrics implementation with:
#   compute(real_dir, gen_dir, metadata_df, dataset_name)
DIFFUSIONSAT_ROOT = "./DiffusionSat-main"

if DIFFUSIONSAT_ROOT in sys.path:
    sys.path.remove(DIFFUSIONSAT_ROOT)

sys.path.insert(0, DIFFUSIONSAT_ROOT)

import metrics_utils
from metrics_utils import ImageMetrics


# ============================================================
# PATH CONFIG
# ============================================================

GEOSYNTH_MODEL = "./GeoSynth-main/GeoSynth"

CHATEARTH_METADATA = (
    "./DiffusionSat-main/"
    "T2I/chatearthnettest/metadata.csv"
)

CHATEARTH_IMAGES_DIR = (
    "./DiffusionSat-main/"
    "T2I/chatearthnettest/images"
)

BIGEARTHNET_METADATA = (
    "./DiffusionSat-main/"
    "T2I/bigearthnettxttest/metadata.csv"
)

BIGEARTHNET_IMAGES_DIR = (
    "./DiffusionSat-main/"
    "T2I/bigearthnettxttest/images"
)

OUTPUT_ROOT = (
    "./DiffusionSat-main/GeoSynth_results_1000"
)


# ============================================================
# SETTINGS
# ============================================================

NUM_IMAGES = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

# The original GeoSynth text-to-image script leaves these commented out.
# We keep the interface identical to the Text2Earth-style benchmark script,
# but use explicit defaults for reproducibility.
HEIGHT = 512
WIDTH = 512
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5

BASE_SEED = 0

MODEL_VERSION = "GeoSynth"
RUN_INFO = {}


# ============================================================
# HELPERS
# ============================================================

def load_metadata(path):
    df = pd.read_csv(path)

    if "image_filename" not in df.columns:
        raise ValueError("metadata missing image_filename")

    if "caption" not in df.columns:
        raise ValueError("metadata missing caption")

    return df


def validate_metadata(df, dataset_name):
    if len(df) < NUM_IMAGES:
        raise ValueError(
            f"{dataset_name}: metadata only has {len(df)} rows, "
            f"but NUM_IMAGES={NUM_IMAGES}"
        )

    if df["image_filename"].isna().any():
        raise ValueError(f"{dataset_name}: image_filename contains NaN")

    if df["caption"].isna().any():
        raise ValueError(f"{dataset_name}: caption contains NaN")

    return df.iloc[:NUM_IMAGES].copy().reset_index(drop=True)


def validate_real_images(metadata_df, real_dir, dataset_name):
    if not os.path.isdir(real_dir):
        raise FileNotFoundError(
            f"{dataset_name}: real image directory not found: {real_dir}"
        )

    missing = []

    for img_name in metadata_df["image_filename"].astype(str):
        path = os.path.join(real_dir, img_name)
        if not os.path.isfile(path):
            missing.append(img_name)

    if missing:
        raise FileNotFoundError(
            f"{dataset_name}: {len(missing)} real images are missing. "
            f"Examples: {missing[:10]}"
        )


def count_expected_generated_images(metadata_df, output_dir):
    count = 0

    for img_name in metadata_df["image_filename"].astype(str):
        save_path = os.path.join(output_dir, img_name)
        if os.path.isfile(save_path):
            count += 1

    return count


def format_parameter_count(count):
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.3f}B"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.3f}M"
    if count >= 1_000:
        return f"{count / 1_000:.3f}K"
    return str(count)


def get_parameter_size(pipe):
    if hasattr(pipe, "unet") and pipe.unet is not None:
        count = sum(p.numel() for p in pipe.unet.parameters())
    else:
        count = 0
        seen = set()

        for comp in pipe.components.values():
            if isinstance(comp, torch.nn.Module):
                for p in comp.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        count += p.numel()

    return format_parameter_count(count)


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
            f"cuda={torch.version.cuda}; "
            f"cuda_capability={capability_text}"
        )

    return f"device={DEVICE}; dtype={DTYPE}"


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("=" * 70)
    print("Loading GeoSynth model...")
    print("Checkpoint:", GEOSYNTH_MODEL)
    print("Device:", DEVICE)
    print("dtype:", DTYPE)
    print("=" * 70)

    pipe = StableDiffusionPipeline.from_pretrained(
        GEOSYNTH_MODEL,
        torch_dtype=DTYPE
    )

    pipe = pipe.to(DEVICE)

    parameter_size = get_parameter_size(pipe)

    print("GeoSynth model loaded.")
    print("Pipeline:", pipe.__class__.__name__)
    print("Parameter size:", parameter_size)
    print("Device info:", get_device_info())
    print()

    return pipe, parameter_size


# ============================================================
# GENERATE IMAGES
# ============================================================

def generate_images(pipe, metadata_df, dataset_name, output_dir, parameter_size):

    os.makedirs(output_dir, exist_ok=True)

    existing = count_expected_generated_images(metadata_df, output_dir)

    if existing >= NUM_IMAGES:
        print(f"{dataset_name}: already has {existing} generated images, skip generation.")

        RUN_INFO[dataset_name] = {
            "version": MODEL_VERSION,
            "checkpoint": GEOSYNTH_MODEL,
            "generation date": datetime.now().strftime("%Y-%m-%d"),
            "inference time": "N/A (0 newly generated)",
            "parameter size": parameter_size,
            "output size": f"{WIDTH}x{HEIGHT}",
            "seed": f"{BASE_SEED}-{BASE_SEED + NUM_IMAGES - 1}",
            "device info": get_device_info(),
        }

        return

    print(f"Generating {dataset_name} images...")

    inference_times = []

    for idx, row in tqdm(metadata_df.iloc[:NUM_IMAGES].iterrows(), total=NUM_IMAGES):
        caption = str(row["caption"])
        name = str(row["image_filename"])

        save_path = os.path.join(output_dir, name)

        if os.path.exists(save_path):
            continue

        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        generator = torch.Generator(device=DEVICE).manual_seed(BASE_SEED + int(idx))

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()

        image = pipe(
            caption,
            generator=generator,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            height=HEIGHT,
            width=WIDTH,
        ).images[0]

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - t0
        inference_times.append(elapsed)

        image.save(save_path)

    final_count = count_expected_generated_images(metadata_df, output_dir)

    if final_count != NUM_IMAGES:
        raise RuntimeError(
            f"{dataset_name}: generation incomplete. "
            f"Expected {NUM_IMAGES}, found {final_count}."
        )

    if inference_times:
        avg_time = sum(inference_times) / len(inference_times)
        inference_time_text = f"{avg_time:.4f} s/image ({len(inference_times)} newly generated)"
    else:
        inference_time_text = "N/A (0 newly generated)"

    RUN_INFO[dataset_name] = {
        "version": MODEL_VERSION,
        "checkpoint": GEOSYNTH_MODEL,
        "generation date": datetime.now().strftime("%Y-%m-%d"),
        "inference time": inference_time_text,
        "parameter size": parameter_size,
        "output size": f"{WIDTH}x{HEIGHT}",
        "seed": f"{BASE_SEED}-{BASE_SEED + NUM_IMAGES - 1}",
        "device info": get_device_info(),
    }

    print(f"{dataset_name} generation finished. Saved images: {final_count}")


# ============================================================
# RUN DATASET
# ============================================================

def run_dataset(pipe, parameter_size, dataset_name, metadata_path, real_dir):

    metadata_df = load_metadata(metadata_path)
    metadata_df = validate_metadata(metadata_df, dataset_name)
    validate_real_images(metadata_df, real_dir, dataset_name)

    gen_dir = os.path.join(OUTPUT_ROOT, dataset_name + "_generated")

    generate_images(pipe, metadata_df, dataset_name, gen_dir, parameter_size)

    metrics = ImageMetrics(device="cpu")

    results = metrics.compute(
        real_dir=real_dir,
        gen_dir=gen_dir,
        metadata_df=metadata_df.iloc[:NUM_IMAGES],
        dataset_name=dataset_name
    )

    print(f"\n===== {dataset_name} RESULTS =====")

    for k, v in results.items():
        if isinstance(v, (int, float)):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    return results


# ============================================================
# SAVE INFO
# ============================================================

def save_generation_info():

    info_df = pd.DataFrame(
        [
            RUN_INFO["ChatEarthNet"],
            RUN_INFO["BigEarthNet.txt"],
        ],
        index=["ChatEarthNet", "BigEarthNet.txt"],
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

    info_path = os.path.join(
        OUTPUT_ROOT,
        "geosynth_generation_info.csv"
    )

    info_df.to_csv(info_path)

    print("\n" + "=" * 70)
    print("GENERATION INFO")
    print("=" * 70)
    print(info_df.to_string())
    print(f"\nGeneration info saved: {info_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    print("Using metrics_utils:", metrics_utils.__file__)

    expected_metrics = os.path.join(
        DIFFUSIONSAT_ROOT,
        "metrics_utils.py"
    )

    if os.path.abspath(metrics_utils.__file__) != os.path.abspath(expected_metrics):
        raise RuntimeError(
            "Wrong metrics_utils imported. Expected: "
            f"{expected_metrics}, got: {metrics_utils.__file__}"
        )

    pipe, parameter_size = load_model()

    chatearth_results = run_dataset(
        pipe,
        parameter_size,
        "ChatEarthNet",
        CHATEARTH_METADATA,
        CHATEARTH_IMAGES_DIR
    )

    bigearthnet_results = run_dataset(
        pipe,
        parameter_size,
        "BigEarthNet.txt",
        BIGEARTHNET_METADATA,
        BIGEARTHNET_IMAGES_DIR
    )

    results_df = pd.DataFrame(
        [chatearth_results, bigearthnet_results],
        index=["ChatEarthNet", "BigEarthNet.txt"]
    )

    save_path = os.path.join(
        OUTPUT_ROOT,
        "geosynth_metrics_summary.csv"
    )

    results_df.to_csv(save_path)

    print(f"\nMetrics saved: {save_path}")

    save_generation_info()


if __name__ == "__main__":
    main()
