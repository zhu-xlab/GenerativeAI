import os

# Keep the original CRSDiff runtime setting unchanged.
os.environ["XFORMERS_DISABLED"] = "1"

import sys
import time
from datetime import datetime

import cv2
import einops
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from metrics_utils_t2i import ImageMetrics


# ===============================
# CRSDIFF PATH
# ===============================

# Keep the original project import path.
CRSDIFF_ROOT = "./CRSDiff-main"
sys.path.append(CRSDIFF_ROOT)

from utils.share import *
import utils.config as config
from models.util import create_model, load_state_dict
from models.ddim_hacked import DDIMSampler


# ===============================
# DATA PATH
# ===============================
#
# SAME text-to-image benchmark inputs as Text2Earth / GeoSynth:
# ChatEarthNet + BigEarthNet.txt, 1000 samples each.
# Do not change metadata/image interface.
# ===============================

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
    "./DiffusionSat-main/"
    "CRSDiff_results_1000"
)


# ===============================
# MODEL PATH
# ===============================

CRSDIFF_CONFIG = (
    "./CRS-Diff-main/"
    "configs/crs.yaml"
)

CRSDIFF_CKPT = (
    "./CRS-Diff-main/"
    "ckpts/last.ckpt"
)


# ===============================
# SETTINGS
# ===============================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_IMAGES = 1000

H = 512
W = 512

DDIM_STEPS = 50
GUIDANCE = 7.5

NEG_PROMPT = "blurry, distorted, low quality"
A_PROMPT = "best quality, extremely detailed"

# Keep text-only CRSDiff setting unchanged.
CONTROL_STRENGTH = 0

# Deterministic per-sample seeds for the 1000-image benchmark.
BASE_SEED = 0

MODEL_VERSION = "CRSDiff"
RUN_INFO = {}


# ===============================
# HELPERS
# ===============================

def load_metadata(path):
    df = pd.read_csv(path)

    if "image_filename" not in df.columns:
        raise ValueError(
            f"metadata missing image_filename: {path}"
        )

    if "caption" not in df.columns:
        raise ValueError(
            f"metadata missing caption: {path}"
        )

    return df


def prepare_metadata(df, dataset_name):
    if len(df) < NUM_IMAGES:
        raise ValueError(
            f"{dataset_name}: metadata has only "
            f"{len(df)} rows, but NUM_IMAGES={NUM_IMAGES}"
        )

    df = (
        df.iloc[:NUM_IMAGES]
        .copy()
        .reset_index(drop=True)
    )

    if df["image_filename"].isna().any():
        raise ValueError(
            f"{dataset_name}: image_filename contains NaN"
        )

    if df["caption"].isna().any():
        raise ValueError(
            f"{dataset_name}: caption contains NaN"
        )

    return df


def validate_real_images(
    metadata_df,
    real_dir,
    dataset_name
):
    if not os.path.isdir(real_dir):
        raise FileNotFoundError(
            f"{dataset_name}: real image directory "
            f"not found: {real_dir}"
        )

    missing = []

    for name in metadata_df[
        "image_filename"
    ].astype(str):
        path = os.path.join(
            real_dir,
            name
        )

        if not os.path.isfile(path):
            missing.append(name)

    if missing:
        raise FileNotFoundError(
            f"{dataset_name}: {len(missing)} real images "
            f"are missing. Examples: {missing[:10]}"
        )


def count_generated_images(
    metadata_df,
    folder
):
    if not os.path.isdir(folder):
        return 0

    count = 0

    for name in metadata_df[
        "image_filename"
    ].astype(str):
        path = os.path.join(
            folder,
            name
        )

        if os.path.isfile(path):
            count += 1

    return count


def format_parameter_count(count):
    if count >= 1_000_000_000:
        return (
            f"{count / 1_000_000_000:.3f}B"
        )

    if count >= 1_000_000:
        return (
            f"{count / 1_000_000:.3f}M"
        )

    if count >= 1_000:
        return (
            f"{count / 1_000:.3f}K"
        )

    return str(count)


def get_parameter_size(model):
    count = sum(
        p.numel()
        for p in model.parameters()
    )

    return format_parameter_count(
        count
    )


def get_device_info():
    if DEVICE == "cuda":
        gpu_name = (
            torch.cuda.get_device_name(0)
        )

        try:
            capability = (
                torch.cuda.get_device_capability(0)
            )
            capability_text = (
                f"{capability[0]}."
                f"{capability[1]}"
            )
        except Exception:
            capability_text = "unknown"

        return (
            f"device={DEVICE}; "
            f"gpu={gpu_name}; "
            f"cuda={torch.version.cuda}; "
            f"cuda_capability={capability_text}"
        )

    return (
        f"device={DEVICE}"
    )


# ===============================
# LOAD MODEL
# ===============================

def load_model():

    print("=" * 70)
    print("Loading CRSDiff model...")
    print("Config:", CRSDIFF_CONFIG)
    print("Checkpoint:", CRSDIFF_CKPT)
    print("Device:", DEVICE)
    print("=" * 70)

    model = create_model(
        CRSDIFF_CONFIG
    )

    model.load_state_dict(
        load_state_dict(
            CRSDIFF_CKPT,
            location=DEVICE
        )
    )

    model = model.to(
        DEVICE
    )

    model.eval()

    model.cond_stage_model = (
        model.cond_stage_model.to(
            DEVICE
        )
    )

    sampler = DDIMSampler(
        model
    )

    parameter_size = (
        get_parameter_size(
            model
        )
    )

    print("CRSDiff loaded")
    print(
        "Parameter size:",
        parameter_size
    )
    print(
        "Device info:",
        get_device_info()
    )
    print()

    return (
        model,
        sampler,
        parameter_size
    )


# ===============================
# BUILD ZERO CONTROL
# ===============================

def build_controls(
    num_samples=1
):

    zero_map = (
        np.zeros(
            (H, W, 3)
        )
        .astype(
            np.uint8
        )
    )

    detected_maps_list = [
        zero_map,
        zero_map,
        zero_map,
        zero_map,
        zero_map,
        zero_map
    ]

    detected_maps = (
        np.concatenate(
            detected_maps_list,
            axis=2
        )
    )

    content_emb = np.zeros(
        (768),
        dtype=np.float16
    )

    metadata_emb = np.zeros(
        (7),
        dtype=np.float16
    )

    global_maps = np.concatenate(
        (
            content_emb,
            content_emb
        ),
        axis=0
    )

    local_control = (
        torch.from_numpy(
            detected_maps
        )
        .float()
        .to(
            DEVICE
        )
        / 255
    )

    local_control = torch.stack(
        [local_control] * num_samples,
        dim=0
    )

    local_control = einops.rearrange(
        local_control,
        "b h w c -> b c h w"
    )

    global_control = (
        torch.from_numpy(
            global_maps
        )
        .float()
        .to(
            DEVICE
        )
    )

    global_control = torch.stack(
        [global_control] * num_samples,
        dim=0
    )

    metadata_control = (
        torch.from_numpy(
            metadata_emb
        )
        .float()
        .to(
            DEVICE
        )
    )

    metadata_control = (
        metadata_control.unsqueeze(0)
    )

    metadata_control = (
        metadata_control.repeat(
            num_samples,
            1
        )
    )

    return (
        local_control,
        global_control,
        metadata_control
    )


# ===============================
# GENERATE IMAGE
# ===============================

def generate_image(
    model,
    sampler,
    prompt,
    seed
):

    # Reproducibility only; CRSDiff model inputs/conditioning stay unchanged.
    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

    num_samples = 1

    (
        local_control,
        global_control,
        metadata_control
    ) = build_controls(
        num_samples
    )

    uc_local_control = (
        local_control
    )

    uc_global_control = (
        torch.zeros_like(
            global_control
        )
    )

    cond = {
        "local_control": [
            local_control
        ],
        "c_crossattn": [
            model.get_learned_conditioning(
                [
                    prompt
                    + ", "
                    + A_PROMPT
                ]
            )
        ],
        "global_control": [
            global_control
        ]
    }

    un_cond = {
        "local_control": [
            uc_local_control
        ],
        "c_crossattn": [
            model.get_learned_conditioning(
                [
                    NEG_PROMPT
                ]
            )
        ],
        "global_control": [
            uc_global_control
        ]
    }

    shape = (
        4,
        H // 8,
        W // 8
    )

    model.control_scales = (
        [CONTROL_STRENGTH] * 13
    )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    start_time = (
        time.perf_counter()
    )

    with torch.no_grad():

        samples, _ = sampler.sample(
            DDIM_STEPS,
            num_samples,
            shape,
            metadata_control,
            conditioning=cond,
            verbose=False,
            eta=0.2,
            unconditional_guidance_scale=GUIDANCE,
            unconditional_conditioning=un_cond,
            global_strength=1
        )

        x_samples = (
            model.decode_first_stage(
                samples
            )
        )

        x_samples = (
            einops.rearrange(
                x_samples,
                "b c h w -> b h w c"
            )
            * 127.5
            + 127.5
        ).cpu().numpy().clip(
            0,
            255
        ).astype(
            np.uint8
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    inference_time = (
        time.perf_counter()
        - start_time
    )

    return (
        Image.fromarray(
            x_samples[0]
        ),
        inference_time
    )


# ===============================
# GENERATE DATASET
# ===============================

def generate_dataset(
    model,
    sampler,
    metadata,
    dataset_name,
    output_dir,
    parameter_size
):

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    existing = (
        count_generated_images(
            metadata,
            output_dir
        )
    )

    if existing >= NUM_IMAGES:

        print(
            f"{dataset_name}: "
            f"generation already done "
            f"({existing}/{NUM_IMAGES})."
        )

        RUN_INFO[
            dataset_name
        ] = {
            "version": MODEL_VERSION,
            "checkpoint": CRSDIFF_CKPT,
            "generation date": (
                datetime.now().strftime(
                    "%Y-%m-%d"
                )
            ),
            "inference time": (
                "N/A (0 newly generated)"
            ),
            "parameter size": (
                parameter_size
            ),
            "output size": (
                f"{W}x{H}"
            ),
            "seed": (
                f"{BASE_SEED}-"
                f"{BASE_SEED + NUM_IMAGES - 1}"
            ),
            "device info": (
                get_device_info()
            )
        }

        return

    print(
        f"Generating "
        f"{dataset_name} images..."
    )

    print(
        f"Existing generated images: "
        f"{existing}/{NUM_IMAGES}"
    )

    inference_times = []

    for i, row in tqdm(
        metadata.iloc[
            :NUM_IMAGES
        ].iterrows(),
        total=NUM_IMAGES,
        desc=dataset_name
    ):

        caption = str(
            row[
                "caption"
            ]
        )

        # Keep exactly the same filename interface as
        # Text2Earth / other T2I benchmark scripts.
        name = str(
            row[
                "image_filename"
            ]
        )

        save_path = os.path.join(
            output_dir,
            name
        )

        if os.path.exists(
            save_path
        ):
            continue

        parent = os.path.dirname(
            save_path
        )

        if parent:
            os.makedirs(
                parent,
                exist_ok=True
            )

        seed = (
            BASE_SEED
            + int(i)
        )

        img, inference_time = (
            generate_image(
                model,
                sampler,
                caption,
                seed
            )
        )

        img.save(
            save_path
        )

        inference_times.append(
            inference_time
        )

    final_count = (
        count_generated_images(
            metadata,
            output_dir
        )
    )

    if final_count != NUM_IMAGES:
        raise RuntimeError(
            f"{dataset_name}: generation "
            f"incomplete. Expected "
            f"{NUM_IMAGES}, found "
            f"{final_count}."
        )

    if inference_times:
        avg_time = (
            sum(
                inference_times
            )
            / len(
                inference_times
            )
        )

        inference_time_text = (
            f"{avg_time:.4f} s/image "
            f"({len(inference_times)} "
            f"newly generated)"
        )
    else:
        inference_time_text = (
            "N/A (0 newly generated)"
        )

    RUN_INFO[
        dataset_name
    ] = {
        "version": MODEL_VERSION,
        "checkpoint": CRSDIFF_CKPT,
        "generation date": (
            datetime.now().strftime(
                "%Y-%m-%d"
            )
        ),
        "inference time": (
            inference_time_text
        ),
        "parameter size": (
            parameter_size
        ),
        "output size": (
            f"{W}x{H}"
        ),
        "seed": (
            f"{BASE_SEED}-"
            f"{BASE_SEED + NUM_IMAGES - 1}"
        ),
        "device info": (
            get_device_info()
        )
    }

    print(
        f"{dataset_name} generation "
        f"finished. "
        f"Saved images: {final_count}"
    )


# ===============================
# RUN DATASET
# ===============================

def run_dataset(
    model,
    sampler,
    parameter_size,
    name,
    metadata_path,
    real_dir
):

    metadata = (
        load_metadata(
            metadata_path
        )
    )

    metadata = (
        prepare_metadata(
            metadata,
            name
        )
    )

    validate_real_images(
        metadata,
        real_dir,
        name
    )

    gen_dir = os.path.join(
        OUTPUT_ROOT,
        name + "_generated"
    )

    generate_dataset(
        model,
        sampler,
        metadata,
        name,
        gen_dir,
        parameter_size
    )

    # Keep the T2I metrics interface unchanged.
    metrics = ImageMetrics(
        device=DEVICE
    )

    results = metrics.compute(
        real_dir=real_dir,
        gen_dir=gen_dir,
        metadata_df=metadata.iloc[
            :NUM_IMAGES
        ],
        dataset_name=name
    )

    print(
        "\n",
        name,
        "RESULTS"
    )

    for k, v in results.items():
        print(
            k,
            v
        )

    return results


# ===============================
# SAVE INFO
# ===============================

def save_generation_info():

    info_df = pd.DataFrame(
        [
            RUN_INFO[
                "ChatEarthNet"
            ],
            RUN_INFO[
                "BigEarthNet.txt"
            ]
        ],
        index=[
            "ChatEarthNet",
            "BigEarthNet.txt"
        ],
        columns=[
            "version",
            "checkpoint",
            "generation date",
            "inference time",
            "parameter size",
            "output size",
            "seed",
            "device info"
        ]
    )

    info_path = os.path.join(
        OUTPUT_ROOT,
        "crsdiff_generation_info.csv"
    )

    info_df.to_csv(
        info_path
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "GENERATION INFO"
    )

    print(
        "=" * 70
    )

    print(
        info_df.to_string()
    )

    print(
        "\nGeneration info saved:",
        info_path
    )


# ===============================
# MAIN
# ===============================

def main():

    os.makedirs(
        OUTPUT_ROOT,
        exist_ok=True
    )

    (
        model,
        sampler,
        parameter_size
    ) = load_model()

    chatearth = run_dataset(
        model,
        sampler,
        parameter_size,
        "ChatEarthNet",
        CHATEARTH_METADATA,
        CHATEARTH_IMAGES_DIR
    )

    bigearthnet = run_dataset(
        model,
        sampler,
        parameter_size,
        "BigEarthNet.txt",
        BIGEARTHNET_METADATA,
        BIGEARTHNET_IMAGES_DIR
    )

    df = pd.DataFrame(
        [
            chatearth,
            bigearthnet
        ],
        index=[
            "ChatEarthNet",
            "BigEarthNet.txt"
        ]
    )

    save_path = os.path.join(
        OUTPUT_ROOT,
        "crsdiff_metrics_summary.csv"
    )

    df.to_csv(
        save_path
    )

    print(
        "\nMetrics saved:",
        save_path
    )

    save_generation_info()


if __name__ == "__main__":
    main()
