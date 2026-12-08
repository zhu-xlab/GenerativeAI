import os
import sys
import time
from datetime import datetime

import torch
import pandas as pd
from tqdm import tqdm

from diffusers import (
    StableDiffusionPipeline,
    EulerDiscreteScheduler,
)

# metrics
sys.path.append("./DiffusionSat-main")
from metrics_utils import ImageMetrics


# ============================================================
# PATH CONFIG
# ============================================================

# Text2Earth local model directory on the server.
# Change this line when the local model is stored elsewhere.
MODEL_BASE_PATH = "./Text2Earth"

MODEL_ID = "lcybuaa/Text2Earth"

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
    "Text2Earth_results_1000"
)


# ============================================================
# SETTINGS
# ============================================================

NUM_IMAGES = 1000

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# Keep the original Text2Earth notebook setting.
DTYPE = torch.float32

HEIGHT = 256
WIDTH = 256

NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 3.5

BASE_SEED = 0

MODEL_VERSION = "Text2Earth"

RUN_INFO = {}


# ============================================================
# HELPERS
# ============================================================

def load_metadata(
    csv_path,
    dataset_name,
):
    if not os.path.isfile(
        csv_path
    ):
        raise FileNotFoundError(
            f"{dataset_name}: metadata not found: "
            f"{csv_path}"
        )

    df = pd.read_csv(
        csv_path
    )

    required_columns = [
        "image_filename",
        "category",
        "caption",
    ]

    missing = [
        c
        for c in required_columns
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name}: metadata missing columns: "
            f"{missing}"
        )

    if len(
        df
    ) < NUM_IMAGES:
        raise ValueError(
            f"{dataset_name}: metadata has only "
            f"{len(df)} rows, but "
            f"NUM_IMAGES={NUM_IMAGES}"
        )

    df = (
        df.iloc[
            :NUM_IMAGES
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    if df[
        "image_filename"
    ].isna().any():
        raise ValueError(
            f"{dataset_name}: image_filename "
            f"contains NaN"
        )

    if df[
        "caption"
    ].isna().any():
        raise ValueError(
            f"{dataset_name}: caption contains NaN"
        )

    if df[
        "image_filename"
    ].duplicated().any():
        duplicated = (
            df.loc[
                df[
                    "image_filename"
                ].duplicated(
                    keep=False
                ),
                "image_filename",
            ]
            .astype(
                str
            )
            .tolist()[
                :20
            ]
        )

        raise ValueError(
            f"{dataset_name}: duplicated "
            f"image_filename values: "
            f"{duplicated}"
        )

    return df


def validate_real_images(
    metadata_df,
    real_dir,
    dataset_name,
):
    if not os.path.isdir(
        real_dir
    ):
        raise FileNotFoundError(
            f"{dataset_name}: real image "
            f"directory not found: "
            f"{real_dir}"
        )

    missing = []

    for filename in metadata_df[
        "image_filename"
    ].astype(
        str
    ):
        path = os.path.join(
            real_dir,
            filename,
        )

        if not os.path.isfile(
            path
        ):
            missing.append(
                filename
            )

    if missing:
        raise FileNotFoundError(
            f"{dataset_name}: "
            f"{len(missing)} referenced real "
            f"images are missing. "
            f"First examples: "
            f"{missing[:10]}"
        )


def expected_output_path(
    output_dir,
    image_filename,
):
    # IMPORTANT:
    # Keep the original Text2Earth notebook output behavior:
    # generated filename is exactly metadata["image_filename"].
    return os.path.join(
        output_dir,
        str(
            image_filename
        ),
    )


def count_expected_generated_images(
    metadata_df,
    output_dir,
):
    count = 0

    for filename in metadata_df[
        "image_filename"
    ].astype(
        str
    ):
        save_path = (
            expected_output_path(
                output_dir,
                filename,
            )
        )

        if os.path.isfile(
            save_path
        ):
            count += 1

    return count


def get_parameter_size(
    pipe,
):
    # Text2Earth uses a diffusion denoising backbone.
    # Prefer UNet parameter count when available.
    if (
        hasattr(
            pipe,
            "unet",
        )
        and pipe.unet
        is not None
    ):
        count = sum(
            p.numel()
            for p in pipe.unet.parameters()
        )

    elif (
        hasattr(
            pipe,
            "transformer",
        )
        and pipe.transformer
        is not None
    ):
        count = sum(
            p.numel()
            for p
            in pipe.transformer.parameters()
        )

    else:
        count = 0
        seen = set()

        for component in (
            pipe.components.values()
        ):
            if isinstance(
                component,
                torch.nn.Module,
            ):
                for p in (
                    component.parameters()
                ):
                    if id(
                        p
                    ) not in seen:
                        seen.add(
                            id(
                                p
                            )
                        )
                        count += (
                            p.numel()
                        )

    if count >= 1_000_000_000:
        return (
            f"{count / 1_000_000_000:.3f}B"
        )

    if count >= 1_000_000:
        return (
            f"{count / 1_000_000:.3f}M"
        )

    return str(
        count
    )


def get_device_info():
    if DEVICE == "cuda":
        gpu_name = (
            torch.cuda.get_device_name(
                0
            )
        )

        try:
            capability = (
                torch.cuda.get_device_capability(
                    0
                )
            )

            capability_text = (
                f"{capability[0]}."
                f"{capability[1]}"
            )

        except Exception:
            capability_text = (
                "unknown"
            )

        return (
            f"device={DEVICE}; "
            f"gpu={gpu_name}; "
            f"dtype={DTYPE}; "
            f"cuda={torch.version.cuda}; "
            f"cuda_capability="
            f"{capability_text}"
        )

    return (
        f"device={DEVICE}; "
        f"dtype={DTYPE}"
    )


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():
    import diffusers

    print(
        "=" * 70
    )

    print(
        "diffusers path:",
        diffusers.__file__,
    )

    if "/DiffusionSat-main/src/diffusers/" in str(diffusers.__file__):
        raise RuntimeError(
            "This script is running with DiffusionSat's bundled old diffusers. "
            "Do not run Text2Earth in the diffusionsat conda environment. "
            "Activate a normal/newer diffusers environment, for example a FLUX "
            "environment, then run this script again."
        )

    print(
        "Loading Text2Earth model..."
    )

    print(
        "Model ID:",
        MODEL_ID,
    )

    print(
        "Model path:",
        MODEL_BASE_PATH,
    )

    print(
        "Device:",
        DEVICE,
    )

    print(
        "dtype:",
        DTYPE,
    )

    print(
        "=" * 70
    )

    scheduler = (
        EulerDiscreteScheduler
        .from_pretrained(
            MODEL_BASE_PATH,
            subfolder="scheduler",
        )
    )

    # Official Text2Earth "Loading Usage 1":
    # use standard diffusers StableDiffusionPipeline and load
    # Text2Earth's custom pipeline implementation from the model folder.
    # This avoids requiring Text2EarthDiffusionPipeline to be exported
    # by the currently installed diffusers package.
    pipe = (
        StableDiffusionPipeline
        .from_pretrained(
            MODEL_BASE_PATH,
            torch_dtype=DTYPE,
            scheduler=scheduler,
            custom_pipeline="pipeline_text2earth_diffusion",
            safety_checker=None,
        )
    )

    pipe = pipe.to(
        DEVICE
    )

    print(
        "Model loaded."
    )

    parameter_size = (
        get_parameter_size(
            pipe
        )
    )

    print(
        "Parameter size:",
        parameter_size,
    )

    print(
        "Device info:",
        get_device_info(),
    )

    print()

    return (
        pipe,
        parameter_size,
    )


# ============================================================
# GENERATE ONE IMAGE
# ============================================================

def generate_one_image(
    pipe,
    caption,
    seed,
):
    # Keep the original Text2Earth pipeline call unchanged.
    # Only add deterministic PyTorch seeding for reproducibility.
    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    start_time = (
        time.perf_counter()
    )

    with torch.inference_mode():
        image = pipe(
            caption,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
        ).images[
            0
        ]

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    inference_time = (
        time.perf_counter()
        - start_time
    )

    return (
        image,
        inference_time,
    )


# ============================================================
# GENERATE DATASET
# ============================================================

def generate_images(
    pipe,
    metadata_df,
    dataset_name,
    output_dir,
    parameter_size,
):
    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    existing = (
        count_expected_generated_images(
            metadata_df,
            output_dir,
        )
    )

    print(
        f"{dataset_name}: "
        f"{existing}/{NUM_IMAGES} "
        f"expected images already exist."
    )

    inference_times = []

    if existing >= NUM_IMAGES:
        print(
            f"{dataset_name}: "
            f"generation already complete, "
            f"skip."
        )

        RUN_INFO[
            dataset_name
        ] = {
            "version": MODEL_VERSION,
            "checkpoint": MODEL_ID,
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
                f"{WIDTH}x{HEIGHT}"
            ),
            "seed": (
                f"{BASE_SEED}-"
                f"{BASE_SEED + NUM_IMAGES - 1}"
            ),
            "device info": (
                get_device_info()
            ),
        }

        return

    print(
        f"Generating "
        f"{dataset_name} images..."
    )

    for i, row in tqdm(
        metadata_df.iterrows(),
        total=len(
            metadata_df
        ),
        desc=dataset_name,
    ):
        caption = str(
            row[
                "caption"
            ]
        ).strip()

        image_filename = str(
            row[
                "image_filename"
            ]
        )

        save_path = (
            expected_output_path(
                output_dir,
                image_filename,
            )
        )

        if os.path.isfile(
            save_path
        ):
            continue

        # Preserve nested relative paths if metadata contains them.
        parent = os.path.dirname(
            save_path
        )

        if parent:
            os.makedirs(
                parent,
                exist_ok=True,
            )

        seed = (
            BASE_SEED
            + int(
                i
            )
        )

        image, inference_time = (
            generate_one_image(
                pipe=pipe,
                caption=caption,
                seed=seed,
            )
        )

        inference_times.append(
            inference_time
        )

        image.save(
            save_path
        )

    final_count = (
        count_expected_generated_images(
            metadata_df,
            output_dir,
        )
    )

    if inference_times:
        avg_inference_time = (
            sum(
                inference_times
            )
            / len(
                inference_times
            )
        )

        inference_time_text = (
            f"{avg_inference_time:.4f} "
            f"s/image"
        )

    else:
        inference_time_text = (
            "N/A (0 newly generated)"
        )

    RUN_INFO[
        dataset_name
    ] = {
        "version": MODEL_VERSION,
        "checkpoint": MODEL_ID,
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
            f"{WIDTH}x{HEIGHT}"
        ),
        "seed": (
            f"{BASE_SEED}-"
            f"{BASE_SEED + NUM_IMAGES - 1}"
        ),
        "device info": (
            get_device_info()
        ),
    }

    print(
        f"{dataset_name} generation "
        f"finished. "
        f"Expected generated images: "
        f"{final_count}/{NUM_IMAGES}"
    )

    if final_count != NUM_IMAGES:
        raise RuntimeError(
            f"{dataset_name}: generation "
            f"incomplete. Expected "
            f"{NUM_IMAGES}, found "
            f"{final_count}."
        )


# ============================================================
# RUN DATASET
# ============================================================

def run_dataset(
    pipe,
    parameter_size,
    dataset_name,
    metadata_path,
    real_dir,
):
    print()

    print(
        "=" * 70
    )

    print(
        f"RUNNING DATASET: "
        f"{dataset_name}"
    )

    print(
        "=" * 70
    )

    metadata_df = (
        load_metadata(
            metadata_path,
            dataset_name,
        )
    )

    validate_real_images(
        metadata_df,
        real_dir,
        dataset_name,
    )

    # IMPORTANT:
    # Keep the original notebook folder naming rule:
    # dataset_name + "_generated"
    gen_dir = os.path.join(
        OUTPUT_ROOT,
        dataset_name
        + "_generated",
    )

    generate_images(
        pipe=pipe,
        metadata_df=metadata_df,
        dataset_name=dataset_name,
        output_dir=gen_dir,
        parameter_size=parameter_size,
    )

    metrics = (
        ImageMetrics(
            device="cpu"
        )
    )

    results = (
        metrics.compute(
            real_dir=real_dir,
            gen_dir=gen_dir,
            metadata_df=metadata_df,
            dataset_name=dataset_name,
        )
    )

    print()

    print(
        f"====== "
        f"{dataset_name} "
        f"RESULTS ======"
    )

    for key, value in (
        results.items()
    ):
        if isinstance(
            value,
            (
                int,
                float,
            ),
        ):
            print(
                f"{key}: "
                f"{value:.4f}"
            )
        else:
            print(
                f"{key}: "
                f"{value}"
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

    pipe, parameter_size = (
        load_model()
    )

    chatearth_results = (
        run_dataset(
            pipe=pipe,
            parameter_size=parameter_size,
            dataset_name="ChatEarthNet",
            metadata_path=CHATEARTH_METADATA,
            real_dir=CHATEARTH_IMAGES_DIR,
        )
    )

    bigearthnet_results = (
        run_dataset(
            pipe=pipe,
            parameter_size=parameter_size,
            dataset_name="BigEarthNet.txt",
            metadata_path=BIGEARTHNET_METADATA,
            real_dir=BIGEARTHNET_IMAGES_DIR,
        )
    )

    # --------------------------------------------------------
    # Keep the original metrics summary output style.
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(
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
        "metrics_summary.csv",
    )

    metrics_df.to_csv(
        metrics_save_path
    )

    print()

    print(
        "Metrics saved:",
        metrics_save_path,
    )

    # --------------------------------------------------------
    # Additional generation/model information output.
    # --------------------------------------------------------

    run_info_df = pd.DataFrame(
        [
            RUN_INFO[
                "ChatEarthNet"
            ],
            RUN_INFO[
                "BigEarthNet.txt"
            ],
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
        "text2earth_generation_info.csv",
    )

    run_info_df.to_csv(
        run_info_path
    )

    print()

    print(
        "=" * 70
    )

    print(
        "GENERATION INFO"
    )

    print(
        "=" * 70
    )

    print(
        run_info_df.to_string()
    )

    print()

    print(
        "Generation info saved:",
        run_info_path,
    )


if __name__ == "__main__":
    main()
