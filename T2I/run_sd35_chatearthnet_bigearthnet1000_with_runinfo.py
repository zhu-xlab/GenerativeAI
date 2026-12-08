import os
import time
from datetime import datetime
import torch
import pandas as pd
from tqdm import tqdm
from diffusers import StableDiffusion3Pipeline
from metrics_utils import ImageMetrics

# ============================================================
# PATH CONFIG
# ============================================================

CHATEARTH_METADATA = "./T2I/chatearthnettest/metadata.csv"
CHATEARTH_IMAGES_DIR = "./T2I/chatearthnettest/images"

BIGEARTHNET_METADATA = "./T2I/bigearthnettxttest/metadata.csv"
BIGEARTHNET_IMAGES_DIR = "./T2I/bigearthnettxttest/images"

OUTPUT_ROOT = "./SD35_results_1000"

# ============================================================
# MODEL / GENERATION CONFIG
# ============================================================

MODEL_ID = "stabilityai/stable-diffusion-3.5-large"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

NUM_IMAGES = 1000
HEIGHT = 512
WIDTH = 512
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 3.5

# Same deterministic protocol for both datasets.
BASE_SEED = 0

# Added: run metadata output.
RUN_INFO = {}

MODEL_VERSION = 'Stable Diffusion 3.5 Large'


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

print("=" * 70)
print("Loading Stable Diffusion 3.5 Large...")
print("Model:", MODEL_ID)
print("Device:", DEVICE)
print("dtype:", DTYPE)
print("=" * 70)

pipe = StableDiffusion3Pipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
)

pipe = pipe.to(DEVICE)

# Useful for long sequential generation runs.
if DEVICE == "cuda":
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass

print("Model loaded.")
print()

PARAMETER_SIZE = get_parameter_size(pipe)
print("Parameter size:", PARAMETER_SIZE)
print()


# ============================================================
# GENERATION
# ============================================================

def generate_images(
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
            "checkpoint": MODEL_ID,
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

        # Resume safely by exact expected filename.
        if os.path.isfile(save_path):
            continue

        seed = BASE_SEED + int(idx)

        generator = torch.Generator(
            device=DEVICE
        ).manual_seed(
            seed
        )

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        inference_start = time.perf_counter()

        with torch.inference_mode():
            image = pipe(
                prompt=caption,
                height=HEIGHT,
                width=WIDTH,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=generator,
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
        "checkpoint": MODEL_ID,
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
        metadata_df,
        dataset_name,
        gen_dir,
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

    chatearth_results = run_dataset(
        dataset_name="ChatEarthNet",
        metadata_path=CHATEARTH_METADATA,
        real_dir=CHATEARTH_IMAGES_DIR,
    )

    bigearthnet_results = run_dataset(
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
        "sd35_metrics_summary_chatearthnet_bigearthnet.csv",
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
        'sd35_generation_info.csv',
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
