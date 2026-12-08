import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm

from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    UniPCMultistepScheduler,
)

from metrics_utils import ImageMetrics


# ===============================
# DATASETS
# ===============================

DATASETS = {

    "dataset_osm_1000":
    "./EarthSynth-main/dataset_osm_1000",

    "dataset_earthsynth_1000":
    "./EarthSynth-main/dataset_earthsynth_1000"

}

OUTPUT_ROOT = "./EarthSynth-main/earthsynth_results_1000"


# ===============================
# MODEL PATH
# ===============================

CONTROLNET_MODEL = "./EarthSynth-main/EarthSynth/controlnet"


# ===============================
# SETTINGS
# ===============================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16

NUM_IMAGES = 1000

STEPS = 50
GUIDANCE_SCALE = 7.5
HEIGHT = 512
WIDTH = 512

BASE_SEED = 0

MODEL_VERSION = "EarthSynth"
RUN_INFO = {}


# ===============================
# CLASS NAMES
# ===============================

CLASS_NAMES = [
    "background", "bare land", "grass", "pavement", "road", "tree", "water",
    "agriculture land", "building", "forest land", "barren land", "urban land",
    "large vehicle", "swimming pool", "helicopter", "bridge",
    "plane", "ship", "soccer ball field", "basketball court",
    "ground track field", "small vehicle", "baseball diamond",
    "tennis court", "roundabout", "storage tank", "harbor",
    "container crane", "airport", "helipad", "chimney",
    "expressway service area", "expressway toll station", "dam",
    "golf field", "overpass", "stadium", "train station",
    "vehicle", "windmill", "A220", "A321", "A330", "A350", "ARJ21",
    "Boeing737", "Boeing747", "Boeing777", "Boeing787",
    "bus", "C919", "cargo truck", "dry cargo ship", "dump truck",
    "engineering ship", "excavator", "fishing boat",
    "intersection", "liquid cargo ship", "motorboat", "passenger ship",
    "tractor", "trailer", "truck tractor", "tugboat",
    "van", "warship"
]


# ===============================
# HELPERS
# ===============================

def list_images(folder):
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    valid_files = []

    for f in os.listdir(folder):
        if f.startswith("."):
            continue
        if f.startswith("._"):
            continue
        if Path(f).suffix.lower() not in exts:
            continue
        valid_files.append(f)

    return sorted(valid_files)


def build_stem_index(folder):
    files = list_images(folder)

    index = {}

    for f in files:
        stem = Path(f).stem
        if stem.startswith(".") or stem.startswith("._"):
            continue
        index[stem] = f

    return index


def get_dataset_indices(dataset_path):
    mask_dir = os.path.join(dataset_path, "mask_index")
    real_dir = os.path.join(dataset_path, "satellite")

    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(
            f"mask_index folder not found: {mask_dir}"
        )

    if not os.path.isdir(real_dir):
        raise FileNotFoundError(
            f"satellite folder not found: {real_dir}"
        )

    mask_index = build_stem_index(mask_dir)
    real_index = build_stem_index(real_dir)

    common_stems = sorted(
        set(mask_index.keys()) & set(real_index.keys())
    )

    if len(common_stems) < NUM_IMAGES:
        raise RuntimeError(
            f"Dataset {dataset_path} has only {len(common_stems)} matched "
            f"mask_index/satellite pairs; {NUM_IMAGES} are required."
        )

    common_stems = common_stems[:NUM_IMAGES]

    return mask_dir, real_dir, mask_index, real_index, common_stems


def count_expected_generated_images(output_dir, common_stems):
    count = 0

    for stem in common_stems:
        save_path = os.path.join(output_dir, stem + ".png")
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
    if hasattr(pipe, "controlnet") and pipe.controlnet is not None:
        count = sum(p.numel() for p in pipe.controlnet.parameters())
        return format_parameter_count(count)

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


# ===============================
# MASK → TEXT PROMPT
# ===============================

def mask_to_prompt(mask_path):

    mask = np.array(Image.open(mask_path))

    if mask.ndim == 3:
        mask = mask[..., 0]

    labels = np.unique(mask)

    classes = []

    for l in labels:

        l = int(l)

        if l == 0:
            continue

        if l < len(CLASS_NAMES):
            classes.append(CLASS_NAMES[l])

    if len(classes) == 0:
        text = "background"
    else:
        classes = list(dict.fromkeys(classes))
        text = ", ".join(classes)

    prompt = f"A satellite image containing {text}"

    return prompt


# ===============================
# LOAD MODEL
# ===============================

def load_model():

    print("=" * 70)
    print("Loading EarthSynth model...")
    print("ControlNet:", CONTROLNET_MODEL)
    print("Device:", DEVICE)
    print("dtype:", DTYPE)
    print("=" * 70)

    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET_MODEL,
        torch_dtype=DTYPE
    )

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=DTYPE
    )

    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config
    )

    pipe.enable_model_cpu_offload()
    pipe.to(DEVICE)

    parameter_size = get_parameter_size(pipe)

    print("EarthSynth loaded")
    print("Pipeline:", pipe.__class__.__name__)
    print("Parameter size:", parameter_size)
    print("Device info:", get_device_info())
    print()

    return pipe, parameter_size


# ===============================
# GENERATE IMAGE
# ===============================

def generate_image(pipe, mask_path, prompt, seed):

    mask = Image.open(mask_path).convert("RGB")

    if DEVICE == "cuda":
        generator = torch.Generator(device=DEVICE).manual_seed(seed)
        torch.cuda.synchronize()
    else:
        generator = torch.Generator(device="cpu").manual_seed(seed)

    start_time = time.perf_counter()

    image = pipe(
        prompt,
        image=mask,
        generator=generator,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE_SCALE,
        height=HEIGHT,
        width=WIDTH,
    ).images[0]

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    return image, elapsed


# ===============================
# GENERATE DATASET
# ===============================

def generate_dataset(pipe, dataset_name, dataset_path, output_dir, parameter_size):

    os.makedirs(output_dir, exist_ok=True)

    mask_dir, real_dir, mask_index, real_index, common_stems = get_dataset_indices(dataset_path)

    existing = count_expected_generated_images(output_dir, common_stems)

    if existing >= NUM_IMAGES:
        print(f"{dataset_name}: generation already done ({existing}/{NUM_IMAGES})")

        RUN_INFO[dataset_name] = {
            "version": MODEL_VERSION,
            "checkpoint": CONTROLNET_MODEL,
            "generation date": datetime.now().strftime("%Y-%m-%d"),
            "inference time": "N/A (0 newly generated)",
            "parameter size": parameter_size,
            "output size": f"{WIDTH}x{HEIGHT}",
            "seed": f"{BASE_SEED}-{BASE_SEED + NUM_IMAGES - 1}",
            "device info": get_device_info(),
        }

        return mask_dir, real_dir

    print(f"{dataset_name}: generating images...")
    print(f"{dataset_name}: matched samples = {len(common_stems)}")
    print(f"{dataset_name}: existing generated images = {existing}/{NUM_IMAGES}")

    inference_times = []

    for i, stem in enumerate(tqdm(common_stems, desc=dataset_name)):

        save_path = os.path.join(output_dir, stem + ".png")

        if os.path.exists(save_path):
            continue

        mask_path = os.path.join(mask_dir, mask_index[stem])

        prompt = mask_to_prompt(mask_path)

        img, elapsed = generate_image(
            pipe,
            mask_path,
            prompt,
            seed=BASE_SEED + i
        )

        img.save(save_path)

        inference_times.append(elapsed)

    final_count = count_expected_generated_images(output_dir, common_stems)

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
        "checkpoint": CONTROLNET_MODEL,
        "generation date": datetime.now().strftime("%Y-%m-%d"),
        "inference time": inference_time_text,
        "parameter size": parameter_size,
        "output size": f"{WIDTH}x{HEIGHT}",
        "seed": f"{BASE_SEED}-{BASE_SEED + NUM_IMAGES - 1}",
        "device info": get_device_info(),
    }

    print(f"{dataset_name} generation finished. Saved images: {final_count}")

    return mask_dir, real_dir


# ===============================
# RUN DATASET
# ===============================

def run_dataset(pipe, parameter_size, name, dataset_path):

    gen_dir = os.path.join(OUTPUT_ROOT, name+"_generated")

    mask_dir, real_dir = generate_dataset(
        pipe,
        name,
        dataset_path,
        gen_dir,
        parameter_size
    )

    metrics = ImageMetrics()

    results = metrics.compute(
        real_dir=real_dir,
        gen_dir=gen_dir,
        mask_dir=mask_dir,
        dataset_name=name
    )

    print("\n", name, "RESULTS")

    for k, v in results.items():
        print(k, v)

    return results


# ===============================
# SAVE INFO
# ===============================

def save_generation_info():
    rows = []

    for dataset_name in DATASETS.keys():
        if dataset_name in RUN_INFO:
            rows.append({
                "dataset": dataset_name,
                **RUN_INFO[dataset_name]
            })

    info_df = pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "version",
            "checkpoint",
            "generation date",
            "inference time",
            "parameter size",
            "output size",
            "seed",
            "device info",
        ]
    )

    info_path = os.path.join(
        OUTPUT_ROOT,
        "earthsynth_generation_info.csv"
    )

    info_df.to_csv(info_path, index=False)

    print("\n" + "=" * 70)
    print("GENERATION INFO")
    print("=" * 70)
    print(info_df.to_string(index=False))
    print("\nGeneration info saved:", info_path)


# ===============================
# MAIN
# ===============================

def main():

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    pipe, parameter_size = load_model()

    results_all = {}

    for name, path in DATASETS.items():

        res = run_dataset(
            pipe,
            parameter_size,
            name,
            path
        )

        results_all[name] = res

    df = pd.DataFrame(results_all).T

    save_path = os.path.join(
        OUTPUT_ROOT,
        "earthsynth_metrics_summary.csv"
    )

    df.to_csv(save_path)

    print("\nMetrics saved:", save_path)

    save_generation_info()


if __name__ == "__main__":
    main()
