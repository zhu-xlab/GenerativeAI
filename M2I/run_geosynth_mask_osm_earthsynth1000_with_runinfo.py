import os
import time
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm

from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler,
    EulerDiscreteScheduler
)

from metrics_utils import ImageMetrics


# ===============================
# DATASETS
# ===============================

DATASETS = {

    "dataset_osm_1000":
    "./EarthSynth-main/dataset_osm_1000",

    "dataset_earthsynth_1000":
    "./EarthSynth-main/dataset_earthsynth_1000",

}

OUTPUT_ROOT = "./EarthSynth-main/geosynth_results_mask_1000"


# ===============================
# MODEL PATH
# ===============================

# Keep the original GeoSynth model setting.
GEOSYNTH_CONTROLNET = "./GeoSynth-OSM"

# GeoSynth-OSM is ControlNet and uses the same SD2.1 base.
BASE_MODEL = "Manojb/stable-diffusion-2-1-base"


# ===============================
# SETTINGS
# ===============================

if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.float16
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE = torch.float32
else:
    DEVICE = "cpu"
    DTYPE = torch.float32

NUM_IMAGES = 1000

# Keep all original generation settings unchanged.
STEPS = 50
GUIDANCE_SCALE = 7.5
CONTROLNET_CONDITIONING_SCALE = 1.0
IMAGE_SIZE = 512

OSM_DIR_NAME = "osm"
MASK_DIR_NAME = "mask_index"
REAL_DIR_NAME = "satellite"

BASE_SEED = 0

MODEL_VERSION = "GeoSynth-OSM"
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
    "van", "warship",
]


# ===============================
# UTILS
# ===============================

def list_images(folder):
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    valid_files = []

    for f in os.listdir(folder):
        # Skip macOS hidden files.
        if f.startswith("."):
            continue

        # Skip AppleDouble files such as ._0.png.
        if f.startswith("._"):
            continue

        # Skip non-image files.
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


def format_parameter_count(count):
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.3f}B"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.3f}M"
    if count >= 1_000:
        return f"{count / 1_000:.3f}K"
    return str(count)


def get_parameter_size(pipe):
    # GeoSynth-specific learned component is the ControlNet.
    count = sum(
        p.numel()
        for p in pipe.controlnet.parameters()
    )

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

    return (
        f"device={DEVICE}; "
        f"dtype={DTYPE}"
    )


# ===============================
# MASK → TEXT PROMPT
# ===============================

def mask_to_prompt(mask_path):
    """
    mask_index is only used to extract classes for the text prompt.
    ControlNet spatial conditioning still comes from the osm image.
    """
    mask = np.array(Image.open(mask_path))

    if mask.ndim == 3:
        return "A high-resolution satellite image"

    labels = np.unique(mask)

    classes = []

    for label in labels:
        label = int(label)

        if label == 0:
            continue

        if 0 <= label < len(CLASS_NAMES):
            classes.append(CLASS_NAMES[label])

    if len(classes) == 0:
        text = "background"
    else:
        classes = list(dict.fromkeys(classes))
        text = ", ".join(classes)

    prompt = (
        f"A high-resolution satellite image containing {text}, "
        f"realistic remote sensing image, overhead view"
    )

    return prompt


# ===============================
# LOAD MODEL
# ===============================

def load_model():

    print("Loading GeoSynth-OSM ControlNet model...")
    print("Device:", DEVICE)
    print("Dtype:", DTYPE)

    controlnet = ControlNetModel.from_pretrained(
        GEOSYNTH_CONTROLNET,
        torch_dtype=DTYPE,
    )

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_MODEL,
        controlnet=controlnet,
        torch_dtype=DTYPE,
        safety_checker=None,
        requires_safety_checker=False,
    )

    # Keep the original scheduler behavior unchanged.
    # pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

    pipe = pipe.to(DEVICE)

    # Keep the original memory settings.
    pipe.enable_attention_slicing()

    if DEVICE == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("xFormers enabled")
        except Exception as e:
            print("xFormers not enabled:", e)

    parameter_size = get_parameter_size(pipe)

    print("GeoSynth-OSM ControlNet loaded")
    print("Pipeline:", pipe.__class__.__name__)
    print("Parameter size:", parameter_size)
    print("Device info:", get_device_info())

    return pipe, parameter_size


# ===============================
# LOAD OSM CONTROL IMAGE
# ===============================

def load_osm_control(osm_path):
    """
    Keep the original GeoSynth input unchanged:
    read the control image from osm/, not mask_index/.
    """
    osm = Image.open(osm_path).convert("RGB")
    osm = osm.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST
    )
    return osm


# ===============================
# GENERATE IMAGE
# ===============================

@torch.inference_mode()
def generate_image(pipe, osm_path, prompt, seed):

    osm_control = load_osm_control(osm_path)

    # Keep the original CPU generator behavior.
    generator = torch.Generator(
        device="cpu"
    ).manual_seed(seed)

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    image = pipe(
        prompt=prompt,
        image=osm_control,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE_SCALE,
        controlnet_conditioning_scale=CONTROLNET_CONDITIONING_SCALE,
        height=IMAGE_SIZE,
        width=IMAGE_SIZE,
        generator=generator,
    ).images[0]

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    inference_time = time.perf_counter() - start_time

    return image, inference_time


# ===============================
# GENERATE DATASET
# ===============================

def generate_dataset(
    pipe,
    dataset_name,
    dataset_path,
    output_dir,
    parameter_size
):

    os.makedirs(output_dir, exist_ok=True)

    osm_dir = os.path.join(dataset_path, OSM_DIR_NAME)
    mask_dir = os.path.join(dataset_path, MASK_DIR_NAME)

    if not os.path.isdir(osm_dir):
        raise FileNotFoundError(
            f"OSM folder not found: {osm_dir}"
        )

    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(
            f"mask_index folder not found: {mask_dir}"
        )

    osm_index = build_stem_index(osm_dir)
    mask_index = build_stem_index(mask_dir)

    common_stems = sorted(
        set(osm_index.keys())
        & set(mask_index.keys())
    )

    if len(common_stems) < NUM_IMAGES:
        raise RuntimeError(
            f"{dataset_name}: only {len(common_stems)} matched "
            f"osm/mask files found, but NUM_IMAGES={NUM_IMAGES}."
        )

    common_stems = common_stems[:NUM_IMAGES]

    print(
        f"Found {len(common_stems)} matched osm/mask files"
    )

    existing = sum(
        os.path.isfile(
            os.path.join(
                output_dir,
                stem + ".png"
            )
        )
        for stem in common_stems
    )

    if existing >= NUM_IMAGES:
        print(
            f"{dataset_name}: Generation already done "
            f"({existing}/{NUM_IMAGES})"
        )

        RUN_INFO[dataset_name] = {
            "version": MODEL_VERSION,
            "checkpoint": (
                f"{GEOSYNTH_CONTROLNET} | base={BASE_MODEL}"
            ),
            "generation date": datetime.now().strftime("%Y-%m-%d"),
            "inference time": "N/A (0 newly generated)",
            "parameter size": parameter_size,
            "output size": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
            "seed": (
                f"{BASE_SEED}-"
                f"{BASE_SEED + NUM_IMAGES - 1}"
            ),
            "device info": get_device_info(),
        }

        return

    print("Generating images...")

    inference_times = []

    for i, stem in enumerate(
        tqdm(
            common_stems,
            desc=dataset_name
        )
    ):

        save_path = os.path.join(
            output_dir,
            stem + ".png"
        )

        if os.path.exists(save_path):
            continue

        osm_path = os.path.join(
            osm_dir,
            osm_index[stem]
        )

        mask_path = os.path.join(
            mask_dir,
            mask_index[stem]
        )

        prompt = mask_to_prompt(mask_path)

        seed = BASE_SEED + i

        img, inference_time = generate_image(
            pipe=pipe,
            osm_path=osm_path,
            prompt=prompt,
            seed=seed,
        )

        img.save(save_path)

        inference_times.append(
            inference_time
        )

    final_count = sum(
        os.path.isfile(
            os.path.join(
                output_dir,
                stem + ".png"
            )
        )
        for stem in common_stems
    )

    if final_count != NUM_IMAGES:
        raise RuntimeError(
            f"{dataset_name}: generation incomplete. "
            f"Expected {NUM_IMAGES}, found {final_count}."
        )

    if inference_times:
        avg_time = (
            sum(inference_times)
            / len(inference_times)
        )

        inference_time_text = (
            f"{avg_time:.4f} s/image "
            f"({len(inference_times)} newly generated)"
        )
    else:
        inference_time_text = (
            "N/A (0 newly generated)"
        )

    RUN_INFO[dataset_name] = {
        "version": MODEL_VERSION,
        "checkpoint": (
            f"{GEOSYNTH_CONTROLNET} | base={BASE_MODEL}"
        ),
        "generation date": datetime.now().strftime("%Y-%m-%d"),
        "inference time": inference_time_text,
        "parameter size": parameter_size,
        "output size": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
        "seed": (
            f"{BASE_SEED}-"
            f"{BASE_SEED + NUM_IMAGES - 1}"
        ),
        "device info": get_device_info(),
    }

    print(
        f"{dataset_name} generation finished. "
        f"Saved images: {final_count}"
    )


# ===============================
# RUN DATASET
# ===============================

def run_dataset(
    pipe,
    parameter_size,
    name,
    dataset_path
):

    mask_dir = os.path.join(
        dataset_path,
        MASK_DIR_NAME
    )

    real_dir = os.path.join(
        dataset_path,
        REAL_DIR_NAME
    )

    # Keep the original GeoSynth output naming unchanged.
    gen_dir = os.path.join(
        OUTPUT_ROOT,
        name + "_geosynth_osm_generated"
    )

    generate_dataset(
        pipe=pipe,
        dataset_name=name,
        dataset_path=dataset_path,
        output_dir=gen_dir,
        parameter_size=parameter_size,
    )

    metrics = ImageMetrics()

    results = metrics.compute(
        real_dir=real_dir,
        gen_dir=gen_dir,
        mask_dir=mask_dir,
        dataset_name=name,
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

        if dataset_name not in RUN_INFO:
            continue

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
        "geosynth_osm_generation_info.csv"
    )

    info_df.to_csv(
        info_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("GENERATION INFO")
    print("=" * 70)
    print(info_df.to_string(index=False))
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

    pipe, parameter_size = load_model()

    results_all = {}

    for name, path in DATASETS.items():

        print("\n===============================")
        print("Running dataset:", name)
        print("Path:", path)
        print("===============================")

        res = run_dataset(
            pipe=pipe,
            parameter_size=parameter_size,
            name=name,
            dataset_path=path,
        )

        results_all[name] = res

    df = pd.DataFrame(
        results_all
    ).T

    save_path = os.path.join(
        OUTPUT_ROOT,
        "geosynth_osm_metrics_summary.csv",
    )

    df.to_csv(save_path)

    print(
        "\nMetrics saved:",
        save_path
    )

    save_generation_info()


if __name__ == "__main__":
    main()
