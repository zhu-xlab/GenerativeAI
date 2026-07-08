import os
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm

from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    UniPCMultistepScheduler
)

from metrics_utils import ImageMetrics


# ===============================
# DATASETS
# ===============================

DATASETS = {

    "dataset_osm_50new":
        "/Volumes/S4T/grsm1/EarthSynth-main/dataset_osm_50new",

    "dataset_earthsynth_50":
        "/Volumes/S4T/grsm1/EarthSynth-main/dataset_earthsynth_50"

}

OUTPUT_ROOT = "/Volumes/S4T/grsm1/ControlEarth_results"


# ===============================
# MODEL PATH
# ===============================

CONTROLNET_PATH = "/Volumes/S4T/grsm1/controlearth"


# ===============================
# SETTINGS
# ===============================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_IMAGES = 50
STEPS = 50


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
    "vehicle", "windmill",'A220','A321','A330','A350','ARJ21',
    'Boeing737','Boeing747','Boeing777','Boeing787',
    'bus','C919','cargo truck','dry cargo ship','dump truck',
    'engineering ship','excavator','fishing boat',
    'intersection','liquid cargo ship','motorboat','passenger ship',
    'tractor','trailer','truck tractor','tugboat','van','warship'
]


# ===============================
# MASK → TEXT PROMPT
# ===============================

def mask_to_prompt(mask_path):

    mask = np.array(Image.open(mask_path))

    labels = np.unique(mask)

    classes = []

    for l in labels:

        if l == 0:
            continue

        if l < len(CLASS_NAMES):
            classes.append(CLASS_NAMES[int(l)])

    if len(classes) == 0:
        text = "background"
    else:
        text = ", ".join(classes)

    prompt = f"A satellite image containing {text}"

    return prompt


# ===============================
# LOAD MODEL
# ===============================

def load_model():

    print("Loading ControlEarth model...")

    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET_PATH,
        torch_dtype=torch.float16
    )

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False
    )

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    pipe.enable_model_cpu_offload()

    print("ControlEarth loaded")

    return pipe


# ===============================
# GENERATE IMAGE
# ===============================

def generate_image(pipe, osm_path, prompt):

    control_image = Image.open(osm_path).convert("RGB")

    image = pipe(
        prompt,
        image=control_image,
        num_inference_steps=STEPS
    ).images[0]

    return image


# ===============================
# GENERATE DATASET
# ===============================

def generate_dataset(pipe, dataset_path, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    mask_dir = os.path.join(dataset_path, "mask_index")
    osm_dir = os.path.join(dataset_path, "osm")

    mask_files = sorted(os.listdir(mask_dir))

    existing = len([
        f for f in os.listdir(output_dir)
        if f.endswith(".png")
    ])

    if existing >= NUM_IMAGES:
        print("Generation already done")
        return

    print("Generating images...")

    for f in tqdm(mask_files[:NUM_IMAGES]):

        name = Path(f).stem

        save_path = os.path.join(output_dir, name + ".png")

        if os.path.exists(save_path):
            continue

        mask_path = os.path.join(mask_dir, f)
        osm_path = os.path.join(osm_dir, f)

        prompt = mask_to_prompt(mask_path)

        img = generate_image(
            pipe,
            osm_path,
            prompt
        )

        img.save(save_path)


# ===============================
# RUN DATASET
# ===============================

def run_dataset(pipe, name, dataset_path):

    mask_dir = os.path.join(dataset_path, "mask_index")
    real_dir = os.path.join(dataset_path, "satellite")

    gen_dir = os.path.join(OUTPUT_ROOT, name + "_generated")

    generate_dataset(pipe, dataset_path, gen_dir)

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
# MAIN
# ===============================

def main():

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    pipe = load_model()

    results_all = {}

    for name, path in DATASETS.items():

        res = run_dataset(
            pipe,
            name,
            path
        )

        results_all[name] = res

    df = pd.DataFrame(results_all).T

    save_path = os.path.join(
        OUTPUT_ROOT,
        "controlearth_metrics_summary.csv"
    )

    df.to_csv(save_path)

    print("\nMetrics saved:", save_path)


if __name__ == "__main__":
    main()