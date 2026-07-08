import os
import sys
from pathlib import Path

import cv2
import einops
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from metrics_utils_t2i import ImageMetrics

import os
os.environ["XFORMERS_DISABLED"] = "1"
# ===============================
# CRSDIFF PATH
# ===============================

CRSDIFF_ROOT = "/data/sirui/CRSDiff-main"
sys.path.append(CRSDIFF_ROOT)

from utils.share import *
import utils.config as config
from models.util import create_model, load_state_dict
from models.ddim_hacked import DDIMSampler


# ===============================
# DATA PATH
# ===============================

RSICD_METADATA = "/data/sirui/DiffusionSat-main/rsicdtest/metadata.csv"
RSICD_IMAGES_DIR = "/data/sirui/DiffusionSat-main/rsicdtest/images"

CHATEARTH_METADATA = "/data/sirui/DiffusionSat-main/chatearthnettest/metadata.csv"
CHATEARTH_IMAGES_DIR = "/data/sirui/DiffusionSat-main/chatearthnettest/images"

OUTPUT_ROOT = "/data/sirui/CRS-Diff-main/CRSDiff_results"


# ===============================
# MODEL PATH
# ===============================

CRSDIFF_CONFIG = "/data/sirui/CRS-Diff-main/configs/crs.yaml"
CRSDIFF_CKPT = "/data/sirui/CRS-Diff-main/ckpts/last.ckpt"


# ===============================
# SETTINGS
# ===============================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_IMAGES = 50

H = 512
W = 512

DDIM_STEPS = 50
GUIDANCE = 7.5

NEG_PROMPT = "blurry, distorted, low quality"
A_PROMPT = "best quality, extremely detailed"

CONTROL_STRENGTH = 0   # text-only


# ===============================
# HELPERS
# ===============================

def load_metadata(path):
    df = pd.read_csv(path)
    return df


def count_generated_images(folder):
    if not os.path.exists(folder):
        return 0
    return len([
        f for f in os.listdir(folder)
        if f.endswith(".png")
    ])


# ===============================
# LOAD MODEL
# ===============================

def load_model():

    print("Loading CRSDiff model...")

    model = create_model(CRSDIFF_CONFIG)

    model.load_state_dict(
        load_state_dict(CRSDIFF_CKPT, location=DEVICE)
    )

    model = model.to(DEVICE)
    model.eval()
    model.cond_stage_model = model.cond_stage_model.to(DEVICE)

    sampler = DDIMSampler(model)

    print("CRSDiff loaded")

    return model, sampler


# ===============================
# BUILD ZERO CONTROL
# ===============================

def build_controls(num_samples=1):

    zero_map = np.zeros((H, W, 3)).astype(np.uint8)

    detected_maps_list = [
        zero_map,
        zero_map,
        zero_map,
        zero_map,
        zero_map,
        zero_map
    ]

    detected_maps = np.concatenate(detected_maps_list, axis=2)

    content_emb = np.zeros((768), dtype=np.float16)
    metadata_emb = np.zeros((7), dtype=np.float16)

    global_maps = np.concatenate((content_emb, content_emb), axis=0)

    local_control = torch.from_numpy(detected_maps).float().to(DEVICE) / 255
    local_control = torch.stack([local_control]*num_samples, dim=0)
    local_control = einops.rearrange(local_control, 'b h w c -> b c h w')

    global_control = torch.from_numpy(global_maps).float().to(DEVICE)
    global_control = torch.stack([global_control]*num_samples, dim=0)

    metadata_control = torch.from_numpy(metadata_emb).float().to(DEVICE)
    metadata_control = metadata_control.unsqueeze(0)
    metadata_control = metadata_control.repeat(num_samples, 1)

    return local_control, global_control, metadata_control


# ===============================
# GENERATE IMAGE
# ===============================

def generate_image(model, sampler, prompt):

    num_samples = 1

    local_control, global_control, metadata_control = build_controls(num_samples)

    uc_local_control = local_control
    uc_global_control = torch.zeros_like(global_control)

    cond = {
        "local_control": [local_control],
        "c_crossattn": [model.get_learned_conditioning([prompt + ", " + A_PROMPT])],
        "global_control": [global_control]
    }

    un_cond = {
        "local_control": [uc_local_control],
        "c_crossattn": [model.get_learned_conditioning([NEG_PROMPT])],
        "global_control": [uc_global_control]
    }

    shape = (4, H//8, W//8)

    model.control_scales = [CONTROL_STRENGTH]*13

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

        x_samples = model.decode_first_stage(samples)

        x_samples = (
            einops.rearrange(x_samples, 'b c h w -> b h w c')
            *127.5 +127.5
        ).cpu().numpy().clip(0,255).astype(np.uint8)

    return Image.fromarray(x_samples[0])


# ===============================
# GENERATE DATASET
# ===============================

def generate_dataset(model, sampler, metadata, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    existing = count_generated_images(output_dir)

    if existing >= NUM_IMAGES:
        print("Generation already done.")
        return

    print("Generating images...")

    for i,row in tqdm(metadata.iloc[:NUM_IMAGES].iterrows(), total=NUM_IMAGES):

        caption = row["caption"]
        name = Path(row["image_filename"]).stem

        save_path = os.path.join(output_dir, name+".png")

        if os.path.exists(save_path):
            continue

        img = generate_image(model, sampler, caption)

        img.save(save_path)


# ===============================
# RUN DATASET
# ===============================

def run_dataset(model, sampler, name, metadata_path, real_dir):

    metadata = load_metadata(metadata_path)

    gen_dir = os.path.join(OUTPUT_ROOT, name+"_generated")

    generate_dataset(model, sampler, metadata, gen_dir)

    metrics = ImageMetrics(device=DEVICE)

    results = metrics.compute(
        real_dir=real_dir,
        gen_dir=gen_dir,
        metadata_df=metadata.iloc[:NUM_IMAGES],
        dataset_name=name
    )

    print("\n",name,"RESULTS")

    for k,v in results.items():
        print(k,v)

    return results


# ===============================
# MAIN
# ===============================

def main():

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    model, sampler = load_model()

    rsicd = run_dataset(
        model,
        sampler,
        "RSICD",
        RSICD_METADATA,
        RSICD_IMAGES_DIR
    )

    chatearth = run_dataset(
        model,
        sampler,
        "ChatEarthNet",
        CHATEARTH_METADATA,
        CHATEARTH_IMAGES_DIR
    )

    df = pd.DataFrame(
        [rsicd, chatearth],
        index=["RSICD","ChatEarthNet"]
    )

    save_path = os.path.join(
        OUTPUT_ROOT,
        "crsdiff_metrics_summary.csv"
    )

    df.to_csv(save_path)

    print("\nMetrics saved:", save_path)


if __name__ == "__main__":
    main()