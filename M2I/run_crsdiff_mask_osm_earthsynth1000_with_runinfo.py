import os

import sys

import time

from datetime import datetime

from pathlib import Path



import einops

import numpy as np

import pandas as pd

import torch

from PIL import Image

from tqdm import tqdm



from torchvision import transforms

from transformers import CLIPModel, CLIPProcessor



from metrics_utils import ImageMetrics



os.environ["XFORMERS_DISABLED"] = "1"



# ===============================

# CRSDIFF PATH

# ===============================



CRSDIFF_ROOT = "./CRS-Diff-main"

sys.path.append(CRSDIFF_ROOT)



from utils.share import *

import utils.config as config

from models.util import create_model, load_state_dict

from models.ddim_hacked import DDIMSampler





# ===============================

# DATASETS

# ===============================



DATASETS = {

    "dataset_osm_1000": "./EarthSynth-main/dataset_osm_1000",

    "dataset_earthsynth_1000": "./EarthSynth-main/dataset_earthsynth_1000",

}



OUTPUT_ROOT = "./EarthSynth-main/CRSDiff_mask_results_1000"





# ===============================

# MODEL PATH

# ===============================



CRSDIFF_CONFIG = "./CRS-Diff-main/configs/crs.yaml"

CRSDIFF_CKPT = "./CRS-Diff-main/ckpts/last.ckpt"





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

A_PROMPT = "best quality, extremely detailed satellite imagery"



CONTROL_STRENGTH = 1.0

MODEL_VERSION = "CRSDiff-mask"

RUN_INFO = {}





# ===============================

# CLIP (for OSM embedding)

# ===============================



clip_model = CLIPModel.from_pretrained(

    "openai/clip-vit-large-patch14"

).to(DEVICE)



clip_processor = CLIPProcessor.from_pretrained(

    "openai/clip-vit-large-patch14"

)





# ===============================

# CLASS NAMES

# ===============================



CLASS_NAMES = [

    "background","bare land","grass","pavement","road","tree","water",

    "agriculture land","building","forest land","barren land","urban land",

    "large vehicle","swimming pool","helicopter","bridge",

    "plane","ship","soccer ball field","basketball court",

    "ground track field","small vehicle","baseball diamond",

    "tennis court","roundabout","storage tank","harbor",

    "container crane","airport","helipad","chimney",

    "expressway service area","expressway toll station","dam",

    "golf field","overpass","stadium","train station",

    "vehicle","windmill","A220","A321","A330","A350","ARJ21",

    "Boeing737","Boeing747","Boeing777","Boeing787",

    "bus","C919","cargo truck","dry cargo ship","dump truck",

    "engineering ship","excavator","fishing boat",

    "intersection","liquid cargo ship","motorboat","passenger ship",

    "tractor","trailer","truck tractor","tugboat","van","warship"

]





# ===============================

# HELPERS

# ===============================



def count_generated_images(folder):



    if not os.path.exists(folder):

        return 0



    return len([

        f for f in os.listdir(folder)

        if f.endswith(".png")

    ])





def format_parameter_count(count):

    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.3f}B"

    if count >= 1_000_000:
        return f"{count / 1_000_000:.3f}M"

    if count >= 1_000:
        return f"{count / 1_000:.3f}K"

    return str(count)



def get_parameter_size(model):

    count = sum(
        p.numel()
        for p in model.parameters()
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
            f"cuda={torch.version.cuda}; "
            f"cuda_capability={capability_text}"
        )

    return f"device={DEVICE}"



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



    return f"A satellite image containing {text}"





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



    parameter_size = get_parameter_size(model)



    print("CRSDiff loaded")

    print("Parameter size:", parameter_size)

    print("Device info:", get_device_info())



    return model, sampler, parameter_size





# ===============================

# BUILD CONTROLS

# ===============================



def build_controls(mask_path, osm_path, num_samples=1):



    mask = Image.open(mask_path).resize((W,H))

    mask = np.array(mask).astype(np.uint8)



    if mask.ndim == 2:

        mask = np.stack([mask]*3, axis=-1)



    detected_maps = np.concatenate(

        [mask]*6,

        axis=2

    )



    # ---------- OSM embedding ----------



    osm = Image.open(osm_path).convert("RGB")



    inputs = clip_processor(

        images=osm,

        return_tensors="pt"

    ).to(DEVICE)



    with torch.no_grad():

        osm_emb = clip_model.get_image_features(**inputs)



    osm_emb = osm_emb.squeeze().cpu().numpy()



    global_maps = np.concatenate((osm_emb, osm_emb), axis=0)



    # ---------- local control ----------



    local_control = torch.from_numpy(detected_maps).float().to(DEVICE)/255

    local_control = torch.stack([local_control]*num_samples, dim=0)

    local_control = einops.rearrange(local_control, 'b h w c -> b c h w')



    # ---------- global control ----------



    global_control = torch.from_numpy(global_maps).float().to(DEVICE)

    global_control = torch.stack([global_control]*num_samples, dim=0)



    metadata_emb = np.zeros((7), dtype=np.float16)



    metadata_control = torch.from_numpy(metadata_emb).float().to(DEVICE)

    metadata_control = metadata_control.unsqueeze(0).repeat(num_samples,1)



    return local_control, global_control, metadata_control





# ===============================

# GENERATE IMAGE

# ===============================



def generate_image(model, sampler, mask_path, osm_path, prompt, seed=0):



    num_samples = 1



    local_control, global_control, metadata_control = build_controls(

        mask_path,

        osm_path,

        num_samples

    )



    cond = {

        "local_control":[local_control],

        "c_crossattn":[model.get_learned_conditioning([prompt + ", " + A_PROMPT])],

        "global_control":[global_control]

    }



    un_cond = {

        "local_control":[local_control],

        "c_crossattn":[model.get_learned_conditioning([NEG_PROMPT])],

        "global_control":[torch.zeros_like(global_control)]

    }



    shape = (4, H//8, W//8)



    model.control_scales = [CONTROL_STRENGTH]*13



    torch.manual_seed(seed)



    with torch.no_grad():



        samples,_ = sampler.sample(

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

            einops.rearrange(x_samples,'b c h w -> b h w c')

            *127.5 +127.5

        ).cpu().numpy().clip(0,255).astype(np.uint8)



    return Image.fromarray(x_samples[0])





# ===============================

# GENERATE DATASET

# ===============================



def generate_dataset(model, sampler, dataset_name, dataset_path, output_dir, parameter_size):



    os.makedirs(output_dir, exist_ok=True)



    existing = count_generated_images(output_dir)



    if existing >= NUM_IMAGES:

        print("Generation already done.")

        RUN_INFO[dataset_name] = {
            "version": MODEL_VERSION,
            "checkpoint": CRSDIFF_CKPT,
            "generation date": datetime.now().strftime("%Y-%m-%d"),
            "inference time": "N/A (0 newly generated)",
            "parameter size": parameter_size,
            "output size": f"{W}x{H}",
            "seed": f"0-{NUM_IMAGES - 1}",
            "device info": get_device_info(),
        }

        return



    mask_dir = os.path.join(dataset_path,"mask_index")

    osm_dir = os.path.join(dataset_path,"osm")



    mask_files = sorted(os.listdir(mask_dir))[:NUM_IMAGES]



    print("Generating images...")



    inference_times = []



    for i,f in tqdm(list(enumerate(mask_files)), total=len(mask_files)):



        name = Path(f).stem

        save_path = os.path.join(output_dir, name+".png")



        if os.path.exists(save_path):

            continue



        mask_path = os.path.join(mask_dir,f)

        osm_path = os.path.join(osm_dir,f)



        prompt = mask_to_prompt(mask_path)



        if DEVICE == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()



        img = generate_image(

            model,

            sampler,

            mask_path,

            osm_path,

            prompt,

            seed=i

        )



        if DEVICE == "cuda":
            torch.cuda.synchronize()

        inference_times.append(
            time.perf_counter() - start_time
        )



        img.save(save_path)





    if inference_times:

        avg_inference_time = sum(inference_times) / len(inference_times)

        inference_time_text = (
            f"{avg_inference_time:.4f} s/image "
            f"({len(inference_times)} newly generated)"
        )

    else:

        inference_time_text = "N/A (0 newly generated)"



    RUN_INFO[dataset_name] = {
        "version": MODEL_VERSION,
        "checkpoint": CRSDIFF_CKPT,
        "generation date": datetime.now().strftime("%Y-%m-%d"),
        "inference time": inference_time_text,
        "parameter size": parameter_size,
        "output size": f"{W}x{H}",
        "seed": f"0-{NUM_IMAGES - 1}",
        "device info": get_device_info(),
    }





# ===============================

# RUN DATASET

# ===============================



def run_dataset(model, sampler, parameter_size, name, dataset_path):



    mask_dir = os.path.join(dataset_path,"mask_index")

    real_dir = os.path.join(dataset_path,"satellite")



    gen_dir = os.path.join(OUTPUT_ROOT, name+"_generated")



    generate_dataset(
        model,
        sampler,
        name,
        dataset_path,
        gen_dir,
        parameter_size
    )



    metrics = ImageMetrics(device=DEVICE)



    results = metrics.compute(

        real_dir=real_dir,

        gen_dir=gen_dir,

        mask_dir=mask_dir,

        dataset_name=name

    )



    print("\n",name,"RESULTS")



    for k,v in results.items():

        print(k,v)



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
        "crsdiff_mask_generation_info.csv"
    )

    info_df.to_csv(
        info_path,
        index=False
    )

    print("\nGENERATION INFO")

    print(info_df.to_string(index=False))

    print("\nGeneration info saved:", info_path)





# ===============================

# MAIN

# ===============================



def main():



    os.makedirs(OUTPUT_ROOT,exist_ok=True)



    model,sampler,parameter_size = load_model()



    results_all = {}



    for name,path in DATASETS.items():



        res = run_dataset(

            model,

            sampler,

            parameter_size,

            name,

            path

        )



        results_all[name] = res



    df = pd.DataFrame(results_all).T



    save_path = os.path.join(

        OUTPUT_ROOT,

        "crsdiff_mask_metrics_summary.csv"

    )



    df.to_csv(save_path)



    print("\nMetrics saved:", save_path)



    save_generation_info()





if __name__ == "__main__":

    main()
