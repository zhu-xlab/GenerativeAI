import os
import torch
import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm
from pathlib import Path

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
    "dataset_osm_50new":
    "/mntssd1/mnt/sirui/EarthSynth-main/dataset_osm_50new",

    "dataset_earthsynth_50":
    "/mntssd1/mnt/sirui/EarthSynth-main/dataset_earthsynth_50",
}

OUTPUT_ROOT = "./geosynth_results"


# ===============================
# MODEL PATH
# ===============================

# 推荐直接用官方 Hugging Face 模型名
# 如果你已经下载到本地，也可以改成本地路径，例如：
# GEOSYNTH_CONTROLNET = "/Volumes/S4T/grsm1/GeoSynth-main/GeoSynth-OSM"
GEOSYNTH_CONTROLNET = "./GeoSynth-OSM"

# GeoSynth-OSM 是 ControlNet，需要搭配 SD2.1 base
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

NUM_IMAGES = 50
STEPS = 50
GUIDANCE_SCALE = 7.5
CONTROLNET_CONDITIONING_SCALE = 1.0
IMAGE_SIZE = 512

OSM_DIR_NAME = "osm"
MASK_DIR_NAME = "mask_index"
REAL_DIR_NAME = "satellite"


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
        # 跳过 macOS 隐藏文件
        if f.startswith("."):
            continue

        # 跳过 AppleDouble 文件，例如 ._0.png
        if f.startswith("._"):
            continue

        # 跳过非图片后缀
        if Path(f).suffix.lower() not in exts:
            continue

        valid_files.append(f)

    return sorted(valid_files)


def build_stem_index(folder):
    files = list_images(folder)

    index = {}

    for f in files:
        stem = Path(f).stem

        # 再保险：跳过隐藏 stem
        if stem.startswith(".") or stem.startswith("._"):
            continue

        index[stem] = f

    return index





# ===============================
# MASK → TEXT PROMPT
# ===============================

def mask_to_prompt(mask_path):
    """
    mask_index 只用于提取类别，生成 text prompt。
    ControlNet 的空间控制不靠这个 mask，而靠 osm 图。
    """
    mask = np.array(Image.open(mask_path))

    if mask.ndim == 3:
        # 如果 mask_index 不是单通道 label id 图，就退化成通用 prompt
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
        # 去重并保持顺序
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

    #pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)    
    pipe = pipe.to(DEVICE)

    # 省显存设置
    pipe.enable_attention_slicing()

    if DEVICE == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("xFormers enabled")
        except Exception as e:
            print("xFormers not enabled:", e)

    print("GeoSynth-OSM ControlNet loaded")
    print("Pipeline:", pipe.__class__.__name__)

    return pipe


# ===============================
# LOAD OSM CONTROL IMAGE
# ===============================

def load_osm_control(osm_path):
    """
    这里读的是 osm 文件夹里的图，不是 mask_index。
    """
    osm = Image.open(osm_path).convert("RGB")
    osm = osm.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
    return osm


# ===============================
# GENERATE IMAGE
# ===============================

@torch.inference_mode()
def generate_image(pipe, osm_path, prompt, seed):
    osm_control = load_osm_control(osm_path)

    # 用 CPU generator 更稳，cuda / mps / cpu 都能用
    generator = torch.Generator(device="cpu").manual_seed(seed)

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

    return image


# ===============================
# GENERATE DATASET
# ===============================

def generate_dataset(pipe, dataset_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    osm_dir = os.path.join(dataset_path, OSM_DIR_NAME)
    mask_dir = os.path.join(dataset_path, MASK_DIR_NAME)

    if not os.path.isdir(osm_dir):
        raise FileNotFoundError(f"OSM folder not found: {osm_dir}")

    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"mask_index folder not found: {mask_dir}")

    osm_index = build_stem_index(osm_dir)
    mask_index = build_stem_index(mask_dir)

    common_stems = sorted(set(osm_index.keys()) & set(mask_index.keys()))

    if len(common_stems) == 0:
        raise RuntimeError(
            "No matching files between osm and mask_index folders. "
            "Please check file names."
        )

    common_stems = common_stems[:NUM_IMAGES]

    print(f"Found {len(common_stems)} matched osm/mask files")
    print("Generating images...")

    for i, stem in enumerate(tqdm(common_stems)):
        save_path = os.path.join(output_dir, stem + ".png")

        if os.path.exists(save_path):
            continue

        osm_path = os.path.join(osm_dir, osm_index[stem])
        mask_path = os.path.join(mask_dir, mask_index[stem])

        prompt = mask_to_prompt(mask_path)

        img = generate_image(
            pipe=pipe,
            osm_path=osm_path,
            prompt=prompt,
            seed=10345340 + i,
        )

        img.save(save_path)


# ===============================
# RUN DATASET
# ===============================

def run_dataset(pipe, name, dataset_path):
    mask_dir = os.path.join(dataset_path, MASK_DIR_NAME)
    real_dir = os.path.join(dataset_path, REAL_DIR_NAME)

    # 新输出目录，避免读到你之前用错误 pipeline 生成的旧图
    gen_dir = os.path.join(OUTPUT_ROOT, name + "_geosynth_osm_generated")

    generate_dataset(pipe, dataset_path, gen_dir)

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
# MAIN
# ===============================

def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    pipe = load_model()

    results_all = {}

    for name, path in DATASETS.items():
        print("\n===============================")
        print("Running dataset:", name)
        print("Path:", path)
        print("===============================")

        res = run_dataset(
            pipe=pipe,
            name=name,
            dataset_path=path,
        )

        results_all[name] = res

    df = pd.DataFrame(results_all).T

    save_path = os.path.join(
        OUTPUT_ROOT,
        "geosynth_osm_metrics_summary.csv",
    )

    df.to_csv(save_path)

    print("\nMetrics saved:", save_path)


if __name__ == "__main__":
    main()