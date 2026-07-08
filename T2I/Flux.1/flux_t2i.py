import os
import sys
from pathlib import Path

import torch
import pandas as pd
from tqdm import tqdm
from diffusers import FluxPipeline

# 让脚本能找到 metrics_utils.py
sys.path.append("/data/sirui/DiffusionSat-main")
from metrics_utils import ImageMetrics


# ======================
# PATH CONFIG
# ======================

# FLUX 本地模型路径
FLUX_MODEL_PATH = "/data/sirui/flux.1/FLUX.1-schnell-1"

# 数据集 metadata
RSICD_METADATA = "/data/sirui/DiffusionSat-main/rsicdtest/metadata.csv"
CHATEARTH_METADATA = "/data/sirui/DiffusionSat-main/chatearthnettest/metadata.csv"

# 数据集真实图像目录
RSICD_IMAGES_DIR = "/data/sirui/DiffusionSat-main/rsicdtest/images"
CHATEARTH_IMAGES_DIR = "/data/sirui/DiffusionSat-main/chatearthnettest/images"

# 输出目录
OUTPUT_ROOT = "/data/sirui/DiffusionSat-main/flux_results"


# ======================
# SETTINGS
# ======================

NUM_IMAGES = 50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

# FLUX schnell 官方常用配置
GUIDANCE_SCALE = 0.0
NUM_INFERENCE_STEPS = 4
MAX_SEQUENCE_LENGTH = 256

# 为了和你前面的 benchmark 更一致，建议 512
HEIGHT = 512
WIDTH = 512

# 是否启用 CPU offload（显存不够时改成 True）
USE_CPU_OFFLOAD = True


# ======================
# HELPERS
# ======================

def load_metadata(path):
    df = pd.read_csv(path)
    if "image_filename" not in df.columns:
        raise ValueError(f"{path} 缺少 image_filename 列")
    if "caption" not in df.columns:
        raise ValueError(f"{path} 缺少 caption 列")
    return df


def count_generated_images(folder):
    if not os.path.exists(folder):
        return 0
    return len([
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])


def load_flux_pipeline():
    print("Loading FLUX pipeline...")

    pipe = FluxPipeline.from_pretrained(
        FLUX_MODEL_PATH,
        torch_dtype=DTYPE
    )

    if USE_CPU_OFFLOAD:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(DEVICE)

    print("FLUX loaded.")
    return pipe


def generate_images(pipe, metadata_df, dataset_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    existing = count_generated_images(output_dir)
    if existing >= NUM_IMAGES:
        print(f"{dataset_name}: already has {existing} generated images, skip generation.")
        return

    print(f"Generating {dataset_name} images...")

    for idx, row in tqdm(metadata_df.iloc[:NUM_IMAGES].iterrows(), total=NUM_IMAGES):
        caption = str(row["caption"]).strip()
        img_name = str(row["image_filename"])
        stem = Path(img_name).stem
        save_path = os.path.join(output_dir, stem + ".png")

        if os.path.exists(save_path):
            continue

        # 为了可复现，每张图固定随机种子
        if DEVICE == "cuda" and not USE_CPU_OFFLOAD:
            generator = torch.Generator(device=DEVICE).manual_seed(idx)
        else:
            generator = torch.Generator("cpu").manual_seed(idx)

        image = pipe(
            caption,
            guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=NUM_INFERENCE_STEPS,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            generator=generator,
            height=HEIGHT,
            width=WIDTH
        ).images[0]

        image.save(save_path)

    final_count = count_generated_images(output_dir)
    print(f"{dataset_name} generation finished. Saved images: {final_count}")


def run_dataset(pipe, dataset_name, metadata_path, real_dir):
    metadata_df = load_metadata(metadata_path)
    gen_dir = os.path.join(OUTPUT_ROOT, dataset_name + "_generated")

    generate_images(
        pipe=pipe,
        metadata_df=metadata_df,
        dataset_name=dataset_name,
        output_dir=gen_dir
    )

    # 用你现有的 metrics_utils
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


# ======================
# MAIN
# ======================

def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    pipe = load_flux_pipeline()

    rsicd_results = run_dataset(
        pipe=pipe,
        dataset_name="RSICD",
        metadata_path=RSICD_METADATA,
        real_dir=RSICD_IMAGES_DIR
    )

    chatearth_results = run_dataset(
        pipe=pipe,
        dataset_name="ChatEarthNet",
        metadata_path=CHATEARTH_METADATA,
        real_dir=CHATEARTH_IMAGES_DIR
    )

    results_df = pd.DataFrame(
        [rsicd_results, chatearth_results],
        index=["RSICD", "ChatEarthNet"]
    )

    save_path = os.path.join(OUTPUT_ROOT, "flux_metrics_summary.csv")
    results_df.to_csv(save_path)

    print(f"\nMetrics saved to: {save_path}")


if __name__ == "__main__":
    main()