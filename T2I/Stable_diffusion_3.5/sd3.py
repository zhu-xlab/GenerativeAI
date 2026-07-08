import os
import torch
import pandas as pd
from tqdm import tqdm
from diffusers import StableDiffusion3Pipeline
from metrics_utils import ImageMetrics

# ---------------- PATH CONFIG ----------------

RSICD_METADATA = "./rsicdtest/metadata.csv"
RSICD_IMAGES_DIR = "./rsicdtest/images"

CHATEARTH_METADATA = "./chatearthnettest/metadata.csv"
CHATEARTH_IMAGES_DIR = "./chatearthnettest/images"

OUTPUT_ROOT = "./SD35_results"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
NUM_IMAGES = 50
HEIGHT = 256
WIDTH = 256
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 3.5

# ---------------- LOAD MODEL ----------------

print("Loading Stable Diffusion 3.5...")
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=DTYPE,
)
pipe = pipe.to(DEVICE)
print("Model loaded.")

# ---------------- HELPERS ----------------

def load_metadata(path):
    df = pd.read_csv(path)
    if "image_filename" not in df.columns:
        raise ValueError("metadata 缺少 image_filename")
    if "caption" not in df.columns:
        raise ValueError("metadata 缺少 caption")
    return df

def count_generated_images(folder):
    if not os.path.exists(folder):
        return 0
    return len([
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

# ---------------- GENERATION ----------------

def generate_images(metadata_df, dataset_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    existing = count_generated_images(output_dir)
    if existing >= NUM_IMAGES:
        print(f"{dataset_name}: already has {existing} generated images, skip generation.")
        return

    print(f"Generating {dataset_name} images...")

    for idx, row in tqdm(metadata_df.iloc[:NUM_IMAGES].iterrows(), total=NUM_IMAGES):
        caption = str(row["caption"])
        stem = os.path.splitext(str(row["image_filename"]))[0]
        save_path = os.path.join(output_dir, stem + ".png")

        if os.path.exists(save_path):
            continue

        generator = torch.Generator(device=DEVICE).manual_seed(idx)

        image = pipe(
            caption,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=generator,
        ).images[0]

        image.save(save_path)

    print(f"{dataset_name} generation finished. Saved images: {count_generated_images(output_dir)}")

# ---------------- RUN DATASET ----------------

def run_dataset(dataset_name, metadata_path, real_dir):
    metadata_df = load_metadata(metadata_path)
    gen_dir = os.path.join(OUTPUT_ROOT, f"{dataset_name}_generated")

    generate_images(metadata_df, dataset_name, gen_dir)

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

# ---------------- MAIN ----------------

def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    rsicd_results = run_dataset(
        "RSICD",
        RSICD_METADATA,
        RSICD_IMAGES_DIR
    )

    chatearth_results = run_dataset(
        "ChatEarthNet",
        CHATEARTH_METADATA,
        CHATEARTH_IMAGES_DIR
    )

    results_df = pd.DataFrame(
        [rsicd_results, chatearth_results],
        index=["RSICD", "ChatEarthNet"]
    )

    save_path = os.path.join(OUTPUT_ROOT, "sd35_metrics_summary.csv")
    results_df.to_csv(save_path)
    print(f"\nMetrics saved to: {save_path}")

if __name__ == "__main__":
    main()