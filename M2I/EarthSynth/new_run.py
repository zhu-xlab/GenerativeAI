import os
import re
import shutil
import random
import warnings
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    UniPCMultistepScheduler,
)


# ============================================================
# DATASETS
# ============================================================

DATASETS = {
    "dataset_osm_50new": "./dataset_osm_50new",
    "dataset_earthsynth_50": "./dataset_earthsynth_50",
}

OUTPUT_ROOT = "./earthsynth_results"


# ============================================================
# MODEL PATHS
# ============================================================

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONTROLNET_MODEL = "./EarthSynth/controlnet"


# ============================================================
# TEST SETTINGS
# ============================================================

NUM_IMAGES = 50
STEPS = 20
GUIDANCE_SCALE = 4
CONTROLNET_CONDITIONING_SCALE = 0.7

SEED = 1234

# 每个条件 / mask 生成几张候选图，再用 R-Filter 四选一
CANDIDATES_PER_IMAGE = 4

# True: 每次运行都删除旧生成图，避免旧结果污染新测试
FORCE_REGENERATE = True

# False: R-Filter 选完最好的一张后删除其余候选图
# True : 保留所有候选图，方便你人工检查
KEEP_CANDIDATES = False

# True: 使用 cpu offload 省显存；如果失败会自动 fallback 到 pipe.to(cuda)
USE_CPU_OFFLOAD = True

# server 上建议必须用 CUDA。你现在日志里 Device: cpu，说明 torch 没识别到 GPU。
# 如果你只是想在 CPU 上调试，把这里改成 False。
REQUIRE_CUDA = True

# prompt 模式：
# "mask"    : 根据 mask_index 中的 label id 生成 prompt
# "generic" : 所有图统一使用 "A satellite image"
PROMPT_MODE = "mask"

# 如果一张 mask 里类别太多，prompt 只取前 N 个，避免 prompt 太乱
MAX_CLASSES_IN_PROMPT = 12

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# ============================================================
# R-FILTER SETTINGS
# ============================================================

# 论文写的是 CLIP-ViT-B/32；这里优先用 openai clip 包，失败则 fallback 到 transformers
CLIP_MODEL_NAME = "ViT-B/32"
CLIP_TRANSFORMERS_MODEL_NAME = "openai/clip-vit-base-patch32"

# 论文里 threshold 是 0.4，但你这里要 4 选 1 保证每个样本都有输出，所以默认不按阈值丢图
RFILTER_THRESHOLD = 0.4

# R-Filter 主分数：
# "max_overall_object": score = max(overall_score, object_score)，贴近论文 “overall or object-specific”
# "weighted"           : score = 0.6 * overall + 0.3 * object + 0.1 * background
RFILTER_SCORE_MODE = "max_overall_object"

# 背景 CLIP 文本。只用于记录和 weighted 模式
BACKGROUND_PROMPT = "A satellite image background"

# 从 mask 抠 object crop 时的 padding
OBJECT_CROP_PAD_RATIO = 0.08

# mask 前景太小时，object score 退化为 overall score
MIN_FOREGROUND_PIXELS = 16


# ============================================================
# CLASS NAMES
# index 必须和你的 mask_index 中的类别 id 严格对应
# ============================================================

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


# ============================================================
# BASIC UTILS
# ============================================================

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


DEVICE = get_device()
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def reset_dir(path):
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def natural_key(path_or_str):
    text = str(path_or_str)
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", text)
    ]


def should_skip_file(path):
    path = Path(path)
    name = path.name

    if name.startswith("._"):
        return True

    if name.startswith("."):
        return True

    if name == ".DS_Store":
        return True

    return False


def is_image_file(path):
    path = Path(path)

    if should_skip_file(path):
        return False

    return path.suffix.lower() in IMAGE_EXTS


def is_valid_image(path):
    path = Path(path)

    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError) as e:
        warnings.warn(f"Skip invalid image file: {path} | reason: {e}")
        return False


def list_images(directory):
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    files = []
    skipped_hidden = 0
    skipped_invalid = 0

    for p in directory.iterdir():
        if not p.is_file():
            continue

        if should_skip_file(p):
            skipped_hidden += 1
            continue

        if not is_image_file(p):
            continue

        if not is_valid_image(p):
            skipped_invalid += 1
            continue

        files.append(p)

    files = sorted(files, key=lambda x: natural_key(x.stem))

    if skipped_hidden > 0:
        print(f"[Info] Skipped hidden/macOS files in {directory}: {skipped_hidden}")

    if skipped_invalid > 0:
        print(f"[Info] Skipped invalid image files in {directory}: {skipped_invalid}")

    return files


def build_stem_map(directory):
    files = list_images(directory)
    stem_map = {}

    for p in files:
        if p.stem in stem_map:
            warnings.warn(
                f"Duplicate stem found in {directory}: {p.stem}. "
                f"Using {stem_map[p.stem].name}, ignoring {p.name}"
            )
            continue

        stem_map[p.stem] = p

    return stem_map


def check_cuda_or_fail():
    print("========== CUDA Check ==========")
    print(f"torch version: {torch.__version__}")
    print(f"torch cuda version: {torch.version.cuda}")
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"cuda device count: {torch.cuda.device_count()}")

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"cuda:{i} -> {torch.cuda.get_device_name(i)}")
    else:
        print("No CUDA device detected by PyTorch.")

    print("================================")

    if REQUIRE_CUDA and not torch.cuda.is_available():
        raise RuntimeError(
            "\nPyTorch cannot detect CUDA, but REQUIRE_CUDA=True.\n"
            "你的 server 有 NVIDIA GPU，但当前 conda 环境里的 torch 没识别到 CUDA。\n\n"
            "请在 server 上运行：\n"
            "    conda activate earthsynth\n"
            "    python -c \"import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())\"\n\n"
            "如果 cuda available 是 False，重新安装 GPU 版 PyTorch：\n"
            "    conda install -y pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia\n\n"
            "然后再运行：\n"
            "    CUDA_VISIBLE_DEVICES=0 python new_run.py\n\n"
            "如果你只是想 CPU 调试，把代码里的 REQUIRE_CUDA 改成 False。"
        )


# ============================================================
# PROMPT FROM MASK
# ============================================================

def read_mask_labels(mask_path):
    try:
        mask_img = Image.open(mask_path)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise RuntimeError(f"Cannot open mask image: {mask_path} | reason: {e}")

    mask = np.array(mask_img)

    if mask.ndim == 3:
        return [], True

    labels = np.unique(mask).astype(int).tolist()
    labels = sorted(labels)

    return labels, False


def mask_to_prompt(mask_path):
    if PROMPT_MODE == "generic":
        return "A satellite image", [], []

    labels, is_rgb_mask = read_mask_labels(mask_path)

    if is_rgb_mask:
        warnings.warn(
            f"{mask_path} looks like RGB mask. "
            "Cannot infer class ids from colors. Using generic prompt."
        )
        return "A satellite image", [], []

    valid_classes = []
    unknown_labels = []

    for label_id in labels:
        if label_id == 0:
            continue

        if 0 <= label_id < len(CLASS_NAMES):
            class_name = CLASS_NAMES[label_id]
            valid_classes.append(class_name)
        else:
            unknown_labels.append(label_id)

    valid_classes = list(dict.fromkeys(valid_classes))

    if len(valid_classes) == 0:
        prompt = "A satellite image"
    else:
        used_classes = valid_classes[:MAX_CLASSES_IN_PROMPT]
        text = ", ".join(used_classes)
        prompt = f"A satellite image of {text}"

    return prompt, labels, unknown_labels


def build_object_prompt(prompt):
    prompt = str(prompt).strip()

    if len(prompt) == 0:
        return "A satellite image"

    # 如果本来就是 "A satellite image of xxx"，直接复用
    if prompt.lower().startswith("a satellite image"):
        return prompt

    return f"A satellite image of {prompt}"


# ============================================================
# LOAD EARTHSYNTH MODEL
# ============================================================

def load_model():
    print(f"Device: {DEVICE}")
    print(f"Torch dtype: {DTYPE}")
    print("Loading EarthSynth ControlNet model...")

    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET_MODEL,
        torch_dtype=DTYPE,
    )

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_MODEL,
        controlnet=controlnet,
        torch_dtype=DTYPE,
        safety_checker=None,
        requires_safety_checker=False,
    )

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    if DEVICE == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("xFormers memory efficient attention enabled.")
        except Exception as e:
            print(f"xFormers not enabled: {e}")

        if USE_CPU_OFFLOAD:
            try:
                pipe.enable_model_cpu_offload()
                print("CPU offload enabled.")
            except Exception as e:
                print(f"CPU offload failed: {e}")
                print("Fallback to pipe.to('cuda').")
                pipe.to("cuda")
        else:
            pipe.to("cuda")
    else:
        pipe.to("cpu")

    pipe.set_progress_bar_config(disable=True)

    print("EarthSynth loaded.")
    return pipe


# ============================================================
# R-FILTER: CLIP SCORER
# ============================================================

class RFilterCLIPScorer:
    """
    R-Filter implementation:
    - overall_score: generated full image vs prompt
    - object_score : foreground object crop vs object prompt
    - background_score: background image vs background prompt
    - final_score:
        max(overall_score, object_score) by default
    """

    def __init__(self, device):
        self.device = device
        self.backend = None
        self.model = None
        self.preprocess = None
        self.processor = None
        self.clip_module = None

        self._load_clip()

    def _load_clip(self):
        print("Loading CLIP model for R-Filter...")

        try:
            import clip

            self.clip_module = clip
            self.model, self.preprocess = clip.load(
                CLIP_MODEL_NAME,
                device=self.device,
                jit=False,
            )
            self.model.eval()
            self.backend = "openai_clip"
            print(f"R-Filter CLIP backend: openai clip {CLIP_MODEL_NAME}")
            return
        except Exception as e:
            print(f"[Info] Cannot load openai clip package: {e}")
            print("[Info] Falling back to transformers CLIP.")

        try:
            from transformers import CLIPModel, CLIPProcessor

            self.model = CLIPModel.from_pretrained(CLIP_TRANSFORMERS_MODEL_NAME)
            self.processor = CLIPProcessor.from_pretrained(CLIP_TRANSFORMERS_MODEL_NAME)
            self.model.to(self.device)
            self.model.eval()
            self.backend = "transformers"
            print(f"R-Filter CLIP backend: transformers {CLIP_TRANSFORMERS_MODEL_NAME}")
            return
        except Exception as e:
            raise RuntimeError(
                "\nCannot load CLIP for R-Filter.\n\n"
                "请安装其中一种：\n"
                "1) OpenAI clip:\n"
                "   pip install git+https://github.com/openai/CLIP.git\n\n"
                "或者 2) transformers:\n"
                "   pip install transformers\n\n"
                f"Original error: {e}"
            )

    @torch.inference_mode()
    def clip_score(self, image, text):
        image = image.convert("RGB")
        text = str(text)

        if self.backend == "openai_clip":
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            text_tensor = self.clip_module.tokenize([text], truncate=True).to(self.device)

            image_features = self.model.encode_image(image_tensor)
            text_features = self.model.encode_text(text_tensor)

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            score = (image_features @ text_features.T).squeeze().float().item()
            return float(score)

        if self.backend == "transformers":
            inputs = self.processor(
                text=[text],
                images=image,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )

            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)

            image_features = outputs.image_embeds
            text_features = outputs.text_embeds

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            score = (image_features @ text_features.T).squeeze().float().item()
            return float(score)

        raise RuntimeError("Unknown CLIP backend.")

    def score_candidate(self, image_path, mask_path, prompt):
        image = Image.open(image_path).convert("RGB")

        foreground = mask_to_foreground_bool(
            mask_path=mask_path,
            target_size=image.size,
        )

        object_prompt = build_object_prompt(prompt)

        overall_score = self.clip_score(image, prompt)

        if foreground is not None and int(foreground.sum()) >= MIN_FOREGROUND_PIXELS:
            object_image = make_object_image(
                image=image,
                foreground=foreground,
            )
            background_image = make_background_image(
                image=image,
                foreground=foreground,
            )

            object_score = self.clip_score(object_image, object_prompt)
            background_score = self.clip_score(background_image, BACKGROUND_PROMPT)
        else:
            object_score = overall_score
            background_score = self.clip_score(image, BACKGROUND_PROMPT)

        if RFILTER_SCORE_MODE == "max_overall_object":
            final_score = max(overall_score, object_score)
        elif RFILTER_SCORE_MODE == "weighted":
            final_score = (
                0.6 * overall_score
                + 0.3 * object_score
                + 0.1 * background_score
            )
        else:
            raise ValueError(f"Unknown RFILTER_SCORE_MODE: {RFILTER_SCORE_MODE}")

        passed_threshold = final_score >= RFILTER_THRESHOLD

        return {
            "overall_score": overall_score,
            "object_score": object_score,
            "background_score": background_score,
            "final_score": final_score,
            "passed_threshold": passed_threshold,
        }


# ============================================================
# R-FILTER: MASK / OBJECT / BACKGROUND UTILS
# ============================================================

def mask_to_foreground_bool(mask_path, target_size):
    """
    Convert mask to foreground boolean map.

    target_size: PIL size = (width, height)

    支持：
    - 单通道 index mask：默认 0 是 background；如果没有 0，则最大面积类别当 background
    - RGB mask：最大面积颜色当 background，其他颜色当前景
    """
    try:
        mask_img = Image.open(mask_path)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        warnings.warn(f"Cannot open mask for R-Filter: {mask_path} | reason: {e}")
        return None

    arr = np.array(mask_img)

    if arr.size == 0:
        return None

    if arr.ndim == 2:
        values, counts = np.unique(arr, return_counts=True)

        if len(values) <= 1:
            return None

        if 0 in values:
            fg = arr != 0
        else:
            bg_value = values[np.argmax(counts)]
            fg = arr != bg_value

    elif arr.ndim == 3:
        h, w, c = arr.shape
        if c > 3:
            arr = arr[:, :, :3]

        pixels = arr.reshape(-1, arr.shape[-1])
        colors, counts = np.unique(pixels, axis=0, return_counts=True)

        if len(colors) <= 1:
            return None

        bg_color = colors[np.argmax(counts)]
        fg = np.any(arr != bg_color.reshape(1, 1, -1), axis=-1)

    else:
        return None

    fg_img = Image.fromarray((fg.astype(np.uint8) * 255), mode="L")
    fg_img = fg_img.resize(target_size, Image.Resampling.NEAREST)
    fg = np.array(fg_img) > 0

    return fg


def make_object_image(image, foreground):
    image = image.convert("RGB")
    arr = np.array(image).copy()

    h, w = foreground.shape
    ys, xs = np.where(foreground)

    if len(xs) == 0 or len(ys) == 0:
        return image

    pad = int(max(h, w) * OBJECT_CROP_PAD_RATIO)

    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    y1 = min(h, int(ys.max()) + pad + 1)

    crop_arr = arr[y0:y1, x0:x1].copy()
    crop_fg = foreground[y0:y1, x0:x1]

    # 非 object 区域填成中性灰，减少背景干扰
    crop_arr[~crop_fg] = np.array([127, 127, 127], dtype=np.uint8)

    return Image.fromarray(crop_arr, mode="RGB")


def make_background_image(image, foreground):
    image = image.convert("RGB")
    arr = np.array(image).copy()

    # object 区域填成中性灰，只保留 background
    arr[foreground] = np.array([127, 127, 127], dtype=np.uint8)

    return Image.fromarray(arr, mode="RGB")


# ============================================================
# GENERATION
# ============================================================

@torch.inference_mode()
def generate_image(pipe, mask_path, prompt, seed):
    try:
        control_image = Image.open(mask_path).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise RuntimeError(f"Cannot open control image: {mask_path} | reason: {e}")

    generator_device = "cuda" if DEVICE == "cuda" else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(seed)

    image = pipe(
        prompt=prompt,
        image=control_image,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE_SCALE,
        controlnet_conditioning_scale=CONTROLNET_CONDITIONING_SCALE,
        generator=generator,
    ).images[0]

    return image


def generate_candidates_and_rfilter(
    pipe,
    rfilter,
    sample,
    dataset_name,
    idx,
    gen_dir,
    candidate_root,
):
    stem = sample["stem"]
    mask_path = sample["mask_path"]
    save_path = Path(gen_dir) / f"{stem}.png"

    prompt, labels, unknown_labels = mask_to_prompt(mask_path)

    if unknown_labels:
        print(f"[Warning] {stem}: unknown labels = {unknown_labels}")

    if save_path.exists() and not FORCE_REGENERATE:
        return {
            "dataset": dataset_name,
            "stem": stem,
            "mask_path": str(mask_path),
            "real_path": str(sample["real_path"]),
            "generated_path": str(save_path),
            "prompt": prompt,
            "labels": ",".join(map(str, labels)),
            "unknown_labels": ",".join(map(str, unknown_labels)),
            "best_candidate_idx": "",
            "best_seed": "",
            "best_final_score": "",
            "best_overall_score": "",
            "best_object_score": "",
            "best_background_score": "",
            "skipped_existing": True,
        }, []

    sample_candidate_dir = Path(candidate_root) / stem
    reset_dir(sample_candidate_dir)

    candidate_records = []

    for cand_idx in range(CANDIDATES_PER_IMAGE):
        cand_seed = SEED + idx * CANDIDATES_PER_IMAGE + cand_idx
        cand_path = sample_candidate_dir / f"{stem}_cand{cand_idx}.png"

        image = generate_image(
            pipe=pipe,
            mask_path=mask_path,
            prompt=prompt,
            seed=cand_seed,
        )
        image.save(cand_path)

        scores = rfilter.score_candidate(
            image_path=cand_path,
            mask_path=mask_path,
            prompt=prompt,
        )

        record = {
            "dataset": dataset_name,
            "stem": stem,
            "candidate_idx": cand_idx,
            "candidate_path": str(cand_path),
            "seed": cand_seed,
            "prompt": prompt,
            "overall_score": scores["overall_score"],
            "object_score": scores["object_score"],
            "background_score": scores["background_score"],
            "final_score": scores["final_score"],
            "passed_threshold": scores["passed_threshold"],
            "selected": False,
        }
        candidate_records.append(record)

    best_record = max(candidate_records, key=lambda r: r["final_score"])
    best_record["selected"] = True

    best_path = Path(best_record["candidate_path"])

    ensure_dir(save_path.parent)
    shutil.copy2(best_path, save_path)

    # 删除非最佳候选；如果 KEEP_CANDIDATES=False，则整个候选目录都删掉
    if KEEP_CANDIDATES:
        for r in candidate_records:
            r["candidate_path_after_cleanup"] = r["candidate_path"]
    else:
        shutil.rmtree(sample_candidate_dir, ignore_errors=True)
        for r in candidate_records:
            r["candidate_path_after_cleanup"] = ""

    prompt_record = {
        "dataset": dataset_name,
        "stem": stem,
        "mask_path": str(mask_path),
        "real_path": str(sample["real_path"]),
        "generated_path": str(save_path),
        "prompt": prompt,
        "labels": ",".join(map(str, labels)),
        "unknown_labels": ",".join(map(str, unknown_labels)),
        "best_candidate_idx": best_record["candidate_idx"],
        "best_seed": best_record["seed"],
        "best_final_score": best_record["final_score"],
        "best_overall_score": best_record["overall_score"],
        "best_object_score": best_record["object_score"],
        "best_background_score": best_record["background_score"],
        "skipped_existing": False,
    }

    return prompt_record, candidate_records


# ============================================================
# PAIRING
# ============================================================

def select_samples(dataset_path, num_images):
    dataset_path = Path(dataset_path)

    mask_dir = dataset_path / "mask_index"
    real_dir = dataset_path / "satellite"

    if not mask_dir.exists():
        raise FileNotFoundError(f"mask_index directory not found: {mask_dir}")

    if not real_dir.exists():
        raise FileNotFoundError(f"satellite directory not found: {real_dir}")

    mask_map = build_stem_map(mask_dir)
    real_map = build_stem_map(real_dir)

    common_stems = sorted(
        set(mask_map.keys()) & set(real_map.keys()),
        key=natural_key
    )

    if len(common_stems) == 0:
        raise RuntimeError(
            f"No matched files between:\n"
            f"mask_dir = {mask_dir}\n"
            f"real_dir = {real_dir}\n"
            f"Please check whether filenames share the same stem."
        )

    selected_stems = common_stems[:num_images]

    if len(selected_stems) < num_images:
        warnings.warn(
            f"Only found {len(selected_stems)} matched samples, "
            f"less than NUM_IMAGES={num_images}."
        )

    samples = []
    for stem in selected_stems:
        samples.append({
            "stem": stem,
            "mask_path": mask_map[stem],
            "real_path": real_map[stem],
        })

    print(f"Found masks: {len(mask_map)}")
    print(f"Found real images: {len(real_map)}")
    print(f"Matched samples: {len(common_stems)}")
    print(f"Selected samples: {len(samples)}")

    missing_real = sorted(
        set(mask_map.keys()) - set(real_map.keys()),
        key=natural_key
    )[:10]

    missing_mask = sorted(
        set(real_map.keys()) - set(mask_map.keys()),
        key=natural_key
    )[:10]

    if missing_real:
        print(f"Example masks without real image: {missing_real}")

    if missing_mask:
        print(f"Example real images without mask: {missing_mask}")

    print("First selected stems:", selected_stems[:10])

    return samples


# ============================================================
# PREPARE EVAL DIRECTORIES
# ============================================================

def save_image_as_png(src_path, dst_path, mode=None):
    try:
        img = Image.open(src_path)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise RuntimeError(f"Cannot open image for saving: {src_path} | reason: {e}")

    if mode is not None:
        img = img.convert(mode)

    img.save(dst_path)


def prepare_eval_dirs(samples, gen_dir, eval_root):
    eval_root = Path(eval_root)

    eval_real_dir = eval_root / "real"
    eval_gen_dir = eval_root / "gen"
    eval_mask_dir = eval_root / "mask"

    reset_dir(eval_real_dir)
    reset_dir(eval_gen_dir)
    reset_dir(eval_mask_dir)

    missing_generated = []

    for sample in samples:
        stem = sample["stem"]

        real_src = sample["real_path"]
        mask_src = sample["mask_path"]
        gen_src = Path(gen_dir) / f"{stem}.png"

        if not gen_src.exists():
            missing_generated.append(stem)
            continue

        real_dst = eval_real_dir / f"{stem}.png"
        gen_dst = eval_gen_dir / f"{stem}.png"
        mask_dst = eval_mask_dir / f"{stem}.png"

        save_image_as_png(real_src, real_dst, mode="RGB")
        save_image_as_png(gen_src, gen_dst, mode="RGB")

        # mask 不强制转 RGB，尽量保留 index label
        save_image_as_png(mask_src, mask_dst, mode=None)

    if missing_generated:
        raise RuntimeError(
            f"Missing generated images: {missing_generated[:10]} "
            f"total={len(missing_generated)}"
        )

    return eval_real_dir, eval_gen_dir, eval_mask_dir


# ============================================================
# GENERATE DATASET WITH R-FILTER
# ============================================================

def generate_dataset(pipe, rfilter, dataset_name, dataset_path):
    print(f"\n========== Generating dataset with R-Filter: {dataset_name} ==========")

    samples = select_samples(dataset_path, NUM_IMAGES)

    gen_dir = Path(OUTPUT_ROOT) / f"{dataset_name}_generated"
    candidate_root = Path(OUTPUT_ROOT) / f"{dataset_name}_rfilter_candidates"

    prompt_log_path = Path(OUTPUT_ROOT) / f"{dataset_name}_prompts.csv"
    rfilter_log_path = Path(OUTPUT_ROOT) / f"{dataset_name}_rfilter_scores.csv"

    if FORCE_REGENERATE:
        reset_dir(gen_dir)
        reset_dir(candidate_root)
    else:
        ensure_dir(gen_dir)
        ensure_dir(candidate_root)

    prompt_records = []
    all_candidate_records = []

    for idx, sample in enumerate(tqdm(samples, desc=f"Generate+RFilter {dataset_name}")):
        prompt_record, candidate_records = generate_candidates_and_rfilter(
            pipe=pipe,
            rfilter=rfilter,
            sample=sample,
            dataset_name=dataset_name,
            idx=idx,
            gen_dir=gen_dir,
            candidate_root=candidate_root,
        )

        prompt_records.append(prompt_record)
        all_candidate_records.extend(candidate_records)

    pd.DataFrame(prompt_records).to_csv(prompt_log_path, index=False)
    pd.DataFrame(all_candidate_records).to_csv(rfilter_log_path, index=False)

    print(f"Prompt log saved: {prompt_log_path}")
    print(f"R-Filter score log saved: {rfilter_log_path}")

    if not KEEP_CANDIDATES:
        # 如果所有子目录都删空了，就把 candidate_root 也删掉
        try:
            if candidate_root.exists() and not any(candidate_root.iterdir()):
                candidate_root.rmdir()
        except Exception:
            pass

    return samples, gen_dir


# ============================================================
# METRICS
# ============================================================

def compute_metrics(dataset_name, samples, gen_dir):
    print(f"\n========== Computing metrics: {dataset_name} ==========")

    try:
        from metrics_utils import ImageMetrics
    except Exception as e:
        print("\n[ERROR] Cannot import ImageMetrics from metrics_utils.py")
        print("Generated images are already saved, but metrics cannot be computed.")
        print("Original error:")
        print(e)
        return {
            "metrics_error": str(e)
        }

    eval_root = Path(OUTPUT_ROOT) / f"{dataset_name}_eval_matched"

    eval_real_dir, eval_gen_dir, eval_mask_dir = prepare_eval_dirs(
        samples=samples,
        gen_dir=gen_dir,
        eval_root=eval_root,
    )

    print(f"Eval real dir: {eval_real_dir}")
    print(f"Eval gen dir:  {eval_gen_dir}")
    print(f"Eval mask dir: {eval_mask_dir}")

    metrics = ImageMetrics()

    results = metrics.compute(
        real_dir=str(eval_real_dir),
        gen_dir=str(eval_gen_dir),
        mask_dir=str(eval_mask_dir),
        dataset_name=dataset_name,
    )

    print(f"\n{dataset_name} RESULTS")
    for k, v in results.items():
        print(k, v)

    return results


# ============================================================
# RUN ONE DATASET
# ============================================================

def run_dataset(pipe, rfilter, dataset_name, dataset_path):
    samples, gen_dir = generate_dataset(
        pipe=pipe,
        rfilter=rfilter,
        dataset_name=dataset_name,
        dataset_path=dataset_path,
    )

    results = compute_metrics(
        dataset_name=dataset_name,
        samples=samples,
        gen_dir=gen_dir,
    )

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    seed_everything(SEED)
    ensure_dir(OUTPUT_ROOT)

    print("========== EarthSynth Test Config ==========")
    print(f"BASE_MODEL: {BASE_MODEL}")
    print(f"CONTROLNET_MODEL: {CONTROLNET_MODEL}")
    print(f"OUTPUT_ROOT: {OUTPUT_ROOT}")
    print(f"NUM_IMAGES: {NUM_IMAGES}")
    print(f"STEPS: {STEPS}")
    print(f"GUIDANCE_SCALE: {GUIDANCE_SCALE}")
    print(f"CONTROLNET_CONDITIONING_SCALE: {CONTROLNET_CONDITIONING_SCALE}")
    print(f"SEED: {SEED}")
    print(f"CANDIDATES_PER_IMAGE: {CANDIDATES_PER_IMAGE}")
    print(f"PROMPT_MODE: {PROMPT_MODE}")
    print(f"FORCE_REGENERATE: {FORCE_REGENERATE}")
    print(f"KEEP_CANDIDATES: {KEEP_CANDIDATES}")
    print(f"REQUIRE_CUDA: {REQUIRE_CUDA}")
    print(f"RFILTER_SCORE_MODE: {RFILTER_SCORE_MODE}")
    print(f"RFILTER_THRESHOLD: {RFILTER_THRESHOLD}")
    print("============================================")

    check_cuda_or_fail()

    pipe = load_model()

    # R-Filter 使用 CLIP，放在同一个 device 上
    rfilter = RFilterCLIPScorer(device=DEVICE)

    results_all = {}

    for dataset_name, dataset_path in DATASETS.items():
        results = run_dataset(
            pipe=pipe,
            rfilter=rfilter,
            dataset_name=dataset_name,
            dataset_path=dataset_path,
        )

        results_all[dataset_name] = results

    df = pd.DataFrame(results_all).T

    summary_path = Path(OUTPUT_ROOT) / "earthsynth_metrics_summary.csv"
    df.to_csv(summary_path)

    print(f"\nMetrics saved: {summary_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()