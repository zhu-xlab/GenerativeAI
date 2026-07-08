import os
import re
import warnings

import torch
import numpy as np
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

import torch.nn.functional as F
from torchvision import transforms

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.multimodal.clip_score import CLIPScore
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from transformers import CLIPProcessor, CLIPModel
from transformers import BlipProcessor, BlipModel

import pyiqa


# =========================
# CLASS NAMES
# =========================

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
    "tractor", "trailer", "truck tractor", "tugboat", "van", "warship"
]


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# =========================
# File utils
# =========================

def _natural_key(path_or_str):
    text = str(path_or_str)
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", text)
    ]


def _should_skip_file(filename):
    name = os.path.basename(filename)

    if name.startswith("._"):
        return True

    if name.startswith("."):
        return True

    if name == ".DS_Store":
        return True

    return False


def _is_image_file(filename):
    if _should_skip_file(filename):
        return False

    ext = os.path.splitext(filename)[1].lower()
    return ext in IMAGE_EXTS


def _is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception as e:
        warnings.warn(f"Skip invalid image: {path} | reason: {e}")
        return False


# =========================
# Image utils
# =========================

def _load_image(path):
    return Image.open(path).convert("RGB")


def _to_tensor(img):
    return transforms.ToTensor()(img)


def _resize_if_small(tensor, size=256):
    if tensor.shape[-1] < size or tensor.shape[-2] < size:
        tensor = F.interpolate(
            tensor,
            size=(size, size),
            mode="bilinear",
            align_corners=False
        )

    return tensor


def _to_lpips_input(tensor_01):
    """
    TorchMetrics LPIPS 默认 normalize=False 时，输入应为 [-1, 1]。
    我们的 tensor 是 [0, 1]，所以这里转换一下。
    """
    return tensor_01 * 2.0 - 1.0


def _to_clipscore_image(tensor_01):
    """
    TorchMetrics CLIPScore 更稳的输入是 uint8 [0, 255]。
    输入 shape: [N, C, H, W]
    """
    return (tensor_01.clamp(0, 1) * 255).to(torch.uint8)


# =========================
# Hugging Face output utils
# =========================

def _extract_feature_tensor(outputs):
    """
    修复核心问题：
    transformers 里的 BLIP / CLIP 有时返回 ModelOutput，
    不是 Tensor，不能直接 outputs.norm()。

    这里统一从输出对象里取真正的 tensor feature。
    """
    if torch.is_tensor(outputs):
        return outputs

    if hasattr(outputs, "image_embeds") and outputs.image_embeds is not None:
        return outputs.image_embeds

    if hasattr(outputs, "text_embeds") and outputs.text_embeds is not None:
        return outputs.text_embeds

    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        return outputs.pooler_output

    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        hidden = outputs.last_hidden_state

        if hidden.ndim == 3:
            return hidden[:, 0, :]

        return hidden

    if isinstance(outputs, (tuple, list)):
        for item in outputs:
            if torch.is_tensor(item):
                return item

            if hasattr(item, "pooler_output") and item.pooler_output is not None:
                return item.pooler_output

            if hasattr(item, "last_hidden_state") and item.last_hidden_state is not None:
                hidden = item.last_hidden_state

                if hidden.ndim == 3:
                    return hidden[:, 0, :]

                return hidden

    raise TypeError(f"Cannot extract tensor feature from output type: {type(outputs)}")


def _safe_normalize(features, dim=-1, eps=1e-8):
    return features / features.norm(dim=dim, keepdim=True).clamp_min(eps)


# =========================
# mask → text
# =========================

def mask_to_text(mask_path):
    if not os.path.exists(mask_path):
        return "background"

    try:
        mask = np.array(Image.open(mask_path))
    except Exception as e:
        warnings.warn(f"Cannot open mask: {mask_path} | reason: {e}")
        return "background"

    if mask.ndim == 3:
        warnings.warn(
            f"Mask looks like RGB image, not index mask: {mask_path}. "
            "Using generic background text."
        )
        return "background"

    labels = np.unique(mask).astype(int)

    classes = []

    for label_id in labels:
        if label_id == 0:
            continue

        if 0 <= label_id < len(CLASS_NAMES):
            classes.append(CLASS_NAMES[label_id])

    classes = list(dict.fromkeys(classes))

    if len(classes) == 0:
        return "background"

    return ", ".join(classes)


# =========================
# collect pairs
# =========================

def collect_image_pairs(real_dir, gen_dir):
    real_paths = []
    gen_paths = []

    if not os.path.exists(real_dir):
        raise FileNotFoundError(f"real_dir not found: {real_dir}")

    if not os.path.exists(gen_dir):
        raise FileNotFoundError(f"gen_dir not found: {gen_dir}")

    files = [
        f for f in os.listdir(real_dir)
        if _is_image_file(f)
    ]

    files = sorted(files, key=_natural_key)

    for f in files:
        rp = os.path.join(real_dir, f)
        gp = os.path.join(gen_dir, f)

        if not os.path.exists(gp):
            continue

        if not _is_valid_image(rp):
            continue

        if not _is_valid_image(gp):
            continue

        real_paths.append(rp)
        gen_paths.append(gp)

    return real_paths, gen_paths


# =========================
# Metrics
# =========================

class ImageMetrics:

    def __init__(self, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device

        print("Running metrics on", self.device)

        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)

        self.lpips = LearnedPerceptualImagePatchSimilarity(
            net_type="alex"
        ).to(self.device)

        self.fid = FrechetInceptionDistance(
            feature=2048,
            normalize=True
        ).to(self.device)

        self.clip_score = CLIPScore(
            model_name_or_path="openai/clip-vit-base-patch32"
        ).to(self.device)

        self.clip_model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        ).to(self.device)

        self.clip_processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

        self.clip_model.eval()

        self.blip_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

        self.blip_model = BlipModel.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(self.device)

        self.blip_model.eval()

        self.niqe = pyiqa.create_metric("niqe").to(self.device)

        self.fid_transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
        ])

    # =========================
    # CLIP semantic consistency
    # =========================

    def semantic_consistency(self, image, text):
        inputs = self.clip_processor(
            text=[text],
            images=image,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        outputs = self.clip_model(**inputs)

        image_embeds = outputs.image_embeds
        text_embeds = outputs.text_embeds

        image_embeds = _safe_normalize(image_embeds)
        text_embeds = _safe_normalize(text_embeds)

        sim = F.cosine_similarity(image_embeds, text_embeds, dim=-1)

        return sim.item()

    # =========================
    # BLIP image-image similarity
    # =========================

    def blip_image_similarity(self, real_img, gen_img):
        real_inputs = self.blip_processor(
            images=real_img,
            return_tensors="pt"
        ).to(self.device)

        gen_inputs = self.blip_processor(
            images=gen_img,
            return_tensors="pt"
        ).to(self.device)

        # transformers 不同版本下 get_image_features 的返回类型不完全一样。
        # 这里先用 get_image_features；如果不可用或返回异常，再 fallback 到 vision_model。
        try:
            real_outputs = self.blip_model.get_image_features(**real_inputs)
            gen_outputs = self.blip_model.get_image_features(**gen_inputs)
        except Exception:
            real_outputs = self.blip_model.vision_model(
                pixel_values=real_inputs["pixel_values"]
            )
            gen_outputs = self.blip_model.vision_model(
                pixel_values=gen_inputs["pixel_values"]
            )

        real_feat = _extract_feature_tensor(real_outputs)
        gen_feat = _extract_feature_tensor(gen_outputs)

        real_feat = _safe_normalize(real_feat)
        gen_feat = _safe_normalize(gen_feat)

        sim = F.cosine_similarity(real_feat, gen_feat, dim=-1)

        return sim.mean().item()

    # =========================
    # compute metrics
    # =========================

    def compute(self, real_dir, gen_dir, mask_dir, dataset_name="dataset"):
        print("\nComputing metrics for", dataset_name)

        real_paths, gen_paths = collect_image_pairs(real_dir, gen_dir)

        print("Found paired images:", len(real_paths))

        self.fid.reset()

        psnr_scores = []
        ssim_scores = []
        lpips_scores = []
        niqe_scores = []
        clip_scores = []
        semantic_scores = []
        blip_scores = []

        bad_images = 0
        valid_images = 0

        metric_failures = {
            "PSNR": 0,
            "SSIM": 0,
            "LPIPS": 0,
            "NIQE": 0,
            "CLIPScore": 0,
            "SemanticConsistency": 0,
            "BLIPSimilarity": 0,
            "FIDUpdate": 0,
        }

        if len(real_paths) == 0:
            raise RuntimeError(
                f"No paired images found between:\n"
                f"real_dir = {real_dir}\n"
                f"gen_dir = {gen_dir}"
            )

        with torch.no_grad():
            for rp, gp in tqdm(
                list(zip(real_paths, gen_paths)),
                total=len(real_paths)
            ):
                name = os.path.basename(rp)
                mask_path = os.path.join(mask_dir, name)

                try:
                    text = mask_to_text(mask_path)

                    real_img = _load_image(rp)
                    gen_img = _load_image(gp)

                    real_tensor = _to_tensor(real_img).unsqueeze(0).to(self.device)
                    gen_tensor = _to_tensor(gen_img).unsqueeze(0).to(self.device)

                    real_tensor = _resize_if_small(real_tensor)
                    gen_tensor = _resize_if_small(gen_tensor)

                    if gen_tensor.std() < 1e-6:
                        raise ValueError("constant generated image")

                    valid_images += 1

                except Exception as e:
                    bad_images += 1
                    print("Skipping unreadable image:", name, "| reason:", str(e))
                    continue

                # FID 独立更新。不要因为 BLIP/CLIP 失败导致 FID 没样本。
                try:
                    real_fid = self.fid_transform(real_img).unsqueeze(0).to(self.device)
                    gen_fid = self.fid_transform(gen_img).unsqueeze(0).to(self.device)

                    self.fid.update(real_fid, real=True)
                    self.fid.update(gen_fid, real=False)

                except Exception as e:
                    metric_failures["FIDUpdate"] += 1
                    print("FID update failed:", name, "| reason:", str(e))

                try:
                    psnr_scores.append(
                        self.psnr(gen_tensor, real_tensor).item()
                    )
                except Exception as e:
                    metric_failures["PSNR"] += 1
                    print("PSNR failed:", name, "| reason:", str(e))

                try:
                    ssim_scores.append(
                        self.ssim(gen_tensor, real_tensor).item()
                    )
                except Exception as e:
                    metric_failures["SSIM"] += 1
                    print("SSIM failed:", name, "| reason:", str(e))

                try:
                    lpips_gen = _to_lpips_input(gen_tensor)
                    lpips_real = _to_lpips_input(real_tensor)

                    lpips_scores.append(
                        self.lpips(lpips_gen, lpips_real).item()
                    )
                except Exception as e:
                    metric_failures["LPIPS"] += 1
                    print("LPIPS failed:", name, "| reason:", str(e))

                try:
                    niqe_scores.append(
                        self.niqe(gen_tensor).item()
                    )
                except Exception as e:
                    metric_failures["NIQE"] += 1
                    print("NIQE failed:", name, "| reason:", str(e))

                try:
                    clip_img = _to_clipscore_image(gen_tensor)
                    clip_scores.append(
                        self.clip_score(clip_img, [text]).item()
                    )
                except Exception as e:
                    metric_failures["CLIPScore"] += 1
                    print("CLIPScore failed:", name, "| reason:", str(e))

                try:
                    semantic_scores.append(
                        self.semantic_consistency(gen_img, text)
                    )
                except Exception as e:
                    metric_failures["SemanticConsistency"] += 1
                    print("SemanticConsistency failed:", name, "| reason:", str(e))

                try:
                    blip_scores.append(
                        self.blip_image_similarity(real_img, gen_img)
                    )
                except Exception as e:
                    metric_failures["BLIPSimilarity"] += 1
                    print("BLIPSimilarity failed:", name, "| reason:", str(e))

        def stats(arr):
            if len(arr) == 0:
                return np.nan, np.nan

            arr = np.array(arr, dtype=np.float64)

            return round(float(arr.mean()), 4), round(float(arr.std()), 4)

        psnr_m, psnr_s = stats(psnr_scores)
        ssim_m, ssim_s = stats(ssim_scores)
        lpips_m, lpips_s = stats(lpips_scores)
        niqe_m, niqe_s = stats(niqe_scores)
        sem_m, sem_s = stats(semantic_scores)
        clip_m, clip_s = stats(clip_scores)
        blip_m, blip_s = stats(blip_scores)

        if valid_images > 1 and metric_failures["FIDUpdate"] < valid_images:
            try:
                fid_score = self.fid.compute().item()
                fid_score = round(float(fid_score), 4)
            except Exception as e:
                print("FID compute failed:", str(e))
                fid_score = np.nan
        else:
            print(
                "FID skipped: need more than one valid real/fake sample. "
                f"valid_images={valid_images}, FIDUpdate_failures={metric_failures['FIDUpdate']}"
            )
            fid_score = np.nan

        print("\nValid images:", valid_images)
        print("Bad images skipped:", bad_images)
        print("Metric failures:", metric_failures)

        results = {
            "PSNR_mean": psnr_m,
            "PSNR_std": psnr_s,
            "PSNR_count": len(psnr_scores),

            "SSIM_mean": ssim_m,
            "SSIM_std": ssim_s,
            "SSIM_count": len(ssim_scores),

            "LPIPS_mean": lpips_m,
            "LPIPS_std": lpips_s,
            "LPIPS_count": len(lpips_scores),

            "NIQE_mean": niqe_m,
            "NIQE_std": niqe_s,
            "NIQE_count": len(niqe_scores),

            "SemanticConsistency_mean": sem_m,
            "SemanticConsistency_std": sem_s,
            "SemanticConsistency_count": len(semantic_scores),

            "CLIPScore_mean": clip_m,
            "CLIPScore_std": clip_s,
            "CLIPScore_count": len(clip_scores),

            "BLIPSimilarity_mean": blip_m,
            "BLIPSimilarity_std": blip_s,
            "BLIPSimilarity_count": len(blip_scores),

            "FID": fid_score,

            "valid_images": valid_images,
            "bad_images": bad_images,

            "PSNR_failures": metric_failures["PSNR"],
            "SSIM_failures": metric_failures["SSIM"],
            "LPIPS_failures": metric_failures["LPIPS"],
            "NIQE_failures": metric_failures["NIQE"],
            "CLIPScore_failures": metric_failures["CLIPScore"],
            "SemanticConsistency_failures": metric_failures["SemanticConsistency"],
            "BLIPSimilarity_failures": metric_failures["BLIPSimilarity"],
            "FIDUpdate_failures": metric_failures["FIDUpdate"],
        }

        return results