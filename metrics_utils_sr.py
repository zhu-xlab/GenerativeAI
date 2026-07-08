import os
import torch
import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm

import torch.nn.functional as F
from torchvision import transforms

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

import pyiqa


# =========================
# BASIC UTILS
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


# =========================
# PSNR
# =========================
def compute_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


# =========================
# SSIM
# =========================
def compute_ssim(img1, img2):
    from torchmetrics.functional import structural_similarity_index_measure
    return structural_similarity_index_measure(
        img1.unsqueeze(0),
        img2.unsqueeze(0),
        data_range=1.0
    )


# =========================
# SAM（遥感核心指标）
# =========================
def compute_sam(img1, img2):
    # (C,H,W)
    img1 = img1.view(img1.shape[0], -1)
    img2 = img2.view(img2.shape[0], -1)

    dot = torch.sum(img1 * img2, dim=0)
    norm1 = torch.norm(img1, dim=0)
    norm2 = torch.norm(img2, dim=0)

    cos = dot / (norm1 * norm2 + 1e-8)
    cos = torch.clamp(cos, -1, 1)

    angle = torch.acos(cos)

    return torch.mean(angle)


# =========================
# PAIR COLLECTION
# =========================
def collect_image_pairs(real_dir, gen_dir):

    real_paths = []
    gen_paths = []

    for f in os.listdir(real_dir):

        real_path = os.path.join(real_dir, f)

        base = os.path.splitext(f)[0]

        gen_path = None

        for ext in [".png", ".jpg", ".jpeg"]:
            test = os.path.join(gen_dir, base + ext)
            if os.path.exists(test):
                gen_path = test
                break

        if gen_path is not None:
            real_paths.append(real_path)
            gen_paths.append(gen_path)

    return real_paths, gen_paths


# =========================
# MAIN CLASS
# =========================
class ImageMetrics:

    def __init__(self, device=None):

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device

        print(f"Metrics running on {self.device}")

        # FID
        self.fid = FrechetInceptionDistance(
            feature=2048,
            normalize=True
        ).to(self.device)

        # LPIPS
        self.lpips = LearnedPerceptualImagePatchSimilarity(
            net_type="alex"
        ).to(self.device)

        # NIQE
        self.niqe = pyiqa.create_metric("niqe").to(self.device)

        self.fid_transform = transforms.Compose(
            [
                transforms.Resize((299, 299)),
                transforms.ToTensor(),
            ]
        )

    # =========================
    # COMPUTE
    # =========================
    def compute(
        self,
        real_dir,
        gen_dir,
        dataset_name="dataset",
    ):

        print(f"\nComputing metrics for {dataset_name}")

        real_paths, gen_paths = collect_image_pairs(
            real_dir,
            gen_dir,
        )

        if len(real_paths) == 0:
            raise ValueError("No valid image pairs found")

        psnr_list = []
        ssim_list = []
        sam_list = []
        lpips_list = []
        niqe_list = []

        with torch.no_grad():

            for rp, gp in tqdm(zip(real_paths, gen_paths), total=len(real_paths)):

                real_img = _load_image(rp)
                gen_img = _load_image(gp)

                real_tensor = _to_tensor(real_img).to(self.device)
                gen_tensor = _to_tensor(gen_img).to(self.device)

                # resize统一
                gen_tensor = _resize_if_small(gen_tensor)
                real_tensor = _resize_if_small(real_tensor)

                # ---------------- PSNR ----------------
                psnr_list.append(
                    compute_psnr(gen_tensor, real_tensor).item()
                )

                # ---------------- SSIM ----------------
                ssim_list.append(
                    compute_ssim(gen_tensor, real_tensor).item()
                )

                # ---------------- SAM ----------------
                sam_list.append(
                    compute_sam(gen_tensor, real_tensor).item()
                )

                # ---------------- LPIPS ----------------
                lpips_list.append(
                    self.lpips(
                        gen_tensor.unsqueeze(0),
                        real_tensor.unsqueeze(0)
                    ).item()
                )

                # ---------------- NIQE ----------------
                niqe_list.append(
                    self.niqe(gen_tensor.unsqueeze(0)).item()
                )

                # ---------------- FID ----------------
                real_fid = self.fid_transform(real_img).unsqueeze(0).to(self.device)
                gen_fid = self.fid_transform(gen_img).unsqueeze(0).to(self.device)

                self.fid.update(real_fid, real=True)
                self.fid.update(gen_fid, real=False)

        fid_score = self.fid.compute().item()

        results = {

            "PSNR_mean": float(np.mean(psnr_list)),
            "PSNR_std": float(np.std(psnr_list)),

            "SSIM_mean": float(np.mean(ssim_list)),
            "SSIM_std": float(np.std(ssim_list)),

            "SAM_mean": float(np.mean(sam_list)),
            "SAM_std": float(np.std(sam_list)),

            "LPIPS_mean": float(np.mean(lpips_list)),
            "LPIPS_std": float(np.std(lpips_list)),

            "NIQE_mean": float(np.mean(niqe_list)),
            "NIQE_std": float(np.std(niqe_list)),

            "FID": fid_score,
        }

        return results