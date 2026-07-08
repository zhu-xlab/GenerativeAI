import os
import torch
import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm

import torch.nn.functional as F
from torchvision import transforms

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.multimodal.clip_score import CLIPScore

from transformers import BlipProcessor, BlipModel

import pyiqa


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


def collect_image_pairs(real_dir, gen_dir, metadata_df):
    real_paths = []
    gen_paths = []
    captions = []

    for _, row in metadata_df.iterrows():

        img_name = row["image_filename"]

        real_path = os.path.join(real_dir, img_name)
        gen_path = os.path.join(gen_dir, img_name)

        if not os.path.exists(gen_path):

            base = os.path.splitext(img_name)[0]

            for ext in [".png", ".jpg", ".jpeg"]:

                test = os.path.join(gen_dir, base + ext)

                if os.path.exists(test):
                    gen_path = test
                    break

        if os.path.exists(real_path) and os.path.exists(gen_path):

            real_paths.append(real_path)
            gen_paths.append(gen_path)

            if "caption" in row:
                captions.append(row["caption"])
            else:
                captions.append("")

    return real_paths, gen_paths, captions


class ImageMetrics:

    def __init__(self, device=None):

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device

        print(f"Metrics running on {self.device}")

        self.fid = FrechetInceptionDistance(
            feature=2048,
            normalize=True
        ).to(self.device)

        self.clip_score = CLIPScore(
            model_name_or_path="openai/clip-vit-base-patch32"
        ).to(self.device)

        print("Loading BLIP model...")

        self.blip_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

        self.blip_model = BlipModel.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(self.device)

        self.blip_model.eval()

        print("Loading NIQE / BRISQUE...")

        self.niqe = pyiqa.create_metric("niqe").to(self.device)
        self.brisque = pyiqa.create_metric("brisque").to(self.device)

        self.fid_transform = transforms.Compose(
            [
                transforms.Resize((299, 299)),
                transforms.ToTensor(),
            ]
        )
    def compute(
        self,
        real_dir,
        gen_dir,
        metadata_df,
        dataset_name="dataset",
    ):

        print(f"\nComputing metrics for {dataset_name}")

        real_paths, gen_paths, captions = collect_image_pairs(
            real_dir,
            gen_dir,
            metadata_df
        )

        if len(real_paths) == 0:
            raise ValueError("No valid image pairs found")

        blip_scores = []
        niqe_scores = []
        brisque_scores = []
        clip_scores = []

        with torch.no_grad():

            for rp, gp, cap in tqdm(
                zip(real_paths, gen_paths, captions),
                total=len(real_paths),
            ):

                real_img = _load_image(rp)
                gen_img = _load_image(gp)

                # ---------------- FID ----------------

                real_tensor = self.fid_transform(real_img).unsqueeze(0).to(self.device)
                gen_tensor = self.fid_transform(gen_img).unsqueeze(0).to(self.device)

                self.fid.update(real_tensor, real=True)
                self.fid.update(gen_tensor, real=False)

                # ---------------- BLIP similarity ----------------

                real_inputs = self.blip_processor(
                    images=real_img,
                    return_tensors="pt"
                ).to(self.device)

                gen_inputs = self.blip_processor(
                    images=gen_img,
                    return_tensors="pt"
                ).to(self.device)

                real_feat = self.blip_model.get_image_features(**real_inputs)
                gen_feat = self.blip_model.get_image_features(**gen_inputs)

                sim = F.cosine_similarity(real_feat, gen_feat).item()

                blip_scores.append(sim)

                # ---------------- NIQE ----------------

                gen_tensor = _to_tensor(gen_img).unsqueeze(0).to(self.device)
                gen_tensor = _resize_if_small(gen_tensor)

                niqe_scores.append(
                    self.niqe(gen_tensor).item()
                )

                # ---------------- BRISQUE ----------------

                brisque_scores.append(
                    self.brisque(gen_tensor).item()
                )

                # ---------------- CLIPScore ----------------

                clip_tensor = transforms.Compose([
                    transforms.Resize((224,224)),
                    transforms.ToTensor()
                ])(gen_img).unsqueeze(0).to(self.device)

                clip_score = self.clip_score(
                    clip_tensor,
                    [cap]
                ).item()

                clip_scores.append(clip_score)

        fid_score = self.fid.compute().item()

        # convert to numpy
        blip_scores = np.array(blip_scores)
        niqe_scores = np.array(niqe_scores)
        brisque_scores = np.array(brisque_scores)
        clip_scores = np.array(clip_scores)

        results = {

            "FID": fid_score,

            "BLIP_mean": float(np.mean(blip_scores)),
            "BLIP_std": float(np.std(blip_scores)),
            "BLIP_var": float(np.var(blip_scores)),

            "NIQE_mean": float(np.mean(niqe_scores)),
            "NIQE_std": float(np.std(niqe_scores)),
            "NIQE_var": float(np.var(niqe_scores)),

            "BRISQUE_mean": float(np.mean(brisque_scores)),
            "BRISQUE_std": float(np.std(brisque_scores)),
            "BRISQUE_var": float(np.var(brisque_scores)),

            "CLIPScore_mean": float(np.mean(clip_scores)),
            "CLIPScore_std": float(np.std(clip_scores)),
            "CLIPScore_var": float(np.var(clip_scores)),
        }

        return results