"""Super-resolution metrics for both Sentinel-2 10m->2.5m and 40m->10m.

Preserves the old call:
    metric = ImageMetrics(device='cuda')
    result = metric.compute(real_dir, gen_dir, dataset_name='S2 10m->2.5m')

Metrics: PSNR, SSIM, NIQE, LPIPS, SAM [radians], FID (legacy, optional),
NEW ERGAS (lower is better), NEW EdgeF1 (higher is better).

Bicubic baseline utility:
    generate_bicubic_baseline(lr_dir, out_dir, scale_factor=4)

EDSR and SwinIR are *models*, not metrics. Run/train both on matched S2
benchmark data and pass their generated HR directories to compute().

IMPORTANT: This interface treats PNG/JPEG as RGB [0,1]. ERGAS/SAM computed on
these 3 RGB channels are NOT multispectral S2 spectral fidelity. To claim
multispectral measurements, use raw aligned calibrated band arrays with a
multispectral-aware loader and identical band normalization across models.

Install: pip install torch torchvision torchmetrics torch-fidelity pyiqa \
    pillow scipy opencv-python numpy tqdm
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def _natural_key(p):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', str(p))]


def _index(directory):
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths = {}
    for p in sorted(root.iterdir(), key=lambda p: _natural_key(p.name)):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(('._', '.')):
            if p.stem.lower() in paths:
                raise ValueError(f'Duplicate image stem in {root}: {p.stem}')
            paths[p.stem.lower()] = p
    return paths


def collect_image_pairs(real_dir, gen_dir):
    real, gen = _index(real_dir), _index(gen_dir)
    names = sorted(real.keys() & gen.keys(), key=_natural_key)
    if not names:
        raise ValueError(f'No paired images for {real_dir} and {gen_dir}')
    if len(names) != len(real):
        warnings.warn(f'{len(names)}/{len(real)} HR reference images have output matches')
    return [str(real[n]) for n in names], [str(gen[n]) for n in names]


def compute_psnr(fake, real, data_range=1.0):
    mse = torch.mean((fake - real).square())
    if mse.item() == 0:
        return float('inf')
    return float(10 * torch.log10((data_range**2) / mse))


def compute_ssim(fake, real):
    from torchmetrics.functional.image import structural_similarity_index_measure
    if fake.ndim == 3:
        fake, real = fake.unsqueeze(0), real.unsqueeze(0)
    return float(structural_similarity_index_measure(fake, real, data_range=1.0))


def compute_sam(fake, real, eps=1e-8):
    """Mean spectral angle in RADIANS for each pixel (over available bands)."""
    if fake.shape != real.shape or fake.ndim != 3:
        raise ValueError('SAM requires two equal-shaped (C,H,W) tensors')
    a, b = fake.reshape(fake.shape[0], -1), real.reshape(real.shape[0], -1)
    dot = (a * b).sum(0)
    na, nb = torch.linalg.vector_norm(a, dim=0), torch.linalg.vector_norm(b, dim=0)
    cos = (dot / (na * nb).clamp_min(eps)).clamp(-1, 1)
    both_black = (na <= eps) & (nb <= eps)
    cos[both_black] = 1.0
    return float(torch.acos(cos).mean())


def compute_ergas(fake, real, scale_factor=4, eps=1e-8):
    """ERGAS = (100/r) sqrt(mean_b[(RMSE_b / mean(real_b))^2]).

    All channels use the same [0,1] radiometric scale. If a reference band's
    mean is essentially 0, the metric is undefined, not an arbitrary number.
    """
    if fake.shape != real.shape or fake.ndim != 3:
        raise ValueError('ERGAS requires equal-shaped (C,H,W) tensors')
    if scale_factor <= 0:
        raise ValueError('scale_factor must be positive')
    rmse = ((fake - real).square().mean(dim=(1, 2))).sqrt()
    means = real.mean(dim=(1, 2)).abs()
    if torch.any(means <= eps):
        return float('nan')
    return float((100.0 / scale_factor) * torch.sqrt(((rmse / means) ** 2).mean()))


def compute_edge_f1(fake_rgb, real_rgb, tolerance_px=2,
                    canny_low=100, canny_high=200):
    """Edge F1 with symmetric distance matching, fixed Canny thresholds.

    Inputs uint8 RGB arrays (H,W,3). The reference and generated images MUST
    be pixel-aligned at identical ground sampling distance/resolution.
    """
    a, b = np.asarray(fake_rgb), np.asarray(real_rgb)
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError('EdgeF1 needs aligned uint8 RGB arrays with matching shapes')
    if tolerance_px < 0 or int(tolerance_px) != tolerance_px:
        raise ValueError('tolerance_px must be an integer >= 0')
    a = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), canny_low, canny_high) > 0
    b = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), canny_low, canny_high) > 0
    if not a.any() and not b.any():
        return 1.0
    if not a.any() or not b.any():
        return 0.0
    from scipy.ndimage import distance_transform_edt
    precision = float((distance_transform_edt(~b)[a] <= tolerance_px).mean())
    recall = float((distance_transform_edt(~a)[b] <= tolerance_px).mean())
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0


def _stats(scores):
    if not scores:
        return float('nan'), float('nan')
    return (float(np.mean(scores)), float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0)


def generate_bicubic_baseline(lr_dir, out_dir, scale_factor=4, reference_dir=None,
                              overwrite=False):
    """Generate RGB bicubic SR baseline, using exactly the input LR images.

    With reference_dir the target HR dimensions are taken from ground truth;
    this sets only the OUTPUT SIZE, never copies image content.
    """
    lr = _index(lr_dir)
    hr = _index(reference_dir) if reference_dir is not None else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for stem, path in tqdm(lr.items(), total=len(lr), desc='Bicubic x4'):
        dest = out / f'{stem}.png'
        if dest.exists() and not overwrite:
            continue
        with Image.open(path) as src:
            img = src.convert('RGB')
        if hr is not None:
            if stem not in hr:
                raise FileNotFoundError(f'No HR reference for {stem}')
            with Image.open(hr[stem]) as ref:
                target_size = ref.size
        else:
            target_size = (int(img.width * scale_factor), int(img.height * scale_factor))
        if target_size[0] <= 0 or target_size[1] <= 0:
            raise ValueError(f'Invalid target size for {stem}')
        img.resize(target_size, resample=Image.Resampling.BICUBIC).save(dest)
    return str(out)


class ImageMetrics:
    def __init__(self, device=None, scale_factor=4, edge_tolerance_px=2,
                 canny_low=100, canny_high=200, include_fid=True):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.scale_factor = scale_factor
        self.edge_tolerance_px = edge_tolerance_px
        self.canny_low, self.canny_high = canny_low, canny_high
        self.include_fid = include_fid
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to(self.device).eval()
        import pyiqa
        self.niqe = pyiqa.create_metric('niqe').to(self.device)
        if include_fid:
            from torchmetrics.image.fid import FrechetInceptionDistance
            self.fid = FrechetInceptionDistance(feature=2048, normalize=False).to(self.device)

    @torch.inference_mode()
    def compute(self, real_dir, gen_dir, dataset_name='dataset'):
        from torchvision.transforms.functional import to_tensor, resize, pil_to_tensor
        real_paths, gen_paths = collect_image_pairs(real_dir, gen_dir)
        results = {m: [] for m in ('PSNR', 'SSIM', 'SAM', 'LPIPS', 'NIQE', 'ERGAS', 'EdgeF1')}
        if self.include_fid:
            self.fid.reset()
        for rp, gp in tqdm(zip(real_paths, gen_paths), total=len(real_paths),
                           desc=f'SR {dataset_name}'):
            with Image.open(rp) as src:
                real = src.convert('RGB')
            with Image.open(gp) as src:
                gen = src.convert('RGB')
            if real.size != gen.size:
                raise ValueError(f'Unaligned images {gp}: generated={gen.size}, reference={real.size}. '
                                 'Do not silently resize one image to force shape matching.')
            rt = to_tensor(real).to(self.device)
            gt = to_tensor(gen).to(self.device)
            results['PSNR'].append(compute_psnr(gt, rt))
            results['SSIM'].append(compute_ssim(gt, rt))
            results['SAM'].append(compute_sam(gt, rt))
            results['ERGAS'].append(compute_ergas(gt, rt, self.scale_factor))
            results['EdgeF1'].append(compute_edge_f1(np.asarray(gen), np.asarray(real),
                self.edge_tolerance_px, self.canny_low, self.canny_high))
            results['LPIPS'].append(float(self.lpips(gt.unsqueeze(0), rt.unsqueeze(0))))
            niqe_input = gt.unsqueeze(0)
            if min(gt.shape[1:]) < 256:
                niqe_input = F.interpolate(niqe_input, size=(256, 256), mode='bilinear', align_corners=False)
            results['NIQE'].append(float(self.niqe(niqe_input)))
            if self.include_fid:
                # TorchMetrics Inception handles resizing internally.
                self.fid.update(pil_to_tensor(real).unsqueeze(0).to(self.device), real=True)
                self.fid.update(pil_to_tensor(gen).unsqueeze(0).to(self.device), real=False)
        out = dict(dataset_name=dataset_name, valid_images=len(real_paths),
                   ERGAS_scale_factor=self.scale_factor,
                   EdgeF1_tolerance_px=self.edge_tolerance_px,
                   EdgeF1_canny_thresholds=[self.canny_low, self.canny_high],
                   SAM_unit='radians', evaluated_bands='RGB only')
        for metric, vals in results.items():
            finite = [v for v in vals if np.isfinite(v)]
            avg, std = _stats(finite)
            out[f'{metric}_mean'] = avg
            out[f'{metric}_std'] = std
            out[f'{metric}_count'] = len(finite)
        out['FID'] = float(self.fid.compute()) if self.include_fid and len(real_paths) >= 3 else float('nan')
        return out

if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description='SR metrics and bicubic baseline generator')
    parser.add_argument('--real-dir', default=None)
    parser.add_argument('--gen-dir', default=None)
    parser.add_argument('--dataset-name', default='SR')
    parser.add_argument('--scale-factor', type=int, default=4)
    parser.add_argument('--edge-tolerance', type=int, default=2)
    parser.add_argument('--device', default=None)
    parser.add_argument('--no-fid', action='store_true')
    parser.add_argument('--bicubic-lr-dir', default=None)
    parser.add_argument('--bicubic-out-dir', default=None)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--output-json', default=None)
    args = parser.parse_args()
    if args.bicubic_lr_dir:
        if not args.bicubic_out_dir:
            parser.error('--bicubic-out-dir is required when --bicubic-lr-dir is used')
        print(generate_bicubic_baseline(args.bicubic_lr_dir, args.bicubic_out_dir,
              scale_factor=args.scale_factor, reference_dir=args.real_dir,
              overwrite=args.overwrite))
    else:
        if not args.real_dir or not args.gen_dir:
            parser.error('--real-dir and --gen-dir are required for evaluation')
        obj = ImageMetrics(device=args.device, scale_factor=args.scale_factor,
                           edge_tolerance_px=args.edge_tolerance, include_fid=not args.no_fid)
        results = obj.compute(args.real_dir, args.gen_dir, args.dataset_name)
        safe = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                for k, v in results.items()}
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(safe, indent=2), encoding='utf-8')
        print(json.dumps(safe, indent=2))
