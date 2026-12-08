"""T2I benchmark metrics: FID with paired bootstrap 95% CI, KID, BLIP,
NIQE, BRISQUE, and RemoteCLIPScore.

Compatible API:
    m = ImageMetrics(device='cuda')
    result = m.compute(real_dir, gen_dir, metadata_df, dataset_name='RSICD')

Dependencies: pip install torch torchvision torchmetrics torch-fidelity \
    open-clip-torch huggingface-hub transformers pyiqa pillow pandas scipy tqdm

Images must match by image_filename (extension-only changes are allowed). Use a
fixed, identical set of samples across models. Confidence intervals quantify
sample selection variability, NOT FID's finite-sample bias.

RemoteCLIPScore = 100 * max(0, cosine(image, caption)); it is NOT the original
CLIPScore and results must be recomputed for every model. RemoteCLIP has potential
training/evaluation overlap with RSICD: disclose this in the paper.
"""
from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


def _natural_key(value):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', str(value))]


def _resolve_img(directory, filename):
    """Exact filename preferred, with a deterministic, case-insensitive stem fallback."""
    directory = Path(directory)
    direct = directory / str(filename)
    if direct.is_file():
        return direct
    base = Path(str(filename)).stem.lower()
    matches = sorted((p for p in directory.iterdir()
                      if p.is_file() and p.suffix.lower() in IMG_EXTS
                      and p.stem.lower() == base and not p.name.startswith('._')),
                     key=lambda p: _natural_key(p.name))
    if len(matches) > 1:
        raise ValueError(f'Ambiguous stem {base!r} in {directory}: {matches}')
    return matches[0] if matches else None


def collect_image_pairs(real_dir, gen_dir, metadata_df):
    """Return matching real/gen paths and captions, preserving metadata row order."""
    if not {'image_filename', 'caption'}.issubset(metadata_df.columns):
        raise ValueError('metadata_df must have image_filename and caption columns')
    if not Path(real_dir).is_dir() or not Path(gen_dir).is_dir():
        raise FileNotFoundError('real_dir and gen_dir must both exist')
    names = metadata_df['image_filename'].astype(str).tolist()
    if len(set(names)) != len(names):
        raise ValueError('Duplicate image_filename in metadata_df; specify exactly one caption per image')
    real_paths, gen_paths, captions = [], [], []
    missing = []
    for _, row in metadata_df.iterrows():
        name = str(row['image_filename'])
        rp, gp = _resolve_img(real_dir, name), _resolve_img(gen_dir, name)
        if rp is None or gp is None:
            missing.append(name)
            continue
        caption = row['caption']
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f'Empty caption for {name}')
        real_paths.append(str(rp))
        gen_paths.append(str(gp))
        captions.append(caption)
    if missing:
        warnings.warn(f'{len(missing)} unmatched images: {missing[:8]}')
    return real_paths, gen_paths, captions


def _features(fid_extractor, img, device):
    """Match the old module's 299x299 RGB input to Inception."""
    from torchvision import transforms
    t = transforms.Compose([transforms.Resize((299, 299)), transforms.PILToTensor()])(img)
    return fid_extractor(t.unsqueeze(0).to(device)).reshape(1, -1).float().cpu()


def _fid_features(real, fake):
    """Exact empirical FID via an n_real x n_fake cross-Gram singular spectrum.

    Computes tr(sqrt(Cr^0.5 Cf Cr^0.5)) from singular values of centered
    feature cross product. For N << 2048, faster than 2048x2048 sqrtm.
    """
    x, y = torch.as_tensor(real, dtype=torch.float64), torch.as_tensor(fake, dtype=torch.float64)
    if len(x) < 2 or len(y) < 2:
        return float('nan')
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    mean_delta = ((mx - my) ** 2).sum()
    trace_x = xc.square().sum() / (len(x) - 1)
    trace_y = yc.square().sum() / (len(y) - 1)
    # Cross Gram may be N x N; use available GPU to accelerate large bootstrap.
    gram = (xc @ yc.T) / np.sqrt((len(x) - 1) * (len(y) - 1))
    cross = torch.linalg.svdvals(gram).sum()
    return float(torch.clamp(mean_delta + trace_x + trace_y - 2 * cross, min=0).item())


def _kid_one(x, y):
    """Unbiased polynomial-kernel MMD^2, same kernel convention as TorchMetrics."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2 or len(y) < 2:
        return float('nan')
    gamma = 1.0 / x.shape[1]
    kxx = (x @ x.T * gamma + 1) ** 3
    kyy = (y @ y.T * gamma + 1) ** 3
    kxy = (x @ y.T * gamma + 1) ** 3
    m, n = len(x), len(y)
    return float(((kxx.sum() - np.trace(kxx)) / (m * (m - 1)))
                 + ((kyy.sum() - np.trace(kyy)) / (n * (n - 1)))
                 - 2 * kxy.mean())


def _kid_subsets(x, y, n_subsets, subset_size, rng):
    size = min(int(subset_size), len(x), len(y))
    if size < 2:
        return float('nan'), float('nan')
    scores = [_kid_one(x[rng.choice(len(x), size, replace=False)],
                       y[rng.choice(len(y), size, replace=False)])
              for _ in range(int(n_subsets))]
    return float(np.mean(scores)), float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0


def _fid_bootstrap_ci(x, y, n_boot, seed, confidence=0.95, paired=True):
    """Percentile bootstrap. Resample paired case IDs if paired=True."""
    if n_boot < 2:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    vals = []
    for _ in tqdm(range(n_boot), desc='FID bootstrap', leave=False):
        ix = rng.integers(0, len(x), size=len(x))
        iy = ix if paired and len(x) == len(y) else rng.integers(0, len(y), size=len(y))
        vals.append(_fid_features(x[ix], y[iy]))
    a = (1 - confidence) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1-a))


def _stats(scores):
    if len(scores) == 0:
        return float('nan'), float('nan')
    return float(np.mean(scores)), float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0


def _feature_tensor(output):
    if torch.is_tensor(output):
        return output
    for name in ('image_embeds', 'pooler_output', 'last_hidden_state'):
        x = getattr(output, name, None)
        if torch.is_tensor(x):
            return x[:, 0] if x.ndim == 3 else x
    if isinstance(output, (list, tuple)):
        return _feature_tensor(output[0])
    raise TypeError(f'Unrecognized BLIP output: {type(output)}')


class ImageMetrics:
    def __init__(self, device=None, remoteclip_arch='ViT-B-32',
                 remoteclip_checkpoint=None, fid_feature=2048,
                 kid_subsets=100, kid_subset_size=100, fid_bootstrap=100,
                 seed=2026, include_blip=True, include_iqa=True):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.kid_subsets, self.kid_subset_size = kid_subsets, kid_subset_size
        self.fid_bootstrap, self.seed = fid_bootstrap, seed
        self.include_blip, self.include_iqa = include_blip, include_iqa
        from torchmetrics.image.fid import FrechetInceptionDistance
        self.inception = FrechetInceptionDistance(feature=fid_feature, normalize=False).inception.to(self.device).eval()

        # Load the OFFICIAL OpenCLIP-compatible RemoteCLIP checkpoint. Do not
        # silently substitute ordinary CLIP if loading fails.
        import open_clip
        from huggingface_hub import hf_hub_download
        if remoteclip_checkpoint is None:
            remoteclip_checkpoint = hf_hub_download(
                repo_id='chendelong/RemoteCLIP', filename=f'RemoteCLIP-{remoteclip_arch}.pt')
        self.remoteclip, _, self.remoteclip_preprocess = open_clip.create_model_and_transforms(remoteclip_arch)
        checkpoint = torch.load(remoteclip_checkpoint, map_location='cpu', weights_only=True)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            checkpoint = checkpoint['state_dict']
        if any(k.startswith('module.') for k in checkpoint):
            checkpoint = {k.removeprefix('module.'): v for k, v in checkpoint.items()}
        self.remoteclip.load_state_dict(checkpoint, strict=True)
        self.remoteclip.to(self.device).eval()
        self.remoteclip_tokenizer = open_clip.get_tokenizer(remoteclip_arch)

        if include_blip:
            from transformers import BlipProcessor, BlipModel
            self.blip_processor = BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-base')
            self.blip = BlipModel.from_pretrained('Salesforce/blip-image-captioning-base').to(self.device).eval()
        if include_iqa:
            import pyiqa
            self.niqe = pyiqa.create_metric('niqe').to(self.device)
            self.brisque = pyiqa.create_metric('brisque').to(self.device)

    @torch.inference_mode()
    def _blip_similarity(self, real, gen):
        def embed(img):
            inp = self.blip_processor(images=img, return_tensors='pt').to(self.device)
            try:
                feat = self.blip.get_image_features(**inp)
            except (AttributeError, TypeError):
                feat = self.blip.vision_model(pixel_values=inp['pixel_values'])
            return F.normalize(_feature_tensor(feat), dim=-1)
        return float((embed(real) * embed(gen)).sum(-1).mean())

    @torch.inference_mode()
    def _remoteclip_score(self, image, caption):
        img = self.remoteclip_preprocess(image).unsqueeze(0).to(self.device)
        tokens = self.remoteclip_tokenizer([caption]).to(self.device)
        a = F.normalize(self.remoteclip.encode_image(img).float(), dim=-1)
        b = F.normalize(self.remoteclip.encode_text(tokens).float(), dim=-1)
        return float((100.0 * (a * b).sum(-1).clamp(min=0)).mean())

    @torch.inference_mode()
    def compute(self, real_dir, gen_dir, metadata_df, dataset_name='dataset'):
        pairs = collect_image_pairs(real_dir, gen_dir, metadata_df)
        real_paths, gen_paths, captions = pairs
        if len(real_paths) < 3:
            raise ValueError('At least 3 valid paired image samples are required')
        reals, fakes = [], []
        blip, niqe, brisque, remote = [], [], [], []
        errors = []
        from torchvision.transforms.functional import to_tensor
        for rp, gp, caption in tqdm(zip(real_paths, gen_paths, captions),
                                    total=len(real_paths), desc=f'T2I {dataset_name}'):
            try:
                with Image.open(rp) as src:
                    real = src.convert('RGB')
                with Image.open(gp) as src:
                    gen = src.convert('RGB')
                reals.append(_features(self.inception, real, self.device).numpy().ravel())
                fakes.append(_features(self.inception, gen, self.device).numpy().ravel())
                remote.append(self._remoteclip_score(gen, caption))
                if self.include_blip:
                    blip.append(self._blip_similarity(real, gen))
                if self.include_iqa:
                    tensor = to_tensor(gen).unsqueeze(0).to(self.device)
                    if min(tensor.shape[-2:]) < 256:
                        tensor = F.interpolate(tensor, size=(256, 256), mode='bilinear', align_corners=False)
                    niqe.append(float(self.niqe(tensor)))
                    brisque.append(float(self.brisque(tensor)))
            except Exception as e:
                raise RuntimeError(f'Metric extraction failed for {gp}: {e}') from e
        reals = np.asarray(reals, dtype=np.float64)
        fakes = np.asarray(fakes, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        fid = _fid_features(reals, fakes)
        low, high = _fid_bootstrap_ci(reals, fakes, int(self.fid_bootstrap), self.seed)
        km, ks = _kid_subsets(reals, fakes, self.kid_subsets, self.kid_subset_size, rng)
        bm, bs = _stats(blip); nm, ns = _stats(niqe); qm, qs = _stats(brisque)
        rm, rs = _stats(remote)
        return dict(dataset_name=dataset_name, valid_images=len(reals),
                    FID=fid, FID_ci95_low=low, FID_ci95_high=high,
                    FID_bootstrap_repeats=self.fid_bootstrap,
                    KID_mean=km, KID_std=ks,
                    KID_x1000_mean=1000*km, KID_x1000_std=1000*ks,
                    KID_subset_size=min(self.kid_subset_size, len(reals)),
                    KID_subsets=self.kid_subsets,
                    BLIP_mean=bm, BLIP_std=bs,
                    NIQE_mean=nm, NIQE_std=ns,
                    BRISQUE_mean=qm, BRISQUE_std=qs,
                    RemoteCLIPScore_mean=rm, RemoteCLIPScore_std=rs,
                    RemoteCLIPScore_definition='100*max(cosine_similarity,0)',
                    sample_ids=[Path(p).stem for p in real_paths])

if __name__ == '__main__':
    import argparse
    import json
    import pandas as pd
    parser = argparse.ArgumentParser(description='T2I: FID CI + KID + RemoteCLIPScore')
    parser.add_argument('--real-dir', required=True)
    parser.add_argument('--gen-dir', required=True)
    parser.add_argument('--metadata-csv', required=True,
                        help='CSV must contain image_filename and caption')
    parser.add_argument('--dataset-name', default='dataset')
    parser.add_argument('--remoteclip-checkpoint', default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--fid-bootstrap', type=int, default=100)
    parser.add_argument('--kid-subsets', type=int, default=100)
    parser.add_argument('--kid-subset-size', type=int, default=100)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--no-blip', action='store_true')
    parser.add_argument('--no-iqa', action='store_true')
    parser.add_argument('--output-json', default=None)
    args = parser.parse_args()
    obj = ImageMetrics(device=args.device, remoteclip_checkpoint=args.remoteclip_checkpoint,
                       fid_bootstrap=args.fid_bootstrap,
                       kid_subsets=args.kid_subsets, kid_subset_size=args.kid_subset_size,
                       seed=args.seed, include_blip=not args.no_blip,
                       include_iqa=not args.no_iqa)
    results = obj.compute(args.real_dir, args.gen_dir,
                          pd.read_csv(args.metadata_csv), args.dataset_name)
    def safe_json(v):
        if isinstance(v, float) and not np.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: safe_json(x) for k, x in v.items()}
        if isinstance(v, list):
            return [safe_json(x) for x in v]
        return v
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(safe_json(results), indent=2), encoding='utf-8')
    print(json.dumps(safe_json({k: v for k, v in results.items() if k != 'sample_ids'}), indent=2))
