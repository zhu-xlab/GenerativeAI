"""Mask-to-RGB evaluation for EarthSynth and OSM.

Preserves the old call:
    m = ImageMetrics(device='cuda')
    result = m.compute(real_dir, gen_dir, mask_dir, dataset_name='EarthSynth',
                       pred_mask_dir='/path/to/predictions')

Metrics: PSNR, SSIM, NIQE, LPIPS, SemanticConsistency (old CLIP mask-text
metric), plus NEW mIoU and Boundary F1.

CRITICAL: New metrics compare the conditioning index mask to class-ID masks
PREDICTED FROM THE GENERATED RGB images by an independent, validated semantic
segmentation model. Supply pred_mask_dir or segmentation_predictor callable.
Do NOT put the original condition masks in pred_mask_dir: that produces
fraudulent perfect scores. If predictions aren't available, mIoU/BoundaryF1
are NaN, never fabricated.

Prediction masks must contain the SAME ontology/class IDs as condition masks:
EarthSynth original class IDs (0..66); OSM has only its proxy classes
(0 background, 2 grass, 4 road, 6 water, 8 building). The OSM masks were
recovered from OSM-rendered tile colours and are NOT true OSM vector labels.

Install: pip install torch torchvision torchmetrics transformers pyiqa pillow
    scipy numpy tqdm
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from tqdm.auto import tqdm

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}

# This is the exact class ID sequence from the uploaded preparation notebooks.
CLASS_NAMES = [
    'background', 'bare land', 'grass', 'pavement', 'road', 'tree', 'water',
    'agriculture land', 'building', 'forest land', 'barren land', 'urban land',
    'large vehicle', 'swimming pool', 'helicopter', 'bridge', 'plane', 'ship',
    'soccer ball field', 'basketball court', 'ground track field',
    'small vehicle', 'baseball diamond', 'tennis court', 'roundabout',
    'storage tank', 'harbor', 'container crane', 'airport', 'helipad', 'chimney',
    'expressway service area', 'expressway toll station', 'dam', 'golf field',
    'overpass', 'stadium', 'train station', 'vehicle', 'windmill', 'A220', 'A321',
    'A330', 'A350', 'ARJ21', 'Boeing737', 'Boeing747', 'Boeing777', 'Boeing787',
    'bus', 'C919', 'cargo truck', 'dry cargo ship', 'dump truck',
    'engineering ship', 'excavator', 'fishing boat', 'intersection',
    'liquid cargo ship', 'motorboat', 'passenger ship', 'tractor', 'trailer',
    'truck tractor', 'tugboat', 'van', 'warship'
]
OSM_PROXY_IDS = (0, 2, 4, 6, 8)


def _natural_key(p):
    return [int(k) if k.isdigit() else k.lower() for k in re.split(r'(\d+)', str(p))]


def _image_index(directory):
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(root)
    result = {}
    for p in sorted(root.iterdir(), key=lambda p: _natural_key(p.name)):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(('._', '.')):
            k = p.stem.lower()
            if k in result:
                raise ValueError(f'Duplicate/ambiguous image stem {k} in {root}')
            result[k] = p
    return result


def collect_image_pairs(real_dir, gen_dir):
    reals, gens = _image_index(real_dir), _image_index(gen_dir)
    common = sorted(reals.keys() & gens.keys(), key=_natural_key)
    if not common:
        raise ValueError(f'No matching images: {real_dir} vs {gen_dir}')
    if len(common) < len(reals):
        warnings.warn(f'Only {len(common)}/{len(reals)} real images have generated matches')
    return [str(reals[k]) for k in common], [str(gens[k]) for k in common]


def load_index_mask(path, expected_shape=None, valid_ids=None):
    """Load single-channel class IDs; RGB map renderings are NOT index masks."""
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f'Expected single-channel integer class-index mask: {path}, shape {arr.shape}')
    if expected_shape is not None and arr.shape != tuple(expected_shape):
        raise ValueError(f'Mask shape mismatch: {path}: {arr.shape} != {expected_shape}; '
                         'align explicitly with nearest-neighbour before evaluation')
    arr = arr.astype(np.int32, copy=False)
    if valid_ids is not None:
        invalid = set(np.unique(arr)) - set(int(k) for k in valid_ids)
        if invalid:
            raise ValueError(f'Invalid class IDs in {path}: {sorted(invalid)}')
    return arr


def mask_to_text(mask_path):
    idx = load_index_mask(mask_path)
    labels = [CLASS_NAMES[i] for i in np.unique(idx) if 0 < i < len(CLASS_NAMES)]
    return ', '.join(labels) if labels else 'background'


def compute_miou(pred, target, class_ids=None, ignore_index=0):
    """Per-image mean IoU for all classes present in GT OR prediction.

    Absent in both is excluded; absent in only one yields IoU=0. The background
    class is excluded by default, to avoid a large background masking errors.
    """
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.shape != target.shape:
        raise ValueError('Prediction and target masks must have same size')
    # Exclude the background *class* from the macro average, but keep all
    # pixels in unions so false positives on background are penalized.
    valid = np.ones(target.shape, dtype=bool)
    if class_ids is None:
        ids = set(np.unique(pred[valid]).tolist()) | set(np.unique(target[valid]).tolist())
        if ignore_index is not None:
            ids.discard(ignore_index)
        classes = sorted(ids)
    else:
        classes = [int(c) for c in class_ids if c != ignore_index]
    scores = []
    for c in classes:
        pm = (pred == c) & valid
        tm = (target == c) & valid
        union = int(np.logical_or(pm, tm).sum())
        if union:
            scores.append(float(np.logical_and(pm, tm).sum() / union))
    return float(np.mean(scores)) if scores else float('nan')


def _boundary(binary):
    # A one-pixel interior outline. Constant regions touching the image border
    # are still assigned a perimeter (border_value=0).
    binary = np.asarray(binary, dtype=bool)
    return binary & ~binary_erosion(binary, structure=np.ones((3, 3), dtype=bool), border_value=0)


def compute_boundary_f1(pred, target, class_ids=None, tolerance=2, ignore_index=0):
    """Macro boundary F1 over present classes, using symmetric pixel tolerance.

    The threshold is in OUTPUT pixels: document it alongside image resolution.
    Pairing follows class IDs, not boundary intensity or rendered map colours.
    """
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.shape != target.shape:
        raise ValueError('Prediction and target masks must have same size')
    if tolerance < 0:
        raise ValueError('tolerance must be >= 0')
    # Keep background pixels for boundary false positives; only omit class 0
    # from the class-averaging list, not from the evaluation domain.
    valid = np.ones(target.shape, dtype=bool)
    if class_ids is None:
        classes = sorted(set(np.unique(pred[valid]).tolist()) | set(np.unique(target[valid]).tolist()))
        if ignore_index is not None:
            classes = [k for k in classes if k != ignore_index]
    else:
        classes = [int(c) for c in class_ids if c != ignore_index]
    f1s = []
    for c in classes:
        pm = (pred == c) & valid
        tm = (target == c) & valid
        if not (pm.any() or tm.any()):
            continue
        pb, tb = _boundary(pm), _boundary(tm)
        if not pb.any() or not tb.any():
            f1s.append(0.0)
            continue
        # Distance to the nearest pixel in the OTHER contour.
        matched_pred = (distance_transform_edt(~tb)[pb] <= tolerance).sum()
        matched_true = (distance_transform_edt(~pb)[tb] <= tolerance).sum()
        precision = matched_pred / pb.sum()
        recall = matched_true / tb.sum()
        f1s.append(float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0)
    return float(np.mean(f1s)) if f1s else float('nan')


def _stats(values):
    return ((float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
            if values else (float('nan'), float('nan')))


class ImageMetrics:
    def __init__(self, device=None, boundary_tolerance=2,
                 ignore_index=0, semantic_consistency=True):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.boundary_tolerance = boundary_tolerance
        self.ignore_index = ignore_index
        self.enable_semantic = semantic_consistency
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to(self.device).eval()
        import pyiqa
        self.niqe = pyiqa.create_metric('niqe').to(self.device)
        if semantic_consistency:
            from transformers import CLIPModel, CLIPProcessor
            self.clip = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(self.device).eval()
            self.clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')

    @torch.inference_mode()
    def semantic_consistency(self, image, text):
        if not self.enable_semantic:
            return float('nan')
        inputs = self.clip_processor(images=image, text=[text], padding=True,
                                     return_tensors='pt').to(self.device)
        out = self.clip(**inputs)
        return float(F.cosine_similarity(F.normalize(out.image_embeds, dim=-1),
                                         F.normalize(out.text_embeds, dim=-1)).mean())

    @torch.inference_mode()
    def compute(self, real_dir, gen_dir, mask_dir, dataset_name='dataset',
                pred_mask_dir=None, segmentation_predictor=None,
                class_ids=None, strict_masks=True):
        """segmentation_predictor(image: PIL.Image, sample_name: str)->2D np.array.

        Exactly one of pred_mask_dir/segmentation_predictor may be passed.
        Predictions must be generated from the generated RGB image alone.
        """
        from torchvision.transforms.functional import to_tensor
        from torchmetrics.functional.image import structural_similarity_index_measure
        if pred_mask_dir is not None and segmentation_predictor is not None:
            raise ValueError('Supply only one of pred_mask_dir or segmentation_predictor')
        if pred_mask_dir is not None and Path(pred_mask_dir).resolve() == Path(mask_dir).resolve():
            raise ValueError('pred_mask_dir cannot be the conditioning mask_dir')
        real_paths, gen_paths = collect_image_pairs(real_dir, gen_dir)
        masks = _image_index(mask_dir)
        predictions = _image_index(pred_mask_dir) if pred_mask_dir is not None else None
        expected = OSM_PROXY_IDS if 'osm' in dataset_name.lower() else range(len(CLASS_NAMES))
        all_results = {k: [] for k in ('PSNR', 'SSIM', 'NIQE', 'LPIPS', 'SemanticConsistency',
                                      'mIoU', 'BoundaryF1')}
        no_predictions = predictions is None and segmentation_predictor is None
        if no_predictions:
            warnings.warn('No semantic prediction source: mIoU and BoundaryF1 will be NaN. '
                          'Provide pred_mask_dir or segmentation_predictor for generated RGB images.')
        for rp, gp in tqdm(zip(real_paths, gen_paths), total=len(real_paths),
                           desc=f'M2I {dataset_name}'):
            name = Path(rp).stem.lower()
            if name not in masks:
                if strict_masks:
                    raise FileNotFoundError(f'Missing conditioning mask for {name}')
                warnings.warn(f'Skip missing condition mask: {name}')
                continue
            with Image.open(rp) as src:
                real = src.convert('RGB')
            with Image.open(gp) as src:
                gen = src.convert('RGB')
            if real.size != gen.size:
                raise ValueError(f'{name}: real {real.size} vs gen {gen.size}; '
                                 'align data before metric calculation')
            gt = load_index_mask(masks[name], expected_shape=(real.height, real.width),
                                 valid_ids=expected)
            rt = to_tensor(real).unsqueeze(0).to(self.device)
            ft = to_tensor(gen).unsqueeze(0).to(self.device)
            mse = F.mse_loss(ft, rt).item()
            all_results['PSNR'].append(float(-10 * np.log10(max(mse, 1e-12))))
            all_results['SSIM'].append(float(structural_similarity_index_measure(ft, rt, data_range=1.0)))
            all_results['LPIPS'].append(float(self.lpips(ft, rt)))
            niqe_in = ft if min(ft.shape[-2:]) >= 256 else F.interpolate(ft, size=(256, 256), mode='bilinear', align_corners=False)
            all_results['NIQE'].append(float(self.niqe(niqe_in)))
            if self.enable_semantic:
                all_results['SemanticConsistency'].append(self.semantic_consistency(gen, mask_to_text(masks[name])))

            if not no_predictions:
                if predictions is not None:
                    if name not in predictions:
                        if strict_masks:
                            raise FileNotFoundError(f'No generated-image semantic prediction for {name}')
                        warnings.warn(f'Missing predicted mask: {name}; skip new metrics only')
                        continue
                    if predictions[name].resolve() == masks[name].resolve():
                        raise ValueError(f'Predicted and conditioning masks reference the same file: {name}')
                    pred = load_index_mask(predictions[name], expected_shape=gt.shape, valid_ids=expected)
                else:
                    pred = np.asarray(segmentation_predictor(gen, name))
                    if pred.ndim != 2 or pred.shape != gt.shape or not np.issubdtype(pred.dtype, np.integer):
                        raise ValueError(f'Segmenter must return 2D integer class IDs with shape {gt.shape}: {name}')
                    invalid = set(np.unique(pred)) - set(expected)
                    if invalid:
                        raise ValueError(f'Invalid predicted class IDs for {name}: {sorted(invalid)}')
                all_results['mIoU'].append(compute_miou(pred, gt, class_ids=class_ids,
                                                        ignore_index=self.ignore_index))
                all_results['BoundaryF1'].append(compute_boundary_f1(pred, gt,
                    class_ids=class_ids, tolerance=self.boundary_tolerance,
                    ignore_index=self.ignore_index))
        result = {'dataset_name': dataset_name, 'valid_images': len(all_results['PSNR']),
                  'mask_metric_note': 'Generated-image segmentation vs input mask; background excluded',
                  'boundary_tolerance_px': self.boundary_tolerance,
                  'mask_source': 'OSM rendered-colour proxy' if 'osm' in dataset_name.lower()
                                 else 'EarthSynth original semantic IDs'}
        for metric, values in all_results.items():
            finite = [v for v in values if np.isfinite(v)]
            mean, std = _stats(finite)
            result[f'{metric}_mean'] = mean
            result[f'{metric}_std'] = std
            result[f'{metric}_count'] = len(finite)
        return result

if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description='M2I: mIoU / BoundaryF1 plus legacy metrics')
    parser.add_argument('--real-dir', required=True)
    parser.add_argument('--gen-dir', required=True)
    parser.add_argument('--mask-dir', required=True, help='Input conditioning mask_index directory')
    parser.add_argument('--pred-mask-dir', default=None,
                        help='Predicted semantic class-ID masks FROM GENERATED RGB')
    parser.add_argument('--dataset-name', required=True, choices=['EarthSynth', 'OSM'])
    parser.add_argument('--boundary-tolerance', type=int, default=2)
    parser.add_argument('--device', default=None)
    parser.add_argument('--no-semantic', action='store_true')
    parser.add_argument('--output-json', default=None)
    args = parser.parse_args()
    obj = ImageMetrics(device=args.device, boundary_tolerance=args.boundary_tolerance,
                       semantic_consistency=not args.no_semantic)
    results = obj.compute(args.real_dir, args.gen_dir, args.mask_dir,
                          dataset_name=args.dataset_name, pred_mask_dir=args.pred_mask_dir)
    safe = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
            for k, v in results.items()}
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(safe, indent=2), encoding='utf-8')
    print(json.dumps(safe, indent=2))
