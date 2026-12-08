"""Training-free edge/mask alignment proxy for M2I.

EMA-F1 compares Canny edges on generated RGB to transitions in the conditioning
class-index mask. It is NOT a semantic Boundary F1, mIoU, or a topology metric.

Only geometry from the input class-index mask is used; no learned segmentation.
The same method evaluates real-RGB positive and 32-pixel shifted-mask controls.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
from tqdm.auto import tqdm


def class_boundaries(mask):
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError('class index mask must be 2D')
    b = np.zeros(m.shape, dtype=bool)
    b[1:, :] |= m[1:, :] != m[:-1, :]
    b[:-1, :] |= m[1:, :] != m[:-1, :]
    b[:, 1:] |= m[:, 1:] != m[:, :-1]
    b[:, :-1] |= m[:, 1:] != m[:, :-1]
    b[[0, -1], :] = False
    b[:, [0, -1]] = False
    return b


def image_edges(rgb, low=75, high=150):
    import cv2
    a = np.asarray(rgb, dtype=np.uint8)
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    e = cv2.Canny(gray, int(low), int(high)) > 0
    e[[0, -1], :] = False
    e[:, [0, -1]] = False
    return e


def alignment(edge, boundary, tolerance=3):
    if edge.shape != boundary.shape:
        raise ValueError('Edge and condition mask must have equal size')
    ne, nb = int(edge.sum()), int(boundary.sum())
    if ne == 0 or nb == 0:
        return {'f1': float('nan'), 'precision': float('nan'),
                'recall': float('nan'), 'edge_pixels': ne, 'boundary_pixels': nb}
    p = float(np.mean(distance_transform_edt(~boundary)[edge] <= tolerance))
    r = float(np.mean(distance_transform_edt(~edge)[boundary] <= tolerance))
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {'f1': f1, 'precision': p, 'recall': r,
            'edge_pixels': ne, 'boundary_pixels': nb}


def shifted_mask(mask, pixels=32):
    """Shift without wrapping; empty area filled with background ID 0."""
    a = np.zeros_like(mask)
    p = int(pixels)
    if p > 0 and p < min(mask.shape):
        a[p:, p:] = mask[:-p, :-p]
    return a


def _summary(values):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    return (float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else
            (0.0 if len(a) else float('nan')), int(len(a))) if len(a) else (float('nan'), float('nan'), 0)


class EMAEvaluator:
    def __init__(self, size=512, edge_tol=3, canny_low=75, canny_high=150,
                 shift_px=32):
        self.size = int(size)
        self.edge_tol = int(edge_tol)
        self.canny_low, self.canny_high = int(canny_low), int(canny_high)
        self.shift_px = int(shift_px)
        self.reference_rows = {}

    def _rgb(self, path):
        with Image.open(path) as im:
            if im.size != (self.size, self.size):
                raise ValueError(f'Nonstandard image size: {path}: {im.size}')
            return np.asarray(im.convert('RGB'))

    def _mask(self, path):
        with Image.open(path) as im:
            a = np.asarray(im)
        if a.ndim != 2 or not np.issubdtype(a.dtype, np.integer):
            raise ValueError(f'Not a class-index mask: {path}')
        if a.shape != (self.size, self.size):
            raise ValueError(f'Mask dimensions not {self.size}x{self.size}: {path}')
        return a

    def evaluate_dataset(self, gt_dir, gen_dir, mask_dir, dataset, model, ids):
        recs = []
        for sample in tqdm(ids, desc=f'EMA {dataset}/{model}', leave=False):
            rp = Path(gt_dir) / f'{sample}.png'
            gp = Path(gen_dir) / f'{sample}.png'
            mp = Path(mask_dir) / f'{sample}.png'
            mask = self._mask(mp)
            boundary = class_boundaries(mask)
            ref_edges = image_edges(self._rgb(rp), self.canny_low, self.canny_high)
            gen_edges = image_edges(self._rgb(gp), self.canny_low, self.canny_high)
            g = alignment(gen_edges, boundary, self.edge_tol)
            r = alignment(ref_edges, boundary, self.edge_tol)
            negative = alignment(ref_edges, class_boundaries(shifted_mask(mask, self.shift_px)), self.edge_tol)
            self.reference_rows[(dataset, sample)] = {
                'Dataset': dataset, 'SampleID': sample,
                'RefEdgeMaskF1': r['f1'],
                'RefEdgeMaskF1_shifted': negative['f1'],
                'Ref_boundary_pixels': r['boundary_pixels']}
            recs.append({
                'Dataset': dataset, 'Model': model, 'SampleID': sample,
                'EdgeMaskF1': g['f1'], 'EdgeMaskPrecision': g['precision'],
                'EdgeMaskRecall': g['recall'],
                'RefEdgeMaskF1': r['f1'],
                'RefEdgeMaskF1_shifted': negative['f1'],
                'Generated_edge_pixels': g['edge_pixels'],
                'Condition_boundary_pixels': g['boundary_pixels']})
        df = pd.DataFrame(recs)
        out = {'proxy_definition': 'EMA: Canny RGB edges vs class-index-mask transitions',
               'proxy_image_size': self.size, 'edge_tolerance_px': self.edge_tol,
               'canny_low': self.canny_low, 'canny_high': self.canny_high,
               'negative_control_shift_px': self.shift_px, 'proxy_images': len(df)}
        for col in ['EdgeMaskF1', 'EdgeMaskPrecision', 'EdgeMaskRecall',
                    'RefEdgeMaskF1', 'RefEdgeMaskF1_shifted']:
            m, s, n = _summary(df[col].to_numpy())
            out[f'{col}_mean'] = m
            out[f'{col}_std'] = s
            out[f'{col}_count'] = n
        return df, out

    def reference_table(self):
        return pd.DataFrame(self.reference_rows.values())
