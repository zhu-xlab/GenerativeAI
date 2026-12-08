"""Cross-fitted RGB->semantic-mask surrogate evaluator for EarthSynth/OSM.

Inputs: reference satellite RGB and original index mask (training folds ONLY),
        generated RGB (inference ONLY).
Output: generated-image predicted class-ID masks; per-image mIoU/BoundaryF1.

IMPORTANT: This is a cross-fitted auxiliary SEMANTIC PROXY, not a separately
trained remote-sensing segmentation foundation model. It is not a substitute
for independent-label validation for publication. It never uses the current
sample's conditioning mask to fit that sample's segmenter or to make its
predictions. Ground-truth masks are only used for calculating metrics after
prediction. Its dataset may contain correlated neighboring scenes.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from scipy.ndimage import binary_erosion, distance_transform_edt
from tqdm.auto import tqdm

cv2.setNumThreads(1)


def _read_rgb(path, size):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((size, size), Image.Resampling.LANCZOS), dtype=np.uint8)


def _read_mask(path, size):
    with Image.open(path) as im:
        ar = np.asarray(im)
        if ar.ndim != 2 or not np.issubdtype(ar.dtype, np.integer):
            raise ValueError(f'Index mask should be 2D integer class IDs, not rendered colors: {path} {ar.shape}')
        ar = np.asarray(im.resize((size, size), Image.Resampling.NEAREST), dtype=np.int32)
    return ar


def rgb_features(image):
    """Local appearance and texture features, no mask, filename or coordinates."""
    rgb = image.astype(np.float32) / 255.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] /= 179.0
    hsv[..., 1:] /= 255.0
    blur5 = cv2.GaussianBlur(rgb, (5, 5), 0)
    blur15 = cv2.GaussianBlur(rgb, (15, 15), 0)
    gmean = cv2.GaussianBlur(gray, (11, 11), 0)
    std = np.sqrt(np.maximum(cv2.GaussianBlur(gray * gray, (11, 11), 0) - gmean * gmean, 0.0))
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(sx, sy)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    arr = np.concatenate((rgb, hsv, blur5, blur15, gmean[..., None], std[..., None], mag[..., None], lap[..., None]),axis=-1)
    return np.ascontiguousarray(arr.reshape(-1, arr.shape[-1]), dtype=np.float32)


def _boundary(binary):
    return binary & ~binary_erosion(binary, structure=np.ones((3,3), dtype=bool), border_value=0)


def mask_metrics(pred, target, tolerance=2, ignore_background=True):
    """Union-of-present-classes macro IoU and distance-tolerant macro boundary F1."""
    pred = np.asarray(pred);target = np.asarray(target)
    if pred.shape != target.shape:raise ValueError('Prediction and target shape mismatch')
    classes = sorted(set(np.unique(pred).tolist()) | set(np.unique(target).tolist()))
    if ignore_background: classes = [x for x in classes if x != 0]
    ious, bfs = [], []
    for c in classes:
        pm = pred == c;tm = target == c
        union = np.logical_or(pm, tm).sum()
        if not union: continue
        ious.append(float(np.logical_and(pm, tm).sum() / union))
        pb,tb = _boundary(pm),_boundary(tm)
        if not pb.any() or not tb.any():
            bfs.append(0.0)
        else:
            p = (distance_transform_edt(~tb)[pb] <= tolerance).mean()
            r = (distance_transform_edt(~pb)[tb] <= tolerance).mean()
            bfs.append(float(2*p*r/(p+r)) if p+r else 0.0)
    return (float(np.mean(ious)) if ious else np.nan,
            float(np.mean(bfs)) if bfs else np.nan)


def _sample_pixels(feature_matrix, mask, n, rng):
    labels = mask.reshape(-1)
    all_ids = np.arange(labels.size)
    unique = np.unique(labels)
    # Combine class-balanced and area-weighted samples. Rare classes are sampled
    # with replacement if necessary; all model variants use the SAME teacher.
    nb = max(1, n//2)
    sampled = [rng.choice(all_ids, size=n-nb, replace=(len(all_ids)<n-nb))]
    for c in unique:
        candidates = np.flatnonzero(labels == c)
        k = max(1, nb//len(unique))
        sampled.append(rng.choice(candidates, size=k, replace=(len(candidates)<k)))
    ids = np.concatenate(sampled)
    return feature_matrix[ids], labels[ids]


class CrossfitSemanticDecoder:
    def __init__(self, dataset, reference_index, mask_index, cache_dir,
                 seg_size=256, folds=3, n_estimators=32, pixels_per_image=128,
                 seed=2026, max_depth=18, n_jobs=4, tolerance=2):
        if folds < 2: raise ValueError('folds must >=2 for out-of-fold predictions')
        if seg_size < 32: raise ValueError('seg_size must >=32')
        self.dataset=dataset;self.refs={str(k):Path(v) for k,v in reference_index.items()}
        self.masks={str(k):Path(v) for k,v in mask_index.items()}
        self.ids=sorted(set(self.refs)&set(self.masks), key=lambda k:(0,int(k)) if k.isdecimal() else (1,k))
        if len(self.ids) < folds*2: raise ValueError('Insufficient real image/mask pairs')
        self.size=seg_size;self.folds=folds;self.trees=n_estimators;self.pixels=pixels_per_image
        self.seed=seed;self.depth=max_depth;self.n_jobs=n_jobs;self.tolerance=tolerance
        rng=np.random.default_rng(seed)
        shuffled=rng.permutation(self.ids)
        self.fold_map={k:i%folds for i,k in enumerate(shuffled)}
        self.classes_allowed = set(range(67)) if dataset.lower()=='earthsynth' else {0,2,4,6,8}
        self.models={}
        base=Path(cache_dir)
        signature=[]
        for k in self.ids:
            for p in (self.refs[k],self.masks[k]):
                s=p.stat();signature.append(f'{p}:{s.st_size}:{s.st_mtime_ns}')
        config=dict(dataset=dataset,size=seg_size,folds=folds,trees=n_estimators,pixels=pixels_per_image,
                    seed=seed,depth=max_depth,classes=sorted(self.classes_allowed))
        sig=hashlib.sha256((json.dumps(config,sort_keys=True)+'\n'+'\n'.join(signature)).encode()).hexdigest()[:16]
        self.cache=base/(dataset+'_'+sig);self.cache.mkdir(parents=True,exist_ok=True)
        self.config=config;self.log_path=self.cache/'fit_validation.csv'
        (self.cache/'protocol.json').write_text(json.dumps({**config,'train_pairs':len(self.ids),
            'method':'crossfit train from reference satellite+mask only; held-out reference and generated images predicted without their own label',
            'warning':'proxy metrics; NOT independently pretrained/evaluated; potential spatial overlap among reference scenes'},indent=2),encoding='utf8')

    def _model_path(self,fold):return self.cache/f'fold_{fold}.joblib'

    def train(self, verbose=True):
        for fold in range(self.folds):
            path=self._model_path(fold)
            if path.is_file():
                self.models[fold]=joblib.load(path)
                if verbose:print(f'LOAD segmentation model {self.dataset}, fold {fold}',flush=True)
                continue
            rng=np.random.default_rng(self.seed+fold*191)
            x_list,y_list=[],[]
            train_ids=[k for k in self.ids if self.fold_map[k]!=fold]
            if verbose:print(f'TRAIN auxiliary segmentation {self.dataset}, fold {fold}, real images={len(train_ids)}',flush=True)
            for k in tqdm(train_ids,desc=f'{self.dataset} fold {fold} reference',leave=False,disable=not verbose):
                features=rgb_features(_read_rgb(self.refs[k],self.size))
                labels=_read_mask(self.masks[k],self.size)
                invalid=set(np.unique(labels))-self.classes_allowed
                if invalid:raise ValueError(f'Invalid {self.dataset} label IDs {invalid} in {self.masks[k]}')
                x,y=_sample_pixels(features,labels,self.pixels,rng)
                x_list.append(x);y_list.append(y)
            x=np.concatenate(x_list);y=np.concatenate(y_list)
            estimator=ExtraTreesClassifier(n_estimators=self.trees,max_depth=self.depth,
                min_samples_leaf=2,max_features='sqrt',class_weight='balanced_subsample',
                random_state=self.seed+fold,n_jobs=self.n_jobs)
            estimator.fit(x,y)
            joblib.dump(estimator,path,compress=2)
            self.models[fold]=estimator
            if verbose:print(f'DONE fold {fold}: {len(x)} train pixels; {len(estimator.classes_)} observed classes',flush=True)
        return self

    def predict(self, image_path, sample_id, output_path=None):
        sample_id=str(sample_id)
        if sample_id not in self.fold_map:raise KeyError(sample_id)
        fold=self.fold_map[sample_id]
        if fold not in self.models: self.models[fold]=joblib.load(self._model_path(fold))
        path=Path(output_path) if output_path is not None else None
        src=Path(image_path)
        if path and path.exists() and path.stat().st_mtime_ns>=src.stat().st_mtime_ns:
            return _read_mask(path,self.size)
        rgb=_read_rgb(src,self.size)
        x=rgb_features(rgb)
        model=self.models[fold]
        labels=np.asarray(model.predict(x).reshape(self.size,self.size),dtype=np.uint8)
        if path:
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(labels,mode='L').save(path)
        return labels

    def validate_reference(self, max_per_fold=25, verbose=True):
        """Out-of-fold semantic quality on REAL images, not the generated images."""
        rows=[]
        for fold in range(self.folds):
            test_ids=[k for k in self.ids if self.fold_map[k]==fold]
            # spread across all index positions, reproducible
            if max_per_fold and len(test_ids)>max_per_fold:
                sample_idx=np.linspace(0,len(test_ids)-1,max_per_fold).astype(int)
                test_ids=[test_ids[i] for i in sample_idx]
            for k in tqdm(test_ids,desc=f'{self.dataset} OOF validation fold {fold}',leave=False,disable=not verbose):
                predict=self.predict(self.refs[k],k)
                target=_read_mask(self.masks[k],self.size)
                miou,bf=mask_metrics(predict,target,tolerance=self.tolerance)
                rows.append(dict(Dataset=self.dataset,SampleID=k,Fold=fold,mIoU=miou,BoundaryF1=bf))
        df=pd.DataFrame(rows);df.to_csv(self.log_path,index=False)
        return df

    def evaluate_model(self, model_name, generated_index, sample_ids, verbose=True):
        """Only reads generated RGB. Source masks used AFTER prediction for scoring."""
        ids=[str(k) for k in sample_ids]
        preds=self.cache/'predicted_from_generated_rgb'/model_name.replace('/','_').replace(' ','_')
        rows=[]
        for k in tqdm(ids,desc=f'{self.dataset}/{model_name} semantic metrics',leave=True,disable=not verbose):
            if k not in generated_index:raise FileNotFoundError(f'Missing generated image {model_name} sample {k}')
            pred=self.predict(generated_index[k],k,preds/f'{k}.png')
            target=_read_mask(self.masks[k],self.size)
            miou,bf=mask_metrics(pred,target,tolerance=self.tolerance)
            rows.append(dict(Dataset=self.dataset,Model=model_name,SampleID=k,
                mIoU=miou,BoundaryF1=bf,Fold=self.fold_map[k],
                GeneratedImage=str(generated_index[k]),PredictedMask=str(preds/f'{k}.png')))
        return pd.DataFrame(rows)
