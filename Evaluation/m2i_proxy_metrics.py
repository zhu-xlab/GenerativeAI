"""Transparent, training-free PROXY measures for map-/mask-conditioned RGB generation.

Do not call either metric pixel-wise mIoU or semantic Boundary F1:
 - EdgeMaskF1: Canny RGB edges vs class-transition boundaries in condition mask;
   symmetric pixel-tolerance precision/recall/F1, includes false-positive texture edges.
 - RegionSemanticAccuracy: fixed RemoteCLIP zero-shot class accuracy on *mask-selected*
   square RGB crops, not a semantic segmentation metric. Coverage/real-RGB control
   must be reported. No class mask is fed to RemoteCLIP; only RGB crops.

Conventions: image RGB in 8-bit, evaluation resolution 512x512, index masks nearest-neighbor,
fixed labels and fixed prompts. OSM 5-value mask is a map-style proxy, not vector GT.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import warnings
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt
from tqdm.auto import tqdm

# Only confidently interpretable earth-cover classes are scored, unknown labels ignored.
# Index definitions follow supplied EarthSynth / OSM data preparation code.
CLASS_MAP = {
    'EarthSynth': {
        'Built-up': (8,11),            # building / urban land
        'Transport': (3,4,15,24,35),  # pavement / road / bridge / roundabout / overpass
        'Vegetation': (2,5,9),        # grass / tree / forest
        'Water': (6,),
        'Agriculture': (7,),
        'Bare land': (1,10),
    },
    'OSM': {
        'Built-up': (8,),
        'Transport': (4,),
        'Vegetation': (2,),
        'Water': (6,),
    },
}
# Explicit, frozen English prompts: changing these defines a different metric.
CLASS_TEXT = {
    'Built-up': 'a satellite image of buildings and an urban built-up area',
    'Transport': 'a satellite image of roads, paved streets and transportation infrastructure',
    'Vegetation': 'a satellite image of green forests, trees and grass vegetation',
    'Water': 'a satellite image of rivers, lakes or surface water',
    'Agriculture': 'a satellite image of agricultural fields and farmland',
    'Bare land': 'a satellite image of barren ground, bare soil and exposed earth',
}


def class_boundaries(mask):
    """All internal categorical transitions; border pixels excluded from scoring."""
    m=np.asarray(mask)
    if m.ndim!=2:raise ValueError('Expected 2D integer class mask')
    b=np.zeros(m.shape,dtype=bool)
    b[1:,:] |= m[1:,:]!=m[:-1,:]
    b[:-1,:] |= m[1:,:]!=m[:-1,:]
    b[:,1:] |= m[:,1:]!=m[:,:-1]
    b[:,:-1] |= m[:,1:]!=m[:,:-1]
    b[[0,-1],:]=False
    b[:,[0,-1]]=False
    return b


def extract_rgb_edges(rgb, low=75, high=150, blur_ksize=3):
    import cv2
    arr=np.asarray(rgb.convert('RGB') if isinstance(rgb,Image.Image) else rgb)
    if arr.dtype!=np.uint8:raise ValueError('Edges require uint8 RGB')
    gray=cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY)
    if blur_ksize>1:gray=cv2.GaussianBlur(gray,(blur_ksize,blur_ksize),0)
    out=cv2.Canny(gray,int(low),int(high))>0
    out[[0,-1],:]=False
    out[:,[0,-1]]=False
    return out


def boundary_alignment(edge, boundary, tol=3):
    """Symmetric tolerance-based edge/condition alignment; not semantic boundary F1."""
    if edge.shape!=boundary.shape:raise ValueError('Mismatched mask/image dimensions')
    if tol<0:raise ValueError('tol must be >=0')
    ne=int(edge.sum());nb=int(boundary.sum())
    if not ne or not nb:return {'f1':float('nan'),'precision':float('nan'),
                                 'recall':float('nan'),'n_edge_pixels':ne,'n_boundary_pixels':nb}
    precision=float(np.mean(distance_transform_edt(~boundary)[edge]<=tol))
    recall=float(np.mean(distance_transform_edt(~edge)[boundary]<=tol))
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return dict(f1=float(f1),precision=precision,recall=recall,
                n_edge_pixels=ne,n_boundary_pixels=nb)


def select_region_crops(mask,dataset,patch_size=96,stride=48,min_purity=.35,max_regions=6):
    """Select at most one dominant 96x96 patch per coarse class from condition mask alone.

    Geometry from condition is used ONLY to sample evaluation regions. It is not provided
    as a SAM/segmentation hint and does not guarantee the generator matched the condition.
    """
    m=np.asarray(mask)
    h,w=m.shape;ps=int(patch_size)
    if ps>h or ps>w:return []
    ys=np.unique(np.r_[np.arange(0,h-ps+1,max(1,stride)),h-ps]).astype(int)
    xs=np.unique(np.r_[np.arange(0,w-ps+1,max(1,stride)),w-ps]).astype(int)
    found=[]
    for name,ids in CLASS_MAP[dataset].items():
        cls=np.isin(m,ids).astype(np.int32)
        cs=np.pad(cls,((1,0),(1,0))).cumsum(0).cumsum(1)
        yy=ys[:,None];xx=xs[None,:]
        sums=cs[yy+ps,xx+ps]-cs[yy,xx+ps]-cs[yy+ps,xx]+cs[yy,xx]
        scores=sums/(ps*ps)
        j,i=np.unravel_index(np.argmax(scores),scores.shape)
        purity=float(scores[j,i])
        if purity>=min_purity:
            found.append({'class_name':name,'target_class':name,'x':int(xs[i]),'y':int(ys[j]),
                          'size':ps,'purity':purity})
    return sorted(found,key=lambda d:(-d['purity'],d['class_name']))[:int(max_regions)]


class ProxyEvaluator:
    def __init__(self,device='cpu',size=512,edge_tol=3,canny_low=75,canny_high=150,
                 region_patch=96,region_stride=48,region_min_purity=.35,
                 max_regions=6,enable_region_semantic=True,remoteclip_arch='ViT-B-32',
                 remoteclip_checkpoint=None,batch_size=12):
        self.device=device
        self.size=int(size);self.edge_tol=int(edge_tol)
        self.canny_low=int(canny_low);self.canny_high=int(canny_high)
        self.region_patch=int(region_patch);self.region_stride=int(region_stride)
        self.region_min_purity=float(region_min_purity);self.max_regions=int(max_regions)
        self.enable_region_semantic=bool(enable_region_semantic)
        self.remoteclip_arch=remoteclip_arch;self.remoteclip_checkpoint=remoteclip_checkpoint
        self.batch_size=int(batch_size)
        self.model=None;self.preprocess=None;self.text_features={}
        self.reference_cache={};self.reference_rows={}
        self.model_checksum='not_loaded'

    def load_remoteclip(self):
        if not self.enable_region_semantic or self.model is not None:return
        import torch, torch.nn.functional as F
        import open_clip
        from huggingface_hub import hf_hub_download
        checkpoint=(self.remoteclip_checkpoint or hf_hub_download(
            'chendelong/RemoteCLIP',filename=f'RemoteCLIP-{self.remoteclip_arch}.pt'))
        self.model,_,self.preprocess=open_clip.create_model_and_transforms(self.remoteclip_arch)
        weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
        weights=weights.get('state_dict',weights) if isinstance(weights,dict) else weights
        if any(k.startswith('module.') for k in weights):
            weights={k.removeprefix('module.'):v for k,v in weights.items()}
        self.model.load_state_dict(weights,strict=True)
        self.model=self.model.to(self.device).eval()
        self.tokenizer=open_clip.get_tokenizer(self.remoteclip_arch)
        self.model_checksum=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        print(f'REMOTECLIP LOADED {self.remoteclip_arch}: checkpoint sha256={self.model_checksum[:16]}...',flush=True)
        with torch.inference_mode():
            for dataset,labels in CLASS_MAP.items():
                names=list(labels)
                tokens=self.tokenizer([CLASS_TEXT[n] for n in names]).to(self.device)
                vec=F.normalize(self.model.encode_text(tokens).float(),dim=-1)
                self.text_features[dataset]=(names,vec)

    def classify_patches(self,rgb,regions,dataset):
        if not regions or not self.enable_region_semantic:return []
        self.load_remoteclip()
        import torch,torch.nn.functional as F
        names,text_vec=self.text_features[dataset]
        crops=[rgb.crop((r['x'],r['y'],r['x']+r['size'],r['y']+r['size'])) for r in regions]
        predictions=[]
        with torch.inference_mode():
            for i in range(0,len(crops),self.batch_size):
                imgs=torch.stack([self.preprocess(im) for im in crops[i:i+self.batch_size]]).to(self.device)
                emb=F.normalize(self.model.encode_image(imgs).float(),dim=-1)
                sims=(emb@text_vec.T).cpu().numpy()
                predictions.extend([names[int(np.argmax(sc))] for sc in sims])
        return predictions

    def open_rgb(self,path):
        with Image.open(path) as im:
            im=im.convert('RGB')
            if im.size!=(self.size,self.size):
                im=im.resize((self.size,self.size),Image.Resampling.LANCZOS)
            return im.copy()

    def open_mask(self,path):
        with Image.open(path) as im:
            arr=np.asarray(im)
        if arr.ndim!=2 or not np.issubdtype(arr.dtype,np.integer):
            raise ValueError(f'Condition mask must be an indexed integer image: {path}')
        if arr.shape!=(self.size,self.size):
            arr=np.asarray(Image.fromarray(arr.astype(np.int32),mode='I').resize((self.size,self.size),Image.Resampling.NEAREST))
        return arr.astype(np.int32,copy=False)

    def get_reference(self,key,ref_path,mask,boundary,regions,dataset):
        cache_key=(dataset,str(key),str(Path(ref_path).resolve()))
        if cache_key in self.reference_cache:return self.reference_cache[cache_key]
        img=self.open_rgb(ref_path)
        edge=extract_rgb_edges(img,self.canny_low,self.canny_high)
        align=boundary_alignment(edge,boundary,self.edge_tol)
        info={'RefEdgeMaskF1':align['f1'],'RefEdgeMaskPrecision':align['precision'],
              'RefEdgeMaskRecall':align['recall'],'RefRSA':float('nan')}
        if self.enable_region_semantic and regions:
            preds=self.classify_patches(img,regions,dataset)
            info['RefRSA']=float(np.mean([pred==reg['class_name'] for pred,reg in zip(preds,regions)]))
        self.reference_cache[cache_key]=info
        self.reference_rows[cache_key]={'Dataset':dataset,'SampleID':key,'N_regions':len(regions),**info}
        return info

    def evaluate_dataset(self,gt_dir,gen_dir,mask_dir,dataset,model,ids=None):
        """Directories are the matched, staged 512x512 png images indexed by ID stem.
        Returns (per_sample_df, raw_result_dict); missing/misaligned files RAISE.
        """
        if dataset not in CLASS_MAP:raise ValueError(dataset)
        gr=Path(gt_dir);gen=Path(gen_dir);cond=Path(mask_dir)
        if ids is None:ids=sorted((p.stem for p in gen.glob('*.png')),key=lambda s:int(s) if s.isdecimal() else s)
        recs=[]
        for k in tqdm(ids,desc=f'Proxy {dataset}/{model}',leave=False):
            ip=gen/(k+'.png');rp=gr/(k+'.png');mp=cond/(k+'.png')
            if not ip.is_file() or not rp.is_file() or not mp.is_file():
                raise FileNotFoundError(f'Missing staged sample for {dataset}/{model}/{k}')
            mask=self.open_mask(mp)
            if dataset=='OSM':
                extra=set(np.unique(mask))-{0,2,4,6,8}
                if extra:raise ValueError(f'Unexpected OSM mask labels {extra} for {k}')
            boundary=class_boundaries(mask)
            regions=select_region_crops(mask,dataset,self.region_patch,self.region_stride,
                                         self.region_min_purity,self.max_regions)
            ref=self.get_reference(k,rp,mask,boundary,regions,dataset)
            im=self.open_rgb(ip)
            edge=extract_rgb_edges(im,self.canny_low,self.canny_high)
            align=boundary_alignment(edge,boundary,self.edge_tol)
            scores=self.classify_patches(im,regions,dataset)
            rsa=(float(np.mean([p==r['class_name'] for p,r in zip(scores,regions)]))
                 if scores else float('nan'))
            recs.append(dict(Dataset=dataset,Model=model,SampleID=k,
                 EdgeMaskF1=align['f1'],EdgeMaskPrecision=align['precision'],
                 EdgeMaskRecall=align['recall'],RegionSemanticAccuracy=rsa,
                 N_regions=len(regions),Region_labels=';'.join(r['class_name'] for r in regions),
                 Predicted_labels=';'.join(scores),
                 RefEdgeMaskF1=ref['RefEdgeMaskF1'],RefRSA=ref['RefRSA'],
                 Condition_boundary_pixels=int(boundary.sum()),
                 Generated_edge_pixels=align['n_edge_pixels']))
        df=pd.DataFrame(recs)
        output={'proxy_definition':'Edge-mask Canny alignment and mask-crop RemoteCLIP top-1 accuracy',
                'proxy_image_size':self.size,'edge_tolerance_px':self.edge_tol,
                'canny_low':self.canny_low,'canny_high':self.canny_high,
                'region_patch_size':self.region_patch,'region_min_purity':self.region_min_purity,
                'region_text_prompts':json.dumps({k:CLASS_TEXT[k] for k in CLASS_MAP[dataset]}),
                'region_classes':json.dumps(CLASS_MAP[dataset]),
                'remoteclip_sha256':self.model_checksum,
                'proxy_images':len(df)}
        for source,column in [('EdgeMaskF1','EdgeMaskF1'),
                              ('EdgeMaskPrecision','EdgeMaskPrecision'),
                              ('EdgeMaskRecall','EdgeMaskRecall'),
                              ('RegionSemanticAccuracy','RegionSemanticAccuracy'),
                              ('RefEdgeMaskF1','RefEdgeMaskF1'),('RefRSA','RefRSA')]:
            vals=pd.to_numeric(df[source],errors='coerce').dropna()
            output[column+'_mean']=float(vals.mean()) if len(vals) else float('nan')
            output[column+'_std']=float(vals.std(ddof=1)) if len(vals)>1 else (0. if len(vals) else float('nan'))
            output[column+'_count']=int(len(vals))
        output['RSA_coverage_images']=int(df['RegionSemanticAccuracy'].notna().sum())
        output['RSA_total_regions']=int(df['N_regions'].sum())
        return df,output

    def reference_table(self):
        return pd.DataFrame(self.reference_rows.values())
