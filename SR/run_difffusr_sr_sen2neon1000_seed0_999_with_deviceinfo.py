import os
import sys
import time
import random
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch.nn.functional as F
import rasterio

from pytorch_lightning import seed_everything


# =========================
# SERVER / DIFFFUSR PATH
# =========================

DIFFFUSR_ROOT = "./DiffFuSR-main"

if DIFFFUSR_ROOT in sys.path:
    sys.path.remove(DIFFFUSR_ROOT)

sys.path.insert(0, DIFFFUSR_ROOT)

from litsr.utils import read_yaml
from models import load_model

# Keep the old DiffFuSR SR metrics interface unchanged.
from metrics_utils import ImageMetrics


# =========================
# PATH CONFIG
# =========================
#
# Same prepared SEN2NEON datasets as the DiffusionSat SR test:
#
# ./DiffusionSat-main/datasets/sr/
#   dataset_s2/
#       input/png/
#       input/tif/
#       gt/
#       meta/
#
#   dataset_rgb/
#       input/
#       gt/
#       meta/
#
# dataset_s2:
#   S2 10 m, 128x128 -> NEON 2.5 m, 512x512
#   cross-sensor real-resolution enhancement
#
# dataset_rgb:
#   synthetic S2 40 m, 128x128 -> native S2 10 m, 512x512
#   same-sensor synthetic SR
# =========================

DATA_ROOT = "./DiffusionSat-main/datasets/sr"

S2_DATA = os.path.join(
    DATA_ROOT,
    "dataset_s2",
)

RGB_DATA = os.path.join(
    DATA_ROOT,
    "dataset_rgb",
)


# DiffFuSR checkpoint: same checkpoint as the old notebook.
DIFFFUSR_CHECKPOINT = os.path.join(
    DIFFFUSR_ROOT,
    "logs",
    "checkpoint",
    "last.ckpt",
)


# Keep the old output root name, now anchored to the server repo.
OUTPUT_ROOT = os.path.join(
    DIFFFUSR_ROOT,
    "outputs_difffusr_4patch",
)

# Cross-sensor outputs: keep the old notebook names.
S2_DIFFFUSR_OUT = os.path.join(
    OUTPUT_ROOT,
    "difffusr_stitched_512",
)

S2_BICUBIC_OUT = os.path.join(
    OUTPUT_ROOT,
    "bicubic_stitched_512",
)

# Same-sensor outputs: keep the old notebook names.
RGB_DIFFFUSR_OUT = os.path.join(
    OUTPUT_ROOT,
    "difffusr_s2_40m_to_10m_stitched_512",
)

RGB_BICUBIC_OUT = os.path.join(
    OUTPUT_ROOT,
    "bicubic_s2_40m_to_10m_stitched_512",
)

# Keep debug patch outputs separated so the two tasks never overwrite each other.
S2_DEBUG_PATCH_DIR = os.path.join(
    OUTPUT_ROOT,
    "debug_patches_cross_sensor",
)

RGB_DEBUG_PATCH_DIR = os.path.join(
    OUTPUT_ROOT,
    "debug_patches_same_sensor",
)


# =========================
# SETTINGS
# =========================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TARGET_COUNT = 1000

# Keep DiffFuSR native 4x patch protocol unchanged.
FULL_LR_SIZE = 128
PATCH_LR_SIZE = 64
PATCH_SR_SIZE = 256
FULL_SR_SIZE = 512
SCALE = 4

# Sentinel-2 band order:
# 0:B1, 1:B2, 2:B3, 3:B4, 4:B5, 5:B6,
# 6:B7, 7:B8, 8:B8A, 9:B9, 10:B11, 11:B12
RGB_BANDS = [3, 2, 1]  # B4, B3, B2 = R, G, B

# Unified benchmark rule:
# within EACH dataset, sample_id i uses seed i, i = 0...999.
BASE_SEED = 0
SEED_INFO = f"{BASE_SEED}-{BASE_SEED + TARGET_COUNT - 1}"

RUN_INFO = {}
SEED_ROWS = []


# =========================
# DEVICE INFO
# =========================

def get_device_info():

    if DEVICE == "cuda":

        gpu_name = torch.cuda.get_device_name(0)

        try:
            capability = torch.cuda.get_device_capability(0)
            capability_text = f"{capability[0]}.{capability[1]}"
        except Exception:
            capability_text = "unknown"

        try:
            total_memory_gb = (
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3)
            )
            memory_text = f"{total_memory_gb:.2f} GB"
        except Exception:
            memory_text = "unknown"

        return (
            f"device={DEVICE}; "
            f"gpu={gpu_name}; "
            f"torch={torch.__version__}; "
            f"cuda={torch.version.cuda}; "
            f"cuda_capability={capability_text}; "
            f"gpu_memory={memory_text}"
        )

    return (
        f"device={DEVICE}; "
        f"torch={torch.__version__}"
    )


def format_parameter_count(count):

    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.3f}B"

    if count >= 1_000_000:
        return f"{count / 1_000_000:.3f}M"

    if count >= 1_000:
        return f"{count / 1_000:.3f}K"

    return str(count)


# =========================
# SAMPLE SEED
# =========================

def set_sample_seed(seed):
    """
    One deterministic seed per FULL image.
    The four 64x64 patches are processed sequentially after this reset,
    so sample_id i maps to seed i without forcing identical RNG state
    for every patch.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    seed_everything(
        seed,
        workers=True,
    )


# =========================
# BASIC UTILS
# =========================

def ensure_dir(path):
    os.makedirs(
        path,
        exist_ok=True,
    )


def count_expected_outputs(
    folder,
    samples,
):

    if not os.path.isdir(folder):
        return 0

    return sum(
        os.path.isfile(
            os.path.join(
                folder,
                sample["out_name"],
            )
        )
        for sample in samples
    )


def resize_tensor(x, size):
    """
    x: (C,H,W)
    return: (C,size,size)
    """
    return F.interpolate(
        x.unsqueeze(0),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def tensor_to_rgb_pil(x):
    """
    x: torch tensor
       possible shapes: (3,H,W), (1,3,H,W), 0-1 or 0-255
    """

    if isinstance(x, np.ndarray):

        arr = x

        if (
            arr.ndim == 3
            and arr.shape[0] in [3, 4, 12]
        ):
            arr = np.transpose(
                arr[:3],
                (1, 2, 0),
            )

        arr = arr.astype(
            np.float32
        )

        if arr.max() > 2:
            arr = arr / 255.0

        arr = np.clip(
            arr,
            0,
            1,
        )

        arr = (
            arr
            * 255
        ).round().astype(
            np.uint8
        )

        return Image.fromarray(
            arr
        )

    if x.ndim == 4:
        x = x[0]

    x = (
        x[:3]
        .detach()
        .cpu()
        .float()
    )

    if x.max() > 2:
        x = x / 255.0

    x = torch.clamp(
        x,
        0.0,
        1.0,
    )

    arr = (
        x.permute(
            1,
            2,
            0,
        ).numpy()
        * 255
    ).round().astype(
        np.uint8
    )

    return Image.fromarray(
        arr
    )


def save_rgb_tensor_png(
    x,
    path,
):

    img = tensor_to_rgb_pil(
        x
    )

    img.save(
        path
    )


# =========================
# DATA: CROSS-SENSOR
# dataset_s2/input/tif -> dataset_s2/gt
# =========================

def load_s2_full_tif(tif_path):
    """
    Read the prepared 12-band Sentinel-2 input TIFF.
    Return (12,H,W), float32, normalized to 0-1.
    """

    with rasterio.open(
        tif_path
    ) as src:
        arr = src.read()

    if arr.shape[0] < 12:
        raise ValueError(
            f"{tif_path} has {arr.shape[0]} bands, expected >=12."
        )

    arr = arr[
        :12
    ].astype(
        np.float32
    )

    maxv = float(
        np.nanmax(
            arr
        )
    )

    if maxv > 2.0:
        arr = np.clip(
            arr,
            0,
            10000,
        ) / 10000.0
    else:
        arr = np.clip(
            arr,
            0,
            1.0,
        )

    arr = np.nan_to_num(
        arr,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    return torch.from_numpy(
        arr
    ).float()


def load_cross_sensor_samples(
    dataset_dir,
):

    tif_dir = os.path.join(
        dataset_dir,
        "input",
        "tif",
    )

    gt_dir = os.path.join(
        dataset_dir,
        "gt",
    )

    if not os.path.isdir(
        tif_dir
    ):
        raise FileNotFoundError(
            f"Missing tif dir: {tif_dir}"
        )

    if not os.path.isdir(
        gt_dir
    ):
        raise FileNotFoundError(
            f"Missing GT dir: {gt_dir}"
        )

    files = sorted(
        [
            f
            for f in os.listdir(
                tif_dir
            )
            if (
                f.lower().endswith(
                    (".tif", ".tiff")
                )
                and not f.startswith(".")
                and not f.startswith("._")
            )
        ]
    )

    samples = []

    for f in files:

        base = Path(
            f
        ).stem

        out_name = (
            base
            + ".png"
        )

        gt_path = os.path.join(
            gt_dir,
            out_name,
        )

        if not os.path.isfile(
            gt_path
        ):
            continue

        samples.append(
            {
                "input_path": os.path.join(
                    tif_dir,
                    f,
                ),
                "gt_path": gt_path,
                "out_name": out_name,
                "base": base,
            }
        )

    if len(samples) < TARGET_COUNT:
        raise RuntimeError(
            f"{dataset_dir}: only {len(samples)} valid "
            f"input/GT pairs found, but TARGET_COUNT={TARGET_COUNT}."
        )

    return samples[
        :TARGET_COUNT
    ]


def load_cross_sensor_lr_rgb(
    input_path,
):

    s2 = load_s2_full_tif(
        input_path
    )

    # The prepared dataset_s2 input is already 128x128.
    # Keep the old notebook's explicit 128x128 model input.
    s2 = resize_tensor(
        s2,
        FULL_LR_SIZE,
    )

    return s2[
        RGB_BANDS
    ]


# =========================
# DATA: SAME-SENSOR
# dataset_rgb/input -> dataset_rgb/gt
# =========================

def load_same_sensor_samples(
    dataset_dir,
):

    input_dir = os.path.join(
        dataset_dir,
        "input",
    )

    gt_dir = os.path.join(
        dataset_dir,
        "gt",
    )

    if not os.path.isdir(
        input_dir
    ):
        raise FileNotFoundError(
            f"Missing input dir: {input_dir}"
        )

    if not os.path.isdir(
        gt_dir
    ):
        raise FileNotFoundError(
            f"Missing GT dir: {gt_dir}"
        )

    files = sorted(
        [
            f
            for f in os.listdir(
                input_dir
            )
            if (
                f.lower().endswith(
                    (".png", ".jpg", ".jpeg")
                )
                and not f.startswith(".")
                and not f.startswith("._")
            )
        ]
    )

    samples = []

    for f in files:

        gt_path = os.path.join(
            gt_dir,
            f,
        )

        if not os.path.isfile(
            gt_path
        ):
            continue

        samples.append(
            {
                "input_path": os.path.join(
                    input_dir,
                    f,
                ),
                "gt_path": gt_path,
                "out_name": f,
                "base": Path(f).stem,
            }
        )

    if len(samples) < TARGET_COUNT:
        raise RuntimeError(
            f"{dataset_dir}: only {len(samples)} valid "
            f"input/GT pairs found, but TARGET_COUNT={TARGET_COUNT}."
        )

    return samples[
        :TARGET_COUNT
    ]


def load_same_sensor_lr_rgb(
    input_path,
):

    img = Image.open(
        input_path
    ).convert(
        "RGB"
    )

    # Prepared input is already 128x128.
    # Resize is only a no-op safeguard for the model's fixed native input.
    img = img.resize(
        (
            FULL_LR_SIZE,
            FULL_LR_SIZE,
        ),
        Image.BILINEAR,
    )

    arr = (
        np.asarray(
            img
        )
        .astype(
            np.float32
        )
        / 255.0
    )

    return torch.from_numpy(
        arr
    ).permute(
        2,
        0,
        1,
    ).float()


# =========================
# MODEL
# =========================

def load_difffusr_model(
    checkpoint_path,
):
    """
    Keep official DiffFuSR / LiTSR-style loading unchanged.
    """

    print("=" * 72)
    print("Loading DiffFuSR model...")
    print("Repo:", DIFFFUSR_ROOT)
    print("Checkpoint:", checkpoint_path)
    print("Device info:", get_device_info())
    print("=" * 72)

    exp_path = os.path.dirname(
        os.path.dirname(
            checkpoint_path
        )
    )

    hparams_path = os.path.join(
        exp_path,
        "hparams.yaml",
    )

    if not os.path.exists(
        hparams_path
    ):
        raise FileNotFoundError(
            f"Cannot find hparams.yaml at {hparams_path}. "
            f"Check checkpoint path: {checkpoint_path}"
        )

    config = read_yaml(
        hparams_path
    )

    # The pretrained checkpoint was saved with storages on cuda:3.
    # When CUDA_VISIBLE_DEVICES exposes only one GPU, PyTorch sees only
    # logical cuda:0 and the raw Lightning loader otherwise tries to
    # deserialize directly onto the unavailable cuda:3.
    #
    # Load checkpoint storages on CPU first, then move the fully loaded
    # model to the selected DEVICE below.  This changes only checkpoint
    # deserialization placement; model weights / inputs / outputs remain
    # unchanged.
    _original_torch_load = torch.load

    def _torch_load_map_to_cpu(*args, **kwargs):
        kwargs["map_location"] = "cpu"
        return _original_torch_load(*args, **kwargs)

    torch.load = _torch_load_map_to_cpu

    try:
        model = load_model(
            config,
            checkpoint_path,
            strict=False,
        )
    finally:
        torch.load = _original_torch_load

    model.to(
        DEVICE
    )

    model.eval()

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    parameter_size = format_parameter_count(
        parameter_count
    )

    print("DiffFuSR model loaded.")
    print(
        "Parameter size:",
        parameter_size,
    )

    return (
        model,
        config,
        parameter_size,
    )


# =========================
# NORMALIZATION
# =========================

def maybe_normalize_with_config(
    x,
    config,
    band_indices,
):
    """
    Preserve the old notebook's PairedImageDataset-like normalization.
    """

    args = config.data_module.args

    mean = args.get(
        "mean",
        None,
    )

    std = args.get(
        "std",
        None,
    )

    if mean is None or std is None:
        return x

    mean = torch.tensor(
        mean
    ).float()

    std = torch.tensor(
        std
    ).float()

    # mean/std can be 12-band or 3-band.
    if len(mean) >= max(
        band_indices
    ) + 1:

        mean = mean[
            band_indices
        ]

        std = std[
            band_indices
        ]

    elif len(mean) == len(
        band_indices
    ):
        pass

    else:

        print(
            "Warning: config mean/std shape does not match bands. "
            "Skip normalization."
        )

        return x

    mean = mean.view(
        -1,
        1,
        1,
    ).to(
        x.device
    )

    std = std.view(
        -1,
        1,
        1,
    ).to(
        x.device
    )

    return (
        x
        - mean
    ) / (
        std
        + 1e-8
    )


# =========================
# PATCH SPLIT / STITCH
# =========================

def split_128_to_four_64(
    x,
):
    """
    x: (3,128,128)
    returns TL, TR, BL, BR 64x64 patches.
    """

    assert x.shape[-2:] == (
        FULL_LR_SIZE,
        FULL_LR_SIZE,
    ), (
        f"Expected 128x128, got {x.shape}"
    )

    return [
        x[:, 0:64, 0:64],
        x[:, 0:64, 64:128],
        x[:, 64:128, 0:64],
        x[:, 64:128, 64:128],
    ]


def stitch_four_256(
    patches,
):
    """
    Four 3x256x256 patches -> one 3x512x512 image.
    """

    assert len(
        patches
    ) == 4

    top = torch.cat(
        [
            patches[0],
            patches[1],
        ],
        dim=-1,
    )

    bottom = torch.cat(
        [
            patches[2],
            patches[3],
        ],
        dim=-1,
    )

    return torch.cat(
        [
            top,
            bottom,
        ],
        dim=-2,
    )


# =========================
# MODEL INFERENCE PER PATCH
# =========================

def run_model_on_patch(
    model,
    lr_patch_rgb,
    config,
    name="patch",
):
    """
    Keep the old official test_step_lr_hr_paired API unchanged.
    Dummy HR exists only because the model's test_step expects paired data.
    """

    lr_patch_rgb = (
        lr_patch_rgb
        .to(
            DEVICE
        )
        .float()
    )

    lr_patch_rgb_norm = (
        maybe_normalize_with_config(
            lr_patch_rgb,
            config=config,
            band_indices=RGB_BANDS,
        )
    )

    lr_batch = (
        lr_patch_rgb_norm
        .unsqueeze(
            0
        )
    )

    dummy_hr = torch.zeros(
        1,
        3,
        PATCH_SR_SIZE,
        PATCH_SR_SIZE,
        device=DEVICE,
        dtype=torch.float32,
    )

    batch = (
        lr_batch,
        dummy_hr,
        [name],
    )

    with torch.no_grad():

        rslt = (
            model.test_step_lr_hr_paired(
                batch
            )
        )

    if "raw_img_sr" in rslt:

        sr = rslt[
            "raw_img_sr"
        ]

        if sr.ndim == 4:
            sr = sr[0]

        sr = (
            sr.detach()
            .cpu()
            .float()
        )

        if sr.max() > 2:
            sr = sr / 255.0

        return torch.clamp(
            sr,
            0.0,
            1.0,
        )

    if "log_img_sr" in rslt:

        sr = rslt[
            "log_img_sr"
        ]

        if isinstance(
            sr,
            torch.Tensor,
        ):

            if sr.ndim == 4:
                sr = sr[0]

            sr = (
                sr.detach()
                .cpu()
                .float()
            )

            if sr.max() > 2:
                sr = sr / 255.0

            return torch.clamp(
                sr,
                0.0,
                1.0,
            )

        if isinstance(
            sr,
            np.ndarray,
        ):

            arr = sr

            if (
                arr.ndim == 3
                and arr.shape[-1] == 3
            ):
                arr = np.transpose(
                    arr,
                    (2, 0, 1),
                )

            arr = arr.astype(
                np.float32
            )

            if arr.max() > 2:
                arr = arr / 255.0

            return torch.from_numpy(
                np.clip(
                    arr,
                    0,
                    1,
                )
            ).float()

    raise RuntimeError(
        f"Cannot find SR image in model output keys: {rslt.keys()}"
    )


# =========================
# FULL IMAGE DIFFFUSR
# =========================

def run_difffusr_stitched(
    model,
    config,
    samples,
    load_lr_fn,
    out_dir,
    debug_patch_dir,
    dataset_name,
    parameter_size,
):

    ensure_dir(
        out_dir
    )

    ensure_dir(
        debug_patch_dir
    )

    existing = count_expected_outputs(
        out_dir,
        samples,
    )

    if existing >= TARGET_COUNT:

        print(
            f"{dataset_name}: DiffFuSR outputs already have "
            f"{existing}/{TARGET_COUNT} images. Skip inference."
        )

        RUN_INFO[
            dataset_name
        ] = {
            "version": "DiffFuSR",
            "checkpoint": DIFFFUSR_CHECKPOINT,
            "generation date": datetime.now().strftime(
                "%Y-%m-%d"
            ),
            "inference time": "N/A (0 newly generated)",
            "parameter size": parameter_size,
            "output size": f"{FULL_SR_SIZE}x{FULL_SR_SIZE}",
            "seed": SEED_INFO,
            "device info": get_device_info(),
        }

        return

    print()
    print("=" * 72)
    print(
        f"Running {dataset_name}: "
        f"{len(samples)} full images"
    )
    print(
        f"Existing outputs: "
        f"{existing}/{TARGET_COUNT}"
    )
    print("=" * 72)

    inference_times = []

    for sample_id, sample in enumerate(
        tqdm(
            samples,
            total=TARGET_COUNT,
            desc=dataset_name,
        )
    ):

        # Each dataset restarts from sample_id=0.
        seed = BASE_SEED + sample_id

        out_path = os.path.join(
            out_dir,
            sample[
                "out_name"
            ],
        )

        SEED_ROWS.append(
            {
                "dataset": dataset_name,
                "sample_id": sample_id,
                "seed": seed,
                "input_filename": os.path.basename(
                    sample["input_path"]
                ),
                "output_filename": sample["out_name"],
            }
        )

        if os.path.exists(
            out_path
        ):
            continue

        # Reproducible per-image RNG: sample_id i -> seed i.
        set_sample_seed(seed)

        lr_rgb_full = load_lr_fn(
            sample[
                "input_path"
            ]
        )

        patches_lr = split_128_to_four_64(
            lr_rgb_full
        )

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        patches_sr = []

        for idx, patch in enumerate(
            patches_lr
        ):

            patch_name = (
                f"{sample['base']}_patch{idx}"
            )

            sr_patch = run_model_on_patch(
                model,
                patch,
                config,
                name=patch_name,
            )

            patches_sr.append(
                sr_patch
            )

            patch_save_path = os.path.join(
                debug_patch_dir,
                f"{patch_name}.png",
            )

            if not os.path.exists(
                patch_save_path
            ):
                save_rgb_tensor_png(
                    sr_patch,
                    patch_save_path,
                )

        stitched = stitch_four_256(
            patches_sr
        )

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        inference_time = (
            time.perf_counter()
            - start_time
        )

        inference_times.append(
            inference_time
        )

        save_rgb_tensor_png(
            stitched,
            out_path,
        )

    final_count = count_expected_outputs(
        out_dir,
        samples,
    )

    if final_count != TARGET_COUNT:
        raise RuntimeError(
            f"{dataset_name}: inference incomplete. "
            f"Expected {TARGET_COUNT}, found {final_count}."
        )

    if inference_times:

        avg_time = (
            sum(
                inference_times
            )
            / len(
                inference_times
            )
        )

        inference_time_text = (
            f"{avg_time:.4f} s/image "
            f"({len(inference_times)} newly generated)"
        )

    else:

        inference_time_text = (
            "N/A (0 newly generated)"
        )

    RUN_INFO[
        dataset_name
    ] = {
        "version": "DiffFuSR",
        "checkpoint": DIFFFUSR_CHECKPOINT,
        "generation date": datetime.now().strftime(
            "%Y-%m-%d"
        ),
        "inference time": inference_time_text,
        "parameter size": parameter_size,
        "output size": f"{FULL_SR_SIZE}x{FULL_SR_SIZE}",
        "seed": SEED_INFO,
        "device info": get_device_info(),
    }

    print(
        f"{dataset_name} DiffFuSR inference finished: "
        f"{final_count}/{TARGET_COUNT}"
    )


# =========================
# BICUBIC BASELINE
# =========================

def run_bicubic_stitched(
    samples,
    load_lr_fn,
    out_dir,
    dataset_name,
):
    """
    Keep the old baseline protocol exactly:
    128x128 -> four 64x64 patches -> each 256x256 -> stitch 512x512.
    """

    ensure_dir(
        out_dir
    )

    existing = count_expected_outputs(
        out_dir,
        samples,
    )

    if existing >= TARGET_COUNT:

        print(
            f"{dataset_name}: Bicubic outputs already have "
            f"{existing}/{TARGET_COUNT} images. Skip baseline."
        )

        return

    print(
        f"Running {dataset_name} bicubic 4-patch baseline "
        f"on {len(samples)} images..."
    )

    for sample in tqdm(
        samples,
        total=TARGET_COUNT,
        desc=f"{dataset_name}_bicubic",
    ):

        out_path = os.path.join(
            out_dir,
            sample[
                "out_name"
            ],
        )

        if os.path.exists(
            out_path
        ):
            continue

        lr_rgb_full = load_lr_fn(
            sample[
                "input_path"
            ]
        )

        patches_lr = split_128_to_four_64(
            lr_rgb_full
        )

        patches_sr = []

        for patch in patches_lr:

            sr_patch = resize_tensor(
                patch,
                PATCH_SR_SIZE,
            )

            patches_sr.append(
                sr_patch
            )

        stitched = stitch_four_256(
            patches_sr
        )

        save_rgb_tensor_png(
            stitched,
            out_path,
        )

    final_count = count_expected_outputs(
        out_dir,
        samples,
    )

    if final_count != TARGET_COUNT:
        raise RuntimeError(
            f"{dataset_name}: bicubic incomplete. "
            f"Expected {TARGET_COUNT}, found {final_count}."
        )

    print(
        f"{dataset_name} bicubic baseline finished."
    )


# =========================
# METRICS
# =========================

def evaluate(
    metrics,
    real_dir,
    gen_dir,
    name,
):

    results = metrics.compute(
        real_dir=real_dir,
        gen_dir=gen_dir,
        dataset_name=name,
    )

    print(
        f"\n==== {name} Metrics ===="
    )

    for k, v in results.items():

        if isinstance(
            v,
            (
                int,
                float,
                np.integer,
                np.floating,
            ),
        ):
            print(
                f"{k}: {float(v):.4f}"
            )
        else:
            print(
                f"{k}: {v}"
            )

    return results


# =========================
# SAVE RUN INFO
# =========================

def save_run_info():

    rows = []

    for dataset_name in [
        "DiffFuSR_S2_10m_to_NEON_2p5m",
        "DiffFuSR_S2_40m_to_10m",
    ]:

        if dataset_name not in RUN_INFO:
            continue

        rows.append(
            {
                "dataset": dataset_name,
                **RUN_INFO[
                    dataset_name
                ],
            }
        )

    info_df = pd.DataFrame(
        rows
    )

    info_path = os.path.join(
        OUTPUT_ROOT,
        "difffusr_generation_info.csv",
    )

    info_df.to_csv(
        info_path,
        index=False,
    )

    print()
    print("=" * 72)
    print("DIFFFUSR RUN INFO")
    print("=" * 72)

    print(
        info_df.to_string(
            index=False
        )
    )

    print()
    print(
        "Run info saved:",
        info_path,
    )


# =========================
# SAVE SEED MAP
# =========================

def save_seed_map():

    seed_df = pd.DataFrame(
        SEED_ROWS,
        columns=[
            "dataset",
            "sample_id",
            "seed",
            "input_filename",
            "output_filename",
        ],
    )

    seed_path = os.path.join(
        OUTPUT_ROOT,
        "difffusr_sr_seed_map.csv",
    )

    seed_df.to_csv(
        seed_path,
        index=False,
    )

    print(
        "Seed map saved:",
        seed_path,
    )


# =========================
# MAIN
# =========================

def main():

    ensure_dir(
        OUTPUT_ROOT
    )

    ensure_dir(
        S2_DIFFFUSR_OUT
    )

    ensure_dir(
        S2_BICUBIC_OUT
    )

    ensure_dir(
        RGB_DIFFFUSR_OUT
    )

    ensure_dir(
        RGB_BICUBIC_OUT
    )

    ensure_dir(
        S2_DEBUG_PATCH_DIR
    )

    ensure_dir(
        RGB_DEBUG_PATCH_DIR
    )

    print(
        "Device info:",
        get_device_info(),
    )

    (
        model,
        config,
        parameter_size,
    ) = load_difffusr_model(
        DIFFFUSR_CHECKPOINT
    )

    # -------------------------------------------------
    # 1) Cross-sensor:
    # dataset_s2/input/tif 128x128 S2 10m
    # -> dataset_s2/gt 512x512 NEON 2.5m
    # -------------------------------------------------

    s2_samples = load_cross_sensor_samples(
        S2_DATA
    )

    run_difffusr_stitched(
        model=model,
        config=config,
        samples=s2_samples,
        load_lr_fn=load_cross_sensor_lr_rgb,
        out_dir=S2_DIFFFUSR_OUT,
        debug_patch_dir=S2_DEBUG_PATCH_DIR,
        dataset_name="DiffFuSR_S2_10m_to_NEON_2p5m",
        parameter_size=parameter_size,
    )

    run_bicubic_stitched(
        samples=s2_samples,
        load_lr_fn=load_cross_sensor_lr_rgb,
        out_dir=S2_BICUBIC_OUT,
        dataset_name="Bicubic_S2_10m_to_NEON_2p5m",
    )

    # -------------------------------------------------
    # 2) Same-sensor:
    # dataset_rgb/input 128x128 synthetic S2 40m
    # -> dataset_rgb/gt 512x512 native S2 10m
    # -------------------------------------------------

    rgb_samples = load_same_sensor_samples(
        RGB_DATA
    )

    run_difffusr_stitched(
        model=model,
        config=config,
        samples=rgb_samples,
        load_lr_fn=load_same_sensor_lr_rgb,
        out_dir=RGB_DIFFFUSR_OUT,
        debug_patch_dir=RGB_DEBUG_PATCH_DIR,
        dataset_name="DiffFuSR_S2_40m_to_10m",
        parameter_size=parameter_size,
    )

    run_bicubic_stitched(
        samples=rgb_samples,
        load_lr_fn=load_same_sensor_lr_rgb,
        out_dir=RGB_BICUBIC_OUT,
        dataset_name="Bicubic_S2_40m_to_10m",
    )

    # -------------------------------------------------
    # Metrics: preserve the old ImageMetrics interface.
    # -------------------------------------------------

    metrics = ImageMetrics(
        device="cpu"
    )

    s2_difffusr_results = evaluate(
        metrics,
        real_dir=os.path.join(
            S2_DATA,
            "gt",
        ),
        gen_dir=S2_DIFFFUSR_OUT,
        name="DiffFuSR_S2_10m_to_NEON_2p5m_4patch_64to256_stitched512",
    )

    if hasattr(
        metrics,
        "fid"
    ):
        try:
            metrics.fid.reset()
        except Exception:
            pass

    s2_bicubic_results = evaluate(
        metrics,
        real_dir=os.path.join(
            S2_DATA,
            "gt",
        ),
        gen_dir=S2_BICUBIC_OUT,
        name="Bicubic_S2_10m_to_NEON_2p5m_4patch_64to256_stitched512",
    )

    if hasattr(
        metrics,
        "fid"
    ):
        try:
            metrics.fid.reset()
        except Exception:
            pass

    rgb_difffusr_results = evaluate(
        metrics,
        real_dir=os.path.join(
            RGB_DATA,
            "gt",
        ),
        gen_dir=RGB_DIFFFUSR_OUT,
        name="DiffFuSR_S2_40m_to_10m_4patch_64to256_stitched512",
    )

    if hasattr(
        metrics,
        "fid"
    ):
        try:
            metrics.fid.reset()
        except Exception:
            pass

    rgb_bicubic_results = evaluate(
        metrics,
        real_dir=os.path.join(
            RGB_DATA,
            "gt",
        ),
        gen_dir=RGB_BICUBIC_OUT,
        name="Bicubic_S2_40m_to_10m_4patch_64to256_stitched512",
    )

    # Keep the old summary filename unchanged.
    results_df = pd.DataFrame(
        [
            s2_difffusr_results,
            s2_bicubic_results,
            rgb_difffusr_results,
            rgb_bicubic_results,
        ],
        index=[
            "DiffFuSR_S2_10m_to_NEON_2p5m_4patch_64to256_stitched512",
            "Bicubic_S2_10m_to_NEON_2p5m_4patch_64to256_stitched512",
            "DiffFuSR_S2_40m_to_10m_4patch_64to256_stitched512",
            "Bicubic_S2_40m_to_10m_4patch_64to256_stitched512",
        ],
    )

    save_path = os.path.join(
        OUTPUT_ROOT,
        "metrics_summary_difffusr_4patch.csv",
    )

    results_df.to_csv(
        save_path
    )

    print()
    print(
        f"Metrics saved to {save_path}"
    )

    print(
        results_df
    )

    save_run_info()
    save_seed_map()


if __name__ == "__main__":
    main()
