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
from omegaconf import OmegaConf

import torch.nn.functional as F
import rasterio


# =========================
# SERVER PATH
# =========================

# LDSR-S2 / OpenSR repository on the server.
#
# IMPORTANT:
# The old notebook used the repository-relative path
#     opensr_model/configs/config_10m.yaml
# and the server checkout is ./LDSR-S2.
#
# Resolve the repo from THIS SCRIPT'S location so the code does not
# invent a "-main" directory name and does not depend on the shell cwd.
LDSRS2_ROOT = str(
    Path(__file__).resolve().parent
)

if LDSRS2_ROOT in sys.path:
    sys.path.remove(LDSRS2_ROOT)

sys.path.insert(0, LDSRS2_ROOT)

import opensr_model

# Use the same SR benchmark metrics implementation used by the other SR tests.
DIFFUSIONSAT_ROOT = "./DiffusionSat-main"

if DIFFUSIONSAT_ROOT in sys.path:
    sys.path.remove(DIFFUSIONSAT_ROOT)

sys.path.insert(0, DIFFUSIONSAT_ROOT)

try:
    from metrics_utils_sr import ImageMetrics
except ImportError:
    from metrics_utils import ImageMetrics


# =========================
# DATASET PATHS
# =========================
#
# Same datasets as DiffusionSat SR:
#
# dataset_s2:
#   S2 10 m -> NEON 2.5 m
#   cross-sensor SR
#
# dataset_rgb:
#   synthetic S2 40 m -> native S2 10 m
#   same-sensor SR
#
# =========================

DATA_ROOT = os.path.join(
    DIFFUSIONSAT_ROOT,
    "datasets",
    "sr",
)

S2_DATA = os.path.join(
    DATA_ROOT,
    "dataset_s2",
)

RGB_DATA = os.path.join(
    DATA_ROOT,
    "dataset_rgb",
)


# =========================
# OUTPUT PATHS
# =========================

OUTPUT_ROOT = os.path.join(
    LDSRS2_ROOT,
    "outputs_opensr_128to512",
)

# Keep the old cross-sensor output naming.
S2_OPENSR_OUT = os.path.join(
    OUTPUT_ROOT,
    "opensr_s2_128to512",
)

S2_BICUBIC_OUT = os.path.join(
    OUTPUT_ROOT,
    "bicubic_s2_128to512",
)

S2_GT_512_DIR = os.path.join(
    OUTPUT_ROOT,
    "gt_512",
)

# Keep the old same-sensor output naming.
RGB_OPENSR_OUT = os.path.join(
    OUTPUT_ROOT,
    "opensr_s2_40m_to_10m_128to512",
)

RGB_BICUBIC_OUT = os.path.join(
    OUTPUT_ROOT,
    "bicubic_s2_40m_to_10m_128to512",
)

RGB_GT_512_DIR = os.path.join(
    OUTPUT_ROOT,
    "s2_10m_gt_512",
)


# =========================
# MODEL CONFIG
# =========================

# Keep the old LDSR-S2 config unchanged.
# Exact config used by the old notebook:
#     opensr_model/configs/config_10m.yaml
CONFIG_PATH = os.path.join(
    LDSRS2_ROOT,
    "opensr_model",
    "configs",
    "config_10m.yaml",
)


# =========================
# SETTINGS
# =========================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TARGET_COUNT = 1000

# Keep the old LDSR-S2 sampling setting unchanged.
SAMPLING_STEPS = 100

# Keep the old native 4x SR interface unchanged:
# 128x128 RGB+NIR -> 512x512 RGB+NIR.
LR_SIZE = 128
SR_SIZE = 512

# Unified benchmark rule:
# EACH dataset independently uses sample_id i -> seed i.
BASE_SEED = 0
SEED_INFO = f"{BASE_SEED}-{BASE_SEED + TARGET_COUNT - 1}"

RUN_INFO = {}
SEED_ROWS = []


# =========================
# BAND SETTING
# =========================
#
# Sentinel-2 band order in TIFF:
# 0:B1, 1:B2, 2:B3, 3:B4, 4:B5, 5:B6,
# 6:B7, 7:B8, 8:B8A, 9:B9, 10:B11, 11:B12
#
# LDSR-S2 / OpenSR expects RGB+NIR.
# Keep the old notebook selection exactly:
# [R,G,B,NIR] = [B4,B3,B2,B8]
# =========================

OPENSR_BANDS = [
    3,
    2,
    1,
    7,
]


# =========================
# DEVICE / INFO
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


def set_sample_seed(seed):
    """
    Benchmark seed rule:
    sample_id 0...999 -> seed 0...999.

    The second SR dataset restarts from seed 0.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
# BASIC UTILS
# =========================

def ensure_dir(path):
    os.makedirs(
        path,
        exist_ok=True,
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
    x:
      (4,H,W), (1,4,H,W), or (3,H,W)

    Keep old output behavior:
    save the first three channels as RGB PNG.
    """

    if x.ndim == 4:
        x = x[0]

    rgb = (
        x[:3]
        .detach()
        .cpu()
        .float()
    )

    rgb = torch.clamp(
        rgb,
        0.0,
        1.0,
    )

    arr = (
        rgb.permute(
            1,
            2,
            0,
        ).numpy()
        * 255.0
    ).round().astype(
        np.uint8
    )

    return Image.fromarray(
        arr
    )


def count_expected_outputs(
    folder,
    samples,
):

    if not os.path.isdir(
        folder
    ):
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


# =========================
# SENTINEL-2 TIFF LOADING
# =========================

def load_s2_rgbnir_tif(tif_path):
    """
    Read Sentinel-2 TIFF and return RGB+NIR in [0,1].
    Output: torch.Tensor (4,H,W)

    This preserves the old LDSR-S2 model input.
    """

    with rasterio.open(
        tif_path
    ) as src:
        arr = src.read()

    if arr.shape[0] <= max(
        OPENSR_BANDS
    ):
        raise ValueError(
            f"{tif_path} only has {arr.shape[0]} bands, "
            f"but need indices {OPENSR_BANDS}"
        )

    arr = arr[
        OPENSR_BANDS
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


# =========================
# CROSS-SENSOR DATASET
# dataset_s2:
# S2 10m -> NEON 2.5m
# =========================

def load_cross_sensor_samples(
    dataset_dir,
):

    tif_dir = os.path.join(
        dataset_dir,
        "input",
        "tif",
    )

    meta_dir = os.path.join(
        dataset_dir,
        "meta",
    )

    gt_dir = os.path.join(
        dataset_dir,
        "gt",
    )

    if not os.path.isdir(
        tif_dir
    ):
        raise FileNotFoundError(
            f"Cannot find tif input dir: {tif_dir}"
        )

    if not os.path.isdir(
        meta_dir
    ):
        raise FileNotFoundError(
            f"Cannot find meta dir: {meta_dir}"
        )

    if not os.path.isdir(
        gt_dir
    ):
        raise FileNotFoundError(
            f"Cannot find GT dir: {gt_dir}"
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

        meta_path = os.path.join(
            meta_dir,
            base + ".json",
        )

        out_name = (
            base
            + ".png"
        )

        gt_path = os.path.join(
            gt_dir,
            out_name,
        )

        if not os.path.isfile(
            meta_path
        ):
            continue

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
                "meta_path": meta_path,
                "gt_path": gt_path,
                "out_name": out_name,
                "base": base,
            }
        )

    if len(samples) < TARGET_COUNT:
        raise RuntimeError(
            f"{dataset_dir}: only {len(samples)} valid "
            f"input/meta/GT samples found, "
            f"but TARGET_COUNT={TARGET_COUNT}."
        )

    return samples[
        :TARGET_COUNT
    ]


def load_cross_sensor_lr(
    sample,
):

    # Old notebook:
    # S2 RGBNIR TIFF -> enforce 128x128 -> LDSR-S2.
    lr = load_s2_rgbnir_tif(
        sample[
            "input_path"
        ]
    )

    lr = resize_tensor(
        lr,
        LR_SIZE,
    )

    return lr


def prepare_cross_sensor_gt_512(
    samples,
    out_dir,
):

    """
    Preserve old cross-sensor GT behavior:
    use dataset_s2/gt and ensure 512x512 RGB.
    """

    ensure_dir(
        out_dir
    )

    for sample in tqdm(
        samples,
        desc="prepare_cross_sensor_gt",
    ):

        dst_path = os.path.join(
            out_dir,
            sample[
                "out_name"
            ],
        )

        if os.path.isfile(
            dst_path
        ):
            continue

        img = Image.open(
            sample[
                "gt_path"
            ]
        ).convert(
            "RGB"
        )

        img = img.resize(
            (
                SR_SIZE,
                SR_SIZE,
            ),
            Image.BICUBIC,
        )

        img.save(
            dst_path
        )


# =========================
# SAME-SENSOR DATASET
# dataset_rgb:
# synthetic S2 40m -> native S2 10m
# =========================

def load_same_sensor_samples(
    dataset_dir,
):

    # LDSR-S2 requires RGB+NIR.
    # The prepared benchmark keeps the native 12-band S2 source here.
    multispectral_dir = os.path.join(
        dataset_dir,
        "gt_multispectral_12band",
    )

    gt_dir = os.path.join(
        dataset_dir,
        "gt",
    )

    meta_dir = os.path.join(
        dataset_dir,
        "meta",
    )

    if not os.path.isdir(
        multispectral_dir
    ):
        raise FileNotFoundError(
            "LDSR-S2 requires RGB+NIR, but the prepared "
            f"12-band source directory was not found: {multispectral_dir}"
        )

    if not os.path.isdir(
        gt_dir
    ):
        raise FileNotFoundError(
            f"Cannot find GT dir: {gt_dir}"
        )

    files = sorted(
        [
            f
            for f in os.listdir(
                multispectral_dir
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

        meta_path = os.path.join(
            meta_dir,
            base + ".json",
        )

        if not os.path.isfile(
            gt_path
        ):
            continue

        # Meta is part of the prepared benchmark.
        # Do not reject the sample if the LDSR-S2 model itself
        # does not consume metadata.
        samples.append(
            {
                "source_path": os.path.join(
                    multispectral_dir,
                    f,
                ),
                "meta_path": (
                    meta_path
                    if os.path.isfile(meta_path)
                    else None
                ),
                "gt_path": gt_path,
                "out_name": out_name,
                "base": base,
            }
        )

    if len(samples) < TARGET_COUNT:
        raise RuntimeError(
            f"{dataset_dir}: only {len(samples)} valid "
            f"same-sensor samples found, "
            f"but TARGET_COUNT={TARGET_COUNT}."
        )

    return samples[
        :TARGET_COUNT
    ]


def load_same_sensor_lr(
    sample,
):

    # Preserve the old same-sensor LDSR-S2 construction:
    # native S2 10m -> 512x512 -> downsample 4x to 128x128
    # = synthetic S2 40m model input.
    gt_10m = load_s2_rgbnir_tif(
        sample[
            "source_path"
        ]
    )

    gt_10m = resize_tensor(
        gt_10m,
        SR_SIZE,
    )

    lr_40m = resize_tensor(
        gt_10m,
        LR_SIZE,
    )

    return lr_40m


def prepare_same_sensor_gt_512(
    samples,
    out_dir,
):

    """
    Preserve the old same-sensor LDSR-S2 target construction:
    native Sentinel-2 10m RGB+NIR -> 512x512,
    save RGB for evaluation.
    """

    ensure_dir(
        out_dir
    )

    for sample in tqdm(
        samples,
        desc="prepare_same_sensor_gt",
    ):

        dst_path = os.path.join(
            out_dir,
            sample[
                "out_name"
            ],
        )

        if os.path.isfile(
            dst_path
        ):
            continue

        gt = load_s2_rgbnir_tif(
            sample[
                "source_path"
            ]
        )

        gt = resize_tensor(
            gt,
            SR_SIZE,
        )

        img = tensor_to_rgb_pil(
            gt
        )

        img.save(
            dst_path
        )


# =========================
# MODEL
# =========================

def load_opensr_model():

    print("=" * 72)
    print("Loading OpenSR / LDSR-S2 model...")
    print("LDSR-S2 root:", LDSRS2_ROOT)
    print("Config:", CONFIG_PATH)
    print("Device info:", get_device_info())
    print("=" * 72)

    if not os.path.isdir(
        LDSRS2_ROOT
    ):
        raise FileNotFoundError(
            f"Cannot find LDSR-S2 repository: {LDSRS2_ROOT}"
        )

    if not os.path.isfile(
        CONFIG_PATH
    ):
        raise FileNotFoundError(
            "Cannot find the exact config used by the old notebook:\n"
            f"  {CONFIG_PATH}\n"
            "Expected repository layout:\n"
            f"  {LDSRS2_ROOT}/opensr_model/configs/config_10m.yaml"
        )

    config = OmegaConf.load(
        CONFIG_PATH
    )

    # Keep old model initialization exactly.
    model = opensr_model.SRLatentDiffusion(
        config,
        device=DEVICE,
    )

    # Keep old pretrained loading exactly.
    model.load_pretrained(
        config.ckpt_version
    )

    model.eval()

    assert model.training is False, (
        "Model must be in eval mode."
    )

    try:
        parameter_count = sum(
            p.numel()
            for p in model.parameters()
        )
        parameter_size = format_parameter_count(
            parameter_count
        )
    except Exception:
        parameter_size = "unknown"

    checkpoint_info = str(
        config.ckpt_version
    )

    print("OpenSR / LDSR-S2 model loaded.")
    print(
        "Checkpoint version:",
        checkpoint_info,
    )
    print(
        "Parameter size:",
        parameter_size,
    )

    return (
        model,
        checkpoint_info,
        parameter_size,
    )


# =========================
# LDSR-S2 INFERENCE
# =========================

def run_opensr(
    model,
    samples,
    load_lr_fn,
    out_dir,
    dataset_name,
    checkpoint_info,
    parameter_size,
):

    ensure_dir(
        out_dir
    )

    existing = count_expected_outputs(
        out_dir,
        samples,
    )

    if existing >= TARGET_COUNT:

        print(
            f"{dataset_name}: LDSR-S2 outputs already have "
            f"{existing}/{TARGET_COUNT} images. Skip inference."
        )

        # Still record all sample ID / seed mappings on resume.
        for sample_id, sample in enumerate(
            samples
        ):

            SEED_ROWS.append(
                {
                    "dataset": dataset_name,
                    "sample_id": sample_id,
                    "seed": BASE_SEED + sample_id,
                    "input_filename": (
                        os.path.basename(
                            sample.get(
                                "input_path",
                                sample.get(
                                    "source_path",
                                    "",
                                ),
                            )
                        )
                    ),
                    "output_filename": sample[
                        "out_name"
                    ],
                }
            )

        RUN_INFO[
            dataset_name
        ] = {
            "version": "LDSR-S2 / OpenSR",
            "checkpoint": checkpoint_info,
            "generation date": datetime.now().strftime(
                "%Y-%m-%d"
            ),
            "sampling steps": SAMPLING_STEPS,
            "inference time": "N/A (0 newly generated)",
            "parameter size": parameter_size,
            "input size": f"{LR_SIZE}x{LR_SIZE} RGB+NIR",
            "output size": f"{SR_SIZE}x{SR_SIZE} RGB",
            "seed": SEED_INFO,
            "device info": get_device_info(),
        }

        return

    print()
    print("=" * 72)
    print(
        f"Running {dataset_name}: "
        f"{len(samples)} samples"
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

        # Each dataset independently restarts at seed 0.
        seed = BASE_SEED + sample_id

        input_filename = os.path.basename(
            sample.get(
                "input_path",
                sample.get(
                    "source_path",
                    "",
                ),
            )
        )

        SEED_ROWS.append(
            {
                "dataset": dataset_name,
                "sample_id": sample_id,
                "seed": seed,
                "input_filename": input_filename,
                "output_filename": sample[
                    "out_name"
                ],
            }
        )

        out_path = os.path.join(
            out_dir,
            sample[
                "out_name"
            ],
        )

        if os.path.isfile(
            out_path
        ):
            continue

        # Unified benchmark RNG rule.
        set_sample_seed(
            seed
        )

        lr = load_lr_fn(
            sample
        )

        # Preserve old model input:
        # (1,4,128,128), float32.
        lr = (
            lr.unsqueeze(0)
            .to(DEVICE)
            .to(torch.float32)
        )

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        with torch.no_grad():

            # Keep old LDSR-S2 inference API unchanged.
            sr = model.forward(
                lr,
                sampling_steps=SAMPLING_STEPS,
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

        # Keep old output:
        # save RGB channels of the 4-band SR tensor as PNG.
        out_img = tensor_to_rgb_pil(
            sr
        )

        out_img.save(
            out_path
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
        "version": "LDSR-S2 / OpenSR",
        "checkpoint": checkpoint_info,
        "generation date": datetime.now().strftime(
            "%Y-%m-%d"
        ),
        "sampling steps": SAMPLING_STEPS,
        "inference time": inference_time_text,
        "parameter size": parameter_size,
        "input size": f"{LR_SIZE}x{LR_SIZE} RGB+NIR",
        "output size": f"{SR_SIZE}x{SR_SIZE} RGB",
        "seed": SEED_INFO,
        "device info": get_device_info(),
    }

    print(
        f"{dataset_name} LDSR-S2 inference finished: "
        f"{final_count}/{TARGET_COUNT}"
    )


# =========================
# BICUBIC BASELINE
# =========================

def run_bicubic_baseline(
    samples,
    load_lr_fn,
    out_dir,
    dataset_name,
):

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
        f"Running {dataset_name} bicubic baseline "
        f"on {len(samples)} samples..."
    )

    for sample in tqdm(
        samples,
        total=TARGET_COUNT,
        desc=dataset_name + "_bicubic",
    ):

        out_path = os.path.join(
            out_dir,
            sample[
                "out_name"
            ],
        )

        if os.path.isfile(
            out_path
        ):
            continue

        # Same RGB+NIR model input.
        lr = load_lr_fn(
            sample
        )

        # Keep old bicubic baseline behavior:
        # RGB channels, 128 -> 512.
        rgb = lr[
            :3
        ]

        rgb_512 = resize_tensor(
            rgb,
            SR_SIZE,
        )

        out_img = tensor_to_rgb_pil(
            rgb_512
        )

        out_img.save(
            out_path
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

def _is_hidden_or_appledouble(name):

    return (
        name.startswith(".")
        or name.startswith("._")
    )


def _list_visible_images(folder):

    if not os.path.isdir(folder):
        return []

    return sorted(
        [
            f
            for f in os.listdir(folder)
            if (
                f.lower().endswith(
                    (".png", ".jpg", ".jpeg")
                )
                and not _is_hidden_or_appledouble(f)
            )
        ]
    )


def _audit_metric_source(
    folder,
    samples,
    label,
):

    expected = {
        sample["out_name"]
        for sample in samples
    }

    visible = set(
        _list_visible_images(folder)
    )

    hidden = sorted(
        [
            f
            for f in os.listdir(folder)
            if (
                f.lower().endswith(
                    (".png", ".jpg", ".jpeg")
                )
                and _is_hidden_or_appledouble(f)
            )
        ]
    )

    missing = sorted(
        expected - visible
    )

    extras = sorted(
        visible - expected
    )

    print()
    print(
        f"[metric audit] {label}"
    )
    print(
        f"  expected benchmark images: {len(expected)}"
    )
    print(
        f"  visible image files in raw dir: {len(visible)}"
    )
    print(
        f"  extra old/non-benchmark images: {len(extras)}"
    )
    print(
        f"  hidden/AppleDouble image-like files: {len(hidden)}"
    )
    print(
        f"  missing expected images: {len(missing)}"
    )

    if extras:
        print(
            "  example extras:",
            extras[:5],
        )

    if hidden:
        print(
            "  example hidden:",
            hidden[:5],
        )

    if missing:
        print(
            "  example missing:",
            missing[:5],
        )

    if missing:
        raise RuntimeError(
            f"{label}: missing {len(missing)} expected benchmark images. "
            "Metrics are not allowed to run on an incomplete set."
        )


def _prepare_clean_metric_view(
    source_dir,
    samples,
    view_dir,
    label,
):
    """
    Build an exact 1000-image evaluation view containing ONLY the
    benchmark filenames.

    This prevents:
      1) old 50-sample outputs from being mixed into the new 1000 run;
      2) macOS AppleDouble files such as ._049_water.png from being read
         by metrics_utils_sr.py.

    Symlinks are used, so no image is re-encoded and no pixels change.
    """

    _audit_metric_source(
        source_dir,
        samples,
        label,
    )

    ensure_dir(
        view_dir
    )

    # Remove anything from an earlier metric view.
    for name in os.listdir(
        view_dir
    ):

        path = os.path.join(
            view_dir,
            name,
        )

        if (
            os.path.islink(path)
            or os.path.isfile(path)
        ):
            os.unlink(
                path
            )

    for sample in samples:

        name = sample[
            "out_name"
        ]

        src_path = os.path.abspath(
            os.path.join(
                source_dir,
                name,
            )
        )

        dst_path = os.path.join(
            view_dir,
            name,
        )

        if not os.path.isfile(
            src_path
        ):
            raise FileNotFoundError(
                f"{label}: missing expected file: {src_path}"
            )

        # Validate that PIL can actually decode the expected image.
        try:
            with Image.open(
                src_path
            ) as im:
                im.verify()
        except Exception as e:
            raise RuntimeError(
                f"{label}: invalid image: {src_path}: {e}"
            ) from e

        os.symlink(
            src_path,
            dst_path,
        )

    clean_files = _list_visible_images(
        view_dir
    )

    if len(clean_files) != TARGET_COUNT:
        raise RuntimeError(
            f"{label}: clean metric view should contain "
            f"{TARGET_COUNT} images, found {len(clean_files)}."
        )

    print(
        f"[metric audit] clean view ready: "
        f"{view_dir} ({len(clean_files)} images)"
    )


def evaluate(
    metrics,
    real_dir,
    gen_dir,
    samples,
    name,
):

    # Never give metrics_utils_sr.py the raw output directories.
    # The raw dirs can contain old benchmark images or macOS ._* files.
    metric_root = os.path.join(
        OUTPUT_ROOT,
        "_metric_views",
        name,
    )

    real_view = os.path.join(
        metric_root,
        "real",
    )

    gen_view = os.path.join(
        metric_root,
        "gen",
    )

    _prepare_clean_metric_view(
        real_dir,
        samples,
        real_view,
        label=name + " / real",
    )

    _prepare_clean_metric_view(
        gen_dir,
        samples,
        gen_view,
        label=name + " / generated",
    )

    results = metrics.compute(
        real_dir=real_view,
        gen_dir=gen_view,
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
# SAVE INFO
# =========================

def save_run_info():

    rows = []

    for dataset_name in [
        "LDSR_S2_10m_to_NEON_2p5m",
        "LDSR_S2_40m_to_10m",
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
        "ldsrs2_generation_info.csv",
    )

    info_df.to_csv(
        info_path,
        index=False,
    )

    print()
    print("=" * 72)
    print("LDSR-S2 RUN INFO")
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
        "ldsrs2_sr_seed_map.csv",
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

    print(
        "Device info:",
        get_device_info(),
    )

    # -------------------------
    # Samples
    # -------------------------

    s2_samples = load_cross_sensor_samples(
        S2_DATA
    )

    rgb_samples = load_same_sensor_samples(
        RGB_DATA
    )

    # -------------------------
    # GT preparation
    # -------------------------

    prepare_cross_sensor_gt_512(
        s2_samples,
        S2_GT_512_DIR,
    )

    prepare_same_sensor_gt_512(
        rgb_samples,
        RGB_GT_512_DIR,
    )

    # -------------------------
    # Model
    # -------------------------

    (
        model,
        checkpoint_info,
        parameter_size,
    ) = load_opensr_model()

    # =================================================
    # 1) Cross-sensor:
    # S2 10m 128x128 -> NEON 2.5m 512x512
    # =================================================

    run_opensr(
        model=model,
        samples=s2_samples,
        load_lr_fn=load_cross_sensor_lr,
        out_dir=S2_OPENSR_OUT,
        dataset_name="LDSR_S2_10m_to_NEON_2p5m",
        checkpoint_info=checkpoint_info,
        parameter_size=parameter_size,
    )

    run_bicubic_baseline(
        samples=s2_samples,
        load_lr_fn=load_cross_sensor_lr,
        out_dir=S2_BICUBIC_OUT,
        dataset_name="Bicubic_S2_10m_to_NEON_2p5m",
    )

    # =================================================
    # 2) Same-sensor:
    # synthetic S2 40m 128x128 -> native S2 10m 512x512
    # =================================================

    run_opensr(
        model=model,
        samples=rgb_samples,
        load_lr_fn=load_same_sensor_lr,
        out_dir=RGB_OPENSR_OUT,
        dataset_name="LDSR_S2_40m_to_10m",
        checkpoint_info=checkpoint_info,
        parameter_size=parameter_size,
    )

    run_bicubic_baseline(
        samples=rgb_samples,
        load_lr_fn=load_same_sensor_lr,
        out_dir=RGB_BICUBIC_OUT,
        dataset_name="Bicubic_S2_40m_to_10m",
    )

    # -------------------------
    # Metrics
    # -------------------------

    metrics = ImageMetrics(
        device="cpu"
    )

    s2_opensr_results = evaluate(
        metrics,
        real_dir=S2_GT_512_DIR,
        gen_dir=S2_OPENSR_OUT,
        samples=s2_samples,
        name="OpenSR_S2_10m_to_NEON_2p5m_128to512",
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
        real_dir=S2_GT_512_DIR,
        gen_dir=S2_BICUBIC_OUT,
        samples=s2_samples,
        name="Bicubic_S2_10m_to_NEON_2p5m_128to512",
    )

    if hasattr(
        metrics,
        "fid"
    ):
        try:
            metrics.fid.reset()
        except Exception:
            pass

    rgb_opensr_results = evaluate(
        metrics,
        real_dir=RGB_GT_512_DIR,
        gen_dir=RGB_OPENSR_OUT,
        samples=rgb_samples,
        name="OpenSR_S2_40m_to_10m_128to512",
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
        real_dir=RGB_GT_512_DIR,
        gen_dir=RGB_BICUBIC_OUT,
        samples=rgb_samples,
        name="Bicubic_S2_40m_to_10m_128to512",
    )

    # Combined summary for both benchmark tasks.
    results_df = pd.DataFrame(
        [
            s2_opensr_results,
            s2_bicubic_results,
            rgb_opensr_results,
            rgb_bicubic_results,
        ],
        index=[
            "OpenSR_S2_10m_to_NEON_2p5m_128to512",
            "Bicubic_S2_10m_to_NEON_2p5m_128to512",
            "OpenSR_S2_40m_to_10m_128to512",
            "Bicubic_S2_40m_to_10m_128to512",
        ],
    )

    save_path = os.path.join(
        OUTPUT_ROOT,
        "metrics_summary_opensr_128to512.csv",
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
