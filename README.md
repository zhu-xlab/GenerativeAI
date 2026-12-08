<h1 align="center">Generative AI in Remote Sensing:<br>A Unified Perspective from Tasks to Foundation Models</h1>

<p align="center"><b>Sirui Wang · Jiang He · Natalia Blasco Andreo · Zhitong Xiong · Xiao Xiang Zhu</b></p>
<p align="center">2026 · Research benchmark and evaluation repository</p>

<p align="center">
  <a href="https://github.com/zhu-xlab/GenerativeAI"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github" alt="Code"></a>
  <a href="Evaluation/"><img src="https://img.shields.io/badge/Benchmark-3%20tasks-2474a6" alt="Benchmark"></a>
  <a href="#model-zoo"><img src="https://img.shields.io/badge/Model%20runners-16-287d65" alt="Model runners"></a>
  <a href="Evaluation/remote_sensing_bibliometrics/"><img src="https://img.shields.io/badge/Bibliometrics-OpenAlex-7865ad" alt="Bibliometrics"></a>
</p>

<p align="center"><a href="#news">News</a> · <a href="#overview">Overview</a> · <a href="#model-zoo">Model Zoo</a> · <a href="#getting-started">Getting Started</a> · <a href="#evaluation">Evaluation</a> · <a href="#citation">Citation</a></p>

<p align="center"><img src="assets/figure_02.png" width="100%" alt="Overview of generative AI in remote sensing: EO modalities, tasks, core concepts, foundation models and future trends"></p>

## News

- **2026-12-08** — Updated the repository with 16 model-specific runners across three generation tasks, six evaluation scripts, a consolidated Sen2SRLite runner, dependency specifications, and bibliometric analysis resources.
- **2026-06** — Initial benchmark release, covering text-to-image, mask/layout-to-image, and super-resolution evaluation.

## Overview

This repository accompanies *Generative AI in Remote Sensing: A Unified Perspective from Tasks to Foundation Models*. It provides model-specific inference runners and evaluation utilities for reproducible comparisons of generative AI methods in Earth observation.

The benchmark covers three complementary tasks:

| Task | Benchmark inputs indicated by the runners | Output | Runners |
| --- | --- | --- | ---: |
| **Text-to-image (T2I)** | ChatEarthNet / BigEarthNet | Images conditioned on text | 7 |
| **Mask/layout-to-image (M2I)** | EarthSynth, masks and OSM layouts | Images conditioned on spatial information | 5 |
| **Super-resolution (SR)** | Sen2NEON | Higher-resolution imagery | 4 |

The repository is intended for evaluation and reproduction, rather than a replacement for the original model implementations. Model-specific environments and official checkpoints should be obtained from the respective upstream projects.

## Model Zoo

### T2I

| Model | Inference / benchmark runner |
| --- | --- |
| CRS-Diff | [`run_crsdiff_chatearthnet_bigearthnet1000_with_runinfo.py`](T2I/run_crsdiff_chatearthnet_bigearthnet1000_with_runinfo.py) |
| DiffusionSat | [`run_diffusionsat_chatearthnet_bigearthnet1000_with_runinfo.py`](T2I/run_diffusionsat_chatearthnet_bigearthnet1000_with_runinfo.py) |
| FLUX.1 | [`run_flux1_chatearthnet_bigearthnet1000_with_runinfo.py`](T2I/run_flux1_chatearthnet_bigearthnet1000_with_runinfo.py) |
| GeoRSSD | [`run_georssd_chatearthnet_bigearthnet1000_with_runinfo.py`](T2I/run_georssd_chatearthnet_bigearthnet1000_with_runinfo.py) |
| GeoSynth | [`run_geosynth_chatearthnet_bigearthnet1000_with_runinfo_fixed.py`](T2I/run_geosynth_chatearthnet_bigearthnet1000_with_runinfo_fixed.py) |
| Stable Diffusion 3.5 | [`run_sd35_chatearthnet_bigearthnet1000_with_runinfo.py`](T2I/run_sd35_chatearthnet_bigearthnet1000_with_runinfo.py) |
| Text2Earth | [`run_text2earth_chatearthnet_bigearthnet1000_with_runinfo_fixed.py`](T2I/run_text2earth_chatearthnet_bigearthnet1000_with_runinfo_fixed.py) |

### M2I

| Model | Inference / benchmark runner |
| --- | --- |
| GYOS / ControlEarth | [`run_GYOScontrolearth_mask_osm_earthsynth1000_with_runinfo.py`](M2I/run_GYOScontrolearth_mask_osm_earthsynth1000_with_runinfo.py) |
| CRS-Diff | [`run_crsdiff_mask_osm_earthsynth1000_with_runinfo.py`](M2I/run_crsdiff_mask_osm_earthsynth1000_with_runinfo.py) |
| EarthSynth | [`run_earthsynth_osm_earthsynth1000_with_runinfo.py`](M2I/run_earthsynth_osm_earthsynth1000_with_runinfo.py) |
| GeoSynth | [`run_geosynth_mask_osm_earthsynth1000_with_runinfo.py`](M2I/run_geosynth_mask_osm_earthsynth1000_with_runinfo.py) |
| VectorSynth | [`run_vectorsynth_mask_osm_earthsynth1000_with_runinfo.py`](M2I/run_vectorsynth_mask_osm_earthsynth1000_with_runinfo.py) |

### SR

| Model | Inference / benchmark runner |
| --- | --- |
| DiffFuSR | [`run_difffusr_sr_sen2neon1000_seed0_999_with_deviceinfo.py`](SR/run_difffusr_sr_sen2neon1000_seed0_999_with_deviceinfo.py) |
| LDSR-S2 | [`run_ldsrs2_sr_sen2neon1000_seed0_999_with_deviceinfo.py`](SR/run_ldsrs2_sr_sen2neon1000_seed0_999_with_deviceinfo.py) |
| Sen2SRLite | [`run_sen2srlite.py`](SR/run_sen2srlite.py) |
| SR4RS | [`run_sr4rs_sr_sen2neon1000_seed0_999_with_deviceinfo.py`](SR/run_sr4rs_sr_sen2neon1000_seed0_999_with_deviceinfo.py) |

## Repository Structure

```text
GenerativeAI/
├── T2I/                         # Text-to-image runners
├── M2I/                         # Mask/layout-to-image runners
├── SR/                          # Super-resolution runners
├── Evaluation/
│   ├── metrics_utils_t2i.py
│   ├── metrics_utils_m2i.py
│   ├── metrics_utils_sr.py
│   ├── m2i_ema_metrics.py
│   ├── m2i_proxy_metrics.py
│   ├── m2i_semantic_crossfit.py
│   └── remote_sensing_bibliometrics/
├── assets/
│   └── figure_02.png
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/zhu-xlab/GenerativeAI.git
cd GenerativeAI
```

### 2. Configure the environment

Use the released [requirements.txt](requirements.txt) as a dependency reference. Install the original model environment and checkpoint according to its upstream instructions. Do not assume a single environment is compatible with every model.

```bash
python -m pip install -r requirements.txt
```

### 3. Prepare the benchmark data

The following is a recommended local organization, not a claim that the data are bundled in this repository. Configure each runner with the actual locations of your inputs, reference imagery and checkpoints.

```text
Data/
├── Inputs/
│   ├── T2I/
│   ├── M2I/
│   └── SR/
└── Results/
    ├── T2I/
    ├── M2I/
    └── SR/
```

### 4. Run inference

Choose the corresponding runner from the model zoo. Inspect its configuration and supported arguments before execution. For scripts exposing an argparse interface, use `--help` to inspect available options; otherwise consult the configuration in the script.

```bash
# Example entry points (inspect configuration before running)
python T2I/run_text2earth_chatearthnet_bigearthnet1000_with_runinfo_fixed.py --help
python M2I/run_earthsynth_osm_earthsynth1000_with_runinfo.py --help
python SR/run_sen2srlite.py --help
```

Keep generated filenames aligned with the corresponding inputs and references. Record the model checkpoint, environment, seed and preprocessing settings for reproducibility.

## Evaluation

The evaluation scripts now reside in [`Evaluation/`](Evaluation/), rather than at the repository root.

```bash
python Evaluation/metrics_utils_t2i.py --help
python Evaluation/metrics_utils_m2i.py --help
python Evaluation/metrics_utils_sr.py --help
```

| Task | Main evaluation utility | Metric families described in the benchmark |
| --- | --- | --- |
| T2I | [metrics_utils_t2i.py](Evaluation/metrics_utils_t2i.py) | FID, CLIPScore, BLIP similarity, semantic consistency, NIQE, BRISQUE |
| M2I | [metrics_utils_m2i.py](Evaluation/metrics_utils_m2i.py) | FID, CLIPScore, BLIP similarity, semantic consistency, LPIPS, NIQE, BRISQUE |
| SR | [metrics_utils_sr.py](Evaluation/metrics_utils_sr.py) | PSNR, SSIM, LPIPS, NIQE, BRISQUE, SAM |

Additional M2I evaluation resources:

- [EMA metrics](Evaluation/m2i_ema_metrics.py)
- [Proxy metrics](Evaluation/m2i_proxy_metrics.py)
- [Semantic cross-fitting](Evaluation/m2i_semantic_crossfit.py)

Consult the corresponding scripts for exact metric definitions, arguments and dependencies. Class-level semantic consistency should not be interpreted as pixel-level layout alignment. SAM computed on RGB bands is a spectral-angle proxy, not a full hyperspectral fidelity measurement.

Comparisons are diagnostic rather than a definitive leaderboard: differences in training data, checkpoints, conditioning inputs, spatial resolution and generation randomness should be considered when interpreting results.

## Bibliometric Analysis

The repository also includes OpenAlex-based bibliometric analysis resources under [`Evaluation/remote_sensing_bibliometrics/`](Evaluation/remote_sensing_bibliometrics/).

| Resource | File |
| --- | --- |
| Methods and limitations | [METHODS_AND_LIMITATIONS.txt](Evaluation/remote_sensing_bibliometrics/METHODS_AND_LIMITATIONS.txt) |
| Generative AI counts | [openalex_generative_counts.csv](Evaluation/remote_sensing_bibliometrics/openalex_generative_counts.csv) |
| Task-only counts | [openalex_task_only_counts.csv](Evaluation/remote_sensing_bibliometrics/openalex_task_only_counts.csv) |
| Task table | [openalex_generative_task_table.tex](Evaluation/remote_sensing_bibliometrics/openalex_generative_task_table.tex) |
| Query audit | [query_audit.csv](Evaluation/remote_sensing_bibliometrics/query_audit.csv) |
| Screening sample | [screening_sample.csv](Evaluation/remote_sensing_bibliometrics/screening_sample.csv) |

## Citation

If you use this benchmark, please cite the accompanying work:

```bibtex
@article{wang2026generative,
  title   = {Generative AI in Remote Sensing: A Unified Perspective from Tasks to Foundation Models},
  author  = {Wang, Sirui and He, Jiang and Blasco Andreo, Natalia and Xiong, Zhitong and Zhu, Xiao Xiang},
  year    = {2026}
}
```

## Acknowledgements and Licensing

We thank the authors of the original models, datasets and open-source libraries. Please cite the corresponding upstream publications and observe their applicable software, checkpoint and data licenses. No blanket license for third-party materials is implied.

## Contact

For questions, please open a [GitHub issue](https://github.com/zhu-xlab/GenerativeAI/issues) or contact [Sirui Wang](mailto:sirui.wang@tum.de) or [Xiao Xiang Zhu](mailto:xiaoxiang.zhu@tum.de).
