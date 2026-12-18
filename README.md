# AgroHSI-Recon

**Deep Learning-Based Hyperspectral Image (HSI) Reconstruction for Agricultural Quality Assessment**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Dataset](https://img.shields.io/badge/Dataset-Agro--HSR-green)
![Platform](https://img.shields.io/badge/Platform-Kaggle%20%7C%20Colab%20%7C%20Local-lightgrey)

B.Tech Minor Project (BIT 451), Department of Information Technology, Indira Gandhi Delhi Technical University for Women (IGDTUW), New Delhi.

---

## Overview

Hyperspectral imaging (HSI) can estimate internal produce quality non-destructively, but HSI cameras are expensive and hard to operate. RGB cameras are cheap and everywhere, but they capture only three colour channels.

**AgroHSI-Recon** asks a simple question: *can a 31-band hyperspectral cube (400–1000 nm) be reconstructed from an ordinary RGB image, and is that reconstructed cube actually useful for predicting sweet potato quality (Brix, dry matter content, firmness)?*

The project is organised into two stages and evaluates both reconstruction fidelity and downstream usefulness:

| Stage | Model | Task |
|---|---|---|
| **Step 1: RGB baseline** | ImageNet-pretrained ResNet18 (11.18 M params) | RGB image → Brix, DMC, firmness |
| **Step 2: RGB-to-HSI reconstruction** | Residual U-Net (5.92 M params) | RGB `3×512×512` → HSI `31×512×512` |
| **Downstream prediction** | HSI-CNN (0.60 M params) and PLSR | Reconstructed / measured HSI → Brix, DMC, firmness |

Three input modalities are compared on identical samples: **RGB**, **reconstructed HSI**, and **measured HSI** (as the reference).

## Hypotheses

- **H1, reconstruction fidelity:** the U-Net reconstructs 31-band cubes with lower error in the visible range than in the NIR range.
- **H2, reconstructed HSI vs RGB:** prediction errors from reconstructed HSI are comparable to or lower than the RGB baseline.
- **H3, reconstructed HSI vs measured HSI:** measured HSI gives lower errors than reconstructed HSI, particularly for DMC and firmness.

## Dataset

[**Agro-HSR**](https://doi.org/10.1016/j.compag.2025.111103) (Monjur et al., *Computers and Electronics in Agriculture*, 2025), a public sweet potato dataset captured with a Specim IQ camera under controlled lighting.

| Item | Value |
|---|---|
| Varieties | Bayou Belle, Orleans, Murasaki |
| Paired RGB–HSI images | 1,322 (train 1,040 / test 282) |
| Spectral bands | 31 (uniformly sampled from the original 204 bands, 400–1000 nm) |
| Image size | 512 × 512 |
| Quality-labelled samples | 141 potatoes (2 images each) with Brix, DMC (%), firmness (N) |

> The dataset is **not** included in this repository. Please download it from the original source and follow its license and terms of use.

## Pipeline

1. **Quality control:** scan for corrupt files, non-finite values and constant bands.
2. **RGB–HSI alignment:** all 8 dihedral (D8) transforms are tested; Transform 4 gives |corr| = 0.990 versus a maximum of 0.507 for the others.
3. **Normalisation and foreground mask:** train-only HSI scaling; RGB-derived foreground mask (IoU 0.986 with the HSI mask). About 86% of pixels are background, so **foreground metrics are the primary measure**.
4. **Leakage-free splits:** both images of a potato always stay in the same partition (70/15/15 sample-level split for quality; buffered contiguous blocks for reconstruction).
5. **Step 1:** ResNet18 regression with per-image loss weighting; predictions averaged to the sample level.
6. **Step 2:** residual U-Net trained on 256×256 patches (MSE, AMP, plateau LR scheduler, early stopping), full-image inference.
7. **Downstream:** HSI-CNN and PLSR (12 components) on reconstructed vs measured HSI.
8. **Statistical validation:** repeated 5×5 cross-validation and paired bootstrap on all 141 labelled samples.

## Results

### RGB baseline (ResNet18, held-out test, n = 21)

| Target | MAE | RMSE | R² |
|---|---|---|---|
| Brix | 0.687 | 0.805 | 0.761 |
| DMC | 1.330 | 1.741 | 0.935 |
| Firmness | 1.393 | 1.811 | 0.890 |

### HSI reconstruction (foreground metrics vs measured HSI)

| Split | PSNR (dB) | SSIM | SAM (°) | ERGAS |
|---|---|---|---|---|
| Validation (n = 100) | 24.78 | 0.832 | 3.71 | 14.84 |
| Test (n = 282) | 20.46 | 0.722 | 4.89 | 33.74 |

Reconstruction error is lower in the visible range (400–600 nm) and increases in the NIR (700–1000 nm), consistent with the dataset authors' observation beyond ~650 nm. Full-image PSNR (32.17 dB on test) includes background and is therefore optimistic.

### Repeated 5×5 cross-validation (PLSR, 141 samples), RMSE

| Features | Brix | DMC | Firmness |
|---|---|---|---|
| Mean RGB (3) | 1.041 | 3.964 | 3.072 |
| Reconstructed HSI (31) | 1.028 | 3.326 | 2.729 |
| Measured HSI (31) | 1.074 | 2.011 | 1.943 |

### Hypothesis outcome

| Hypothesis | Verdict |
|---|---|
| H1 | Supported with limitations |
| H2 | Partly supported (reconstructed HSI beats mean RGB on all three targets, but the improvement is statistically significant only for **DMC**) |
| H3 | Supported for DMC and firmness, not for Brix |

**Takeaway:** reconstructed HSI carries useful spectral information (significantly better DMC prediction than mean RGB features), but it cannot yet replace directly measured HSI.

### Notebook map

| Cells | Module |
|---|---|
| 1–6 | Environment setup, dataset access, loading, preprocessing, D8 alignment, leakage-free splits |
| 7–10 | Step 1: RGB ResNet18 baseline (training and evaluation) |
| 11–15 | Step 2: RGB-to-HSI residual U-Net (training, evaluation, spectral inference and interpolation) |
| 14A–14D | SSIM / SAM / ERGAS, val-vs-test diagnosis, simple-baseline comparison, optional multi-seed runs |
| 16–19 | HSI quality models (HSI-CNN, PLSR) and final RGB vs reconstructed vs measured comparison |
| 19B | Repeated 5×5 cross-validation and paired bootstrap |

## Getting Started

### Requirements

- Python 3.10+
- PyTorch + torchvision (CUDA GPU strongly recommended; experiments used a Tesla T4)
- `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `Pillow`, `h5py`, `tifffile`, `openpyxl`

```bash
pip install torch torchvision numpy pandas scipy scikit-learn matplotlib pillow h5py tifffile openpyxl
```

### Run on Kaggle (recommended)

1. Upload `Notebook.ipynb` to Kaggle and enable a **GPU** accelerator.
2. Attach the Agro-HSR dataset via **Add Input**.
3. Run all cells in order. The notebook auto-detects the dataset (`DATA_MODE = "auto"`).

### Run on Colab or locally

1. Download Agro-HSR and set `DATA_MODE` (`"zip"` or `"kaggle_input"`) and `ZIP_PATH` / `KAGGLE_INPUT_DIR` in **Cell 2**.
2. Run the notebook top to bottom. Outputs go to `./AgroXAI_Recon` (or your Google Drive on Colab).

### Useful switches

| Flag | Where | Purpose |
|---|---|---|
| `QUICK_TEST = True` | Cell 1 | 2-epoch smoke test to verify the pipeline |
| `SEED = 42` | Cell 1 | Global random seed |
| `RUN_MULTI_SEED = True` | Cell 14D | Optional multi-seed reconstruction (~2 h per extra seed on a T4) |
| `RUN_GT_REFERENCE` | Cell 17 | Train the measured-HSI reference models |

Training is checkpointed and resumable, and existing run folders are versioned rather than overwritten.

## Training Configuration

| | Step 1: ResNet18 | Step 2: Residual U-Net |
|---|---|---|
| Input → output | `3×512×512` → 3 values | `3×512×512` → `31×512×512` |
| Loss | Weighted regression loss | MSE (normalised HSI) |
| Learning rate | 1e-4, halved on plateau | 2e-4, halved on plateau |
| Best epoch | 20 (stopped at 32) | 32 (stopped at 42) |
| Training time | ~3 s/epoch | ~2 h 11 min |
| Hardware | Kaggle, Tesla T4 | Kaggle, Tesla T4 |
| Seed | 42 | 42 |

## Limitations

- Only **141** potatoes have quality labels and the held-out test set has just **21**, so comparisons are statistically fragile. Repeated CV is used to compensate.
- The 31 wavelengths come from `linspace(400, 1000, 31)` and are **not** taken from camera calibration metadata, so wavelength-based results are approximate.
- 61- and 101-band cubes are interpolations and contain no new measured spectral information.
- Reconstruction results come from a **single seed (42)**.
- Test images are darker with smaller foreground regions than validation images, which contributes to a 4.32 dB foreground PSNR gap.
- Results are valid for sweet potatoes imaged with a Specim IQ camera under controlled lab lighting; generalisation to other produce, sensors or field conditions is untested.

## Future Work (Step 3)

An explainability and reliability study of the RGB and reconstructed-HSI models:

- Grad-CAM++ spatial explanations
- SHAP spectral-band attribution
- Explanation stability across multiple random seeds (SSIM for heatmaps, Spearman ρ for band rankings)
- Comparison of RGB, reconstructed-HSI and measured-HSI explanations
- Investigation of shortcut learning (e.g. relying on variety colour instead of quality cues)

## Authors

- **Laavanya Kushwaha** (IT)
- **Nilakshi Shree** (AIML)

**Supervisor:** Prof. Arun Sharma, Professor, Department of Information Technology, and Dean, Academic Affairs, IGDTUW

## Citation

If you use this work, please cite the report (manuscript currently under review at multiple conferences):

```bibtex
@techreport{agrohsirecon2026,
  title       = {AgroHSI-Recon: Deep Learning-Based HSI Reconstruction for Agricultural Quality Assessment},
  author      = {Kushwaha, Laavanya and Shree, Nilakshi and Sharma, Arun},
  institution = {Indira Gandhi Delhi Technical University for Women},
  year        = {2026},
  note        = {B.Tech Minor Project Report (BIT 451)}
}
```

Please also cite the dataset:

> O. Monjur, M. T. Ahmed, G. Chowdhary, and M. Kamruzzaman, "Agro-HSR: The first large-scale agricultural-focused hyperspectral dataset for deep learning-based image reconstruction and quality prediction," *Computers and Electronics in Agriculture*, vol. 239, p. 111103, 2025. doi:10.1016/j.compag.2025.111103

## Acknowledgements

Thanks to Prof. Arun Sharma for guidance throughout the project, and to the Agro-HSR authors for releasing the dataset.

## License

Add a license of your choice here (e.g. MIT for the code). The Agro-HSR dataset remains under its own original terms.
