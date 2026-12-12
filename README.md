# UG-HVW Global Sea Surface Wind Correction

Code accompanying *Correcting Global Sea Surface Wind Forecasts Using High-Wind Weighting and Underestimation Gating*.

## 1. Overview

UG-HVW fine-tunes a wind–pressure-constrained 3D SwinUNet to jointly correct global GFS 10-m wind speed and direction. The model takes 10-m zonal and meridional winds and mean sea level pressure at 0, 24, 48, 72, 96, and 120 h. ERA5 provides the reference. The fine-tuning loss uses square-root staircase weights and applies additional weight to high-wind samples underestimated by the model.

## 2. Environment

The original jobs used a Python 3.8 / PyTorch 2.3 environment. The scripts also import NumPy, pandas, h5py, xarray, Zarr (v2 API), numcodecs, TensorBoard, timm, and torchsummary. Install a PyTorch build compatible with your CUDA setup.

## 3. Data preparation

- [GFS forecasts](https://gdex.ucar.edu/datasets/d084001/)
- [ERA5 single-level reanalysis](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download)

Prepare the paired global 0.25° inputs on the same grid and align ERA5 by forecast valid time. The entry points expect preprocessed monthly stores and the 2015–2022 standardization stores. Fine-tuning uses 2015–2022 training data, 2023 validation data, the baseline checkpoint, ERA5 percentile thresholds, an SST mask, and density climatology. Inference uses the 2024 inputs, the UG-HVW checkpoint, and a land-cover mask. The companion data link will be added once the archive is available.

## 4. Usage

Inspect the arguments before running the scripts:

```bash
python train.py --help
python test.py --help
```

Set data, model, and output paths in the entry points or through their command-line arguments. Run from the repository root. Defaults use `data/processed/` for the monthly Zarr inputs and standardization stores, `data/ancillary/` for the SST and land-cover files, `checkpoints/swinunet_mae.pt` for the baseline checkpoint, and `checkpoints/ug_hvw/best.pt` for the fine-tuned checkpoint. Inference writes to `outputs/2024/`. Use the original standardization stores with the released checkpoints. Inference checks the checkpoint architecture and weighting settings independently of the directories where the files are stored.

The six weighting thresholds in lead-time order are P89, P90, P90, P90, P89, and P88. The square-root exponent is 0.5 and the weight cap is 5. The training and inference scripts retain the study configuration.
## 5. Code layout

- `model.py` implements the 3D SwinUNet.
- `physics_loss.py` contains the wind–pressure constraint and loss diagnostics.
- `wind_weighting.py` loads ERA5 percentile thresholds and provides the weighting primitives.
- `high_wind_loss.py` implements the lead-time weighting and underestimation gate.
- `train.py` fine-tunes the baseline. `test.py` generates corrected forecasts.
