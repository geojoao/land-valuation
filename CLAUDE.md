# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Brazilian rural property (land) valuation model using Ecological Inference with Expectation-Maximization (EM) algorithms. The core problem: individual farm-level features exist, but price targets are only available at the municipal aggregate level (VTI — Valor da Terra Nua). The model disaggregates municipal prices to individual farms.

## Environment & Commands

This project uses `uv` for dependency management.

```bash
# Install dependencies
uv sync

# Launch Jupyter Lab
uv run jupyter lab

# Run a specific notebook from CLI
uv run jupyter nbconvert --to notebook --execute em_geospatial_improved.ipynb
```

## Data Files

- `df_final.parquet` — main dataset (~46MB): individual farm features including MapBiomas land-use categories, irrigation, second crop, soil texture, and WKB geometry
- `munis_vti.csv` — municipal-level VTI price targets (the aggregate constraint)
- `em_geospatial_predictions.parquet` — v2 EM model output
- `em_geospatial_quantile_predictions.parquet` — quantile regression variant output
- `resultado_precificacao.parquet` — final pricing results from earlier approach

## Notebook Architecture

The main modeling work lives in Jupyter notebooks, not a Python package:

| Notebook | Role |
|---|---|
| `em_geospatial_improved.ipynb` | **Current main model (v2)** — full EM pipeline with geospatial features |
| `em_geospatial_quantile.ipynb` | Quantile regression variant of v2 |
| `em_geospatial_exploration.ipynb` | Feature engineering exploration and visualization |
| `em_geospatial_improved_output.ipynb` | Output/results analysis for v2 |
| `modelo_ecological_inference.ipynb` | Original v1 classical EI approach |
| `analisys.ipynb` | Spatial join utilities and preprocessing |

`analisys.py` contains reusable utility functions for spatial joins (SNCI/SIGEF with municipalities) and farm-municipality matching.

## EM Algorithm Structure

**E-Step**: Ridge regression (preferred over LightGBM for smoother within-municipality ranking) to rank farms within each municipality.

**M-Step**: LightGBM trained on calibrated prices + geospatial coordinates (lat/lon extracted from WKB centroids) to learn cross-municipality price patterns.

**Calibration**: A shrinkage parameter `α` controls how strongly individual predictions are pulled toward the municipal aggregate. The notebooks include sensitivity analysis over `α` values.

**Convergence**: Iterative EM until predictions stabilize across iterations.

## Key Implementation Details

- Farm geometries are stored as WKB in parquet; centroids are extracted to lat/lon for geospatial features
- Municipal boundaries come from `geobr` (Brazilian official data)
- The model produces percentile estimates (P5, P50, P95) per municipality, not just point predictions
- All code and comments are in Brazilian Portuguese
