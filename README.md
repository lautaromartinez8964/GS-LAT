# GS-LAT

**Hybrid Geometric–Statistical Local Adaptive Thresholding for SAR Images: Water Segmentation as a Test Case**

GS-LAT is a self-contained, training-free local adaptive thresholding framework for segmenting dark targets (such as open water and flood inundation) from a single-band SAR raster. It operates directly on supplied native backscatter values—linear power, amplitude DN, or decibels—without logarithmic pre-conversion, auxiliary data, or per-scene parameter tuning.

Ordered cross-boundary strip profiles drive both branches of the algorithm:
- **Geometric branch**: constructs a boundary-supported threshold field `T_geom(x)` and a continuous geometric support weight `q(x)` in `[0, 1]`.
- **Empirical statistical branch**: builds two non-parametric scene-wide class histograms from the same profile core and bank samples, computes a single-pass neighborhood local prior `pi(x)`, and derives a minimum-risk statistical threshold field `T_stat(x)`.
- **Support-weighted fusion**: combines both fields via `T(x) = q(x) * T_geom(x) + [1 - q(x)] * T_stat(x)`.

See [METHOD.md](METHOD.md) for a step-by-step overview of the processing workflow.

## Installation

Python 3.10 or newer is required. From the repository root:

```bash
python -m pip install .
```

To install the verified dependency versions used during testing:

```bash
python -m pip install -r requirements-verified.txt
python -m pip install --no-deps .
```

## Usage

Run GS-LAT on a single-band, georeferenced SAR GeoTIFF:

```bash
# Linear power or amplitude DN (strictly positive valid values)
gs-lat --input sar_power.tif --output-dir run_power --representation positive

# Product already supplied in decibels (dB)
gs-lat --input sar_db.tif --output-dir run_db --representation db
```

`python -m gslat.cli` is an equivalent entry point.

Notes:
- `--representation` is explicit (`positive` for strictly positive linear power or amplitude DN; `db` for supplied finite dB values of either sign).
- Mark invalid pixels using GeoTIFF NoData or an internal/sidecar validity mask, and decode stored scale factors before running.
- Provide a georeferenced raster with a meaningful pixel size (preferably a projected CRS with square pixels) and a fresh output directory.

## Outputs

All GeoTIFF outputs preserve the input raster grid and CRS:

| File | Description |
| --- | --- |
| `mask.tif` | Final binary mask (`1` = dark/water target, `0` = other valid pixel, `255` = NoData). |
| `seed.tif`, `core.tif`, `edges.tif` | Initial histogram seed, D3E5 core, and Canny candidate edges. |
| `support.tif`, `support_strength.tif`, `geometry_weight.tif` | Geometric support mask and continuous support weight `q(x)`. |
| `anchor.tif`, `statistical_threshold.tif`, `threshold.tif` | Geometric field `T_geom(x)`, statistical field `T_stat(x)`, and fused threshold `T(x)` in native input units. |
| `prior.tif` | Single-pass local dark-class prior `pi(x)`. |
| `run.json` | Input SHA-256 hash, software versions, and run diagnostics. |

## Tests

Run the unit test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

## License

This repository is released under the MIT License; see [LICENSE](LICENSE).
