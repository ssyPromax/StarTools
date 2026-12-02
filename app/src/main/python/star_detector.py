#!/usr/bin/env python3
"""Star point detection for JPG, PNG, TIFF and FITS images.

The detector estimates a slowly varying background, subtracts it, applies a
small Gaussian blur, thresholds by robust background noise, extracts connected
components, rejects common artifacts and writes JSON, CSV and a debug image.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


RASTER_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
FITS_EXTENSIONS = {".fits", ".fit", ".fts"}


@dataclass(frozen=True)
class Star:
    id: int
    x: float
    y: float
    brightness: float
    peak: float
    radius: float
    area: int
    snr: float


@dataclass
class DetectorConfig:
    max_stars: int = 30
    threshold_sigma: float = 4.5
    min_area: int = 3
    max_area: int = 600
    max_elongation: float = 3.5
    edge_margin: int = 5
    background_tile: int = 64
    blur_sigma: float = 0.8
    min_snr: float = 3.0
    connectivity: int = 8
    cloud_suppress: bool = True
    cloud_sigma: float = 5.0

    def validate(self) -> None:
        if self.max_stars < 1:
            raise ValueError("max_stars must be at least 1")
        if self.threshold_sigma <= 0 or self.blur_sigma < 0:
            raise ValueError("sigma values must be non-negative")
        if self.min_area < 1 or self.max_area < self.min_area:
            raise ValueError("invalid area limits")
        if self.max_elongation < 1:
            raise ValueError("max_elongation must be >= 1")
        if self.edge_margin < 0 or self.background_tile < 8:
            raise ValueError("edge_margin must be >= 0 and background_tile >= 8")
        if self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")


def _read_fits(path: Path) -> np.ndarray:
    try:
        from astropy.io import fits
    except ImportError as exc:
        raise RuntimeError(
            "FITS input requires Astropy. Install it with: pip install astropy"
        ) from exc

    with fits.open(path, memmap=False) as hdul:
        data = None
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None:
                data = np.asarray(hdu.data)
                break
    if data is None:
        raise ValueError(f"No image data found in FITS file: {path}")
    data = np.squeeze(data)
    while data.ndim > 2:
        data = data[0]
    if data.ndim != 2:
        raise ValueError(f"Expected a 2-D FITS image, got shape {data.shape}")
    return data.astype(np.float64, copy=False)


def _read_raster(path: Path) -> tuple[np.ndarray, Image.Image]:
    with Image.open(path) as source:
        source.load()
        original = ImageOps.exif_transpose(source)
        if original.mode in ("RGB", "RGBA", "CMYK", "YCbCr", "LAB", "HSV"):
            rgb = original.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float64)
            gray = (
                0.2126 * arr[..., 0]
                + 0.7152 * arr[..., 1]
                + 0.0722 * arr[..., 2]
            )
            return gray, rgb.copy()
        gray_image = original.convert("F")
        gray = np.asarray(gray_image, dtype=np.float64)
        return gray, _display_image(gray)


def load_image(path: str | Path) -> tuple[np.ndarray, Image.Image]:
    """Load an image and return (floating point grayscale, RGB preview)."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    suffix = image_path.suffix.lower()
    if suffix in FITS_EXTENSIONS:
        gray = _read_fits(image_path)
        return gray, _display_image(gray)
    if suffix in RASTER_EXTENSIONS:
        return _read_raster(image_path)
    raise ValueError(
        f"Unsupported image type '{suffix}'. "
        f"Supported: {sorted(RASTER_EXTENSIONS | FITS_EXTENSIONS)}"
    )


def _finite_values(image: np.ndarray) -> np.ndarray:
    values = image[np.isfinite(image)]
    if values.size == 0:
        raise ValueError("Image contains no finite pixel values")
    return values


def _display_image(gray: np.ndarray) -> Image.Image:
    values = _finite_values(gray)
    low, high = np.percentile(values, [0.5, 99.8])
    if not np.isfinite(high) or high <= low:
        low = float(np.min(values))
        high = float(np.max(values))
    scale = max(high - low, np.finfo(np.float64).eps)
    normalized = np.clip((np.nan_to_num(gray, nan=low) - low) / scale, 0, 1)
    display = np.power(normalized, 0.65)
    return Image.fromarray(np.uint8(display * 255), mode="L").convert("RGB")


def robust_sigma(values: np.ndarray) -> float:
    finite = _finite_values(values)
    median = float(np.median(finite))
    sigma = 1.4826 * float(np.median(np.abs(finite - median)))
    if sigma <= np.finfo(np.float64).eps:
        sigma = float(np.std(finite))
    return max(sigma, np.finfo(np.float64).eps)


def estimate_background(image: np.ndarray, tile_size: int = 64) -> np.ndarray:
    """Estimate a smooth background from robust medians in image tiles."""
    height, width = image.shape
    rows = math.ceil(height / tile_size)
    cols = math.ceil(width / tile_size)
    grid = np.empty((rows, cols), dtype=np.float32)
    global_median = float(np.median(_finite_values(image)))

    for row in range(rows):
        y0, y1 = row * tile_size, min((row + 1) * tile_size, height)
        for col in range(cols):
            x0, x1 = col * tile_size, min((col + 1) * tile_size, width)
            tile = image[y0:y1, x0:x1]
            finite = tile[np.isfinite(tile)]
            grid[row, col] = np.median(finite) if finite.size else global_median

    grid_image = Image.fromarray(grid, mode="F")
    resized = grid_image.resize((width, height), resample=Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float64)


def _gaussian_kernel1d(sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(math.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x * x) / (2 * sigma * sigma))
    return kernel / kernel.sum()


def _convolve_axis(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    radius = len(kernel) // 2
    padding = [(0, 0), (0, 0)]
    padding[axis] = (radius, radius)
    padded = np.pad(image, padding, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, window_shape=len(kernel), axis=axis
    )
    return np.tensordot(windows, kernel, axes=([-1], [0]))


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    kernel = _gaussian_kernel1d(sigma)
    if len(kernel) == 1:
        return image.copy()
    return _convolve_axis(_convolve_axis(image, kernel, 1), kernel, 0)


def _components(mask: np.ndarray, connectivity: int) -> Iterable[np.ndarray]:
    height, width = mask.shape
    visited = np.zeros(mask.shape, dtype=bool)
    ys, xs = np.nonzero(mask)
    if connectivity == 8:
        neighbors = (
            (-1, -1), (-1, 0), (-1, 1), (0, -1),
            (0, 1), (1, -1), (1, 0), (1, 1),
        )
    else:
        neighbors = ((-1, 0), (0, -1), (0, 1), (1, 0))

    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        stack = [(start_y, start_x)]
        visited[start_y, start_x] = True
        pixels: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and mask[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        yield np.asarray(pixels, dtype=np.int32)


def _elongation(xs: np.ndarray, ys: np.ndarray, weights: np.ndarray) -> float:
    if xs.size < 2:
        return float("inf")
    total = float(weights.sum())
    if total <= 0:
        weights = np.ones_like(xs, dtype=np.float64)
        total = float(weights.sum())
    cx = float(np.sum(xs * weights) / total)
    cy = float(np.sum(ys * weights) / total)
    dx, dy = xs - cx, ys - cy
    covariance = np.array(
        [
            [np.sum(weights * dx * dx), np.sum(weights * dx * dy)],
            [np.sum(weights * dx * dy), np.sum(weights * dy * dy)],
        ],
        dtype=np.float64,
    ) / total
    eigenvalues = np.linalg.eigvalsh(covariance)
    major = max(float(eigenvalues[-1]), 1e-9)
    minor = max(float(eigenvalues[0]), 1e-9)
    return math.sqrt(major / minor)


def _estimate_local_noise(dog: np.ndarray, tile_size: int, global_noise: float) -> np.ndarray:
    """Estimate a smooth local robust noise (MAD) map on the DoG image."""
    height, width = dog.shape
    tile = max(16, min(tile_size, 48))
    rows = math.ceil(height / tile)
    cols = math.ceil(width / tile)
    noise_grid = np.empty((rows, cols), dtype=np.float32)

    for row in range(rows):
        y0, y1 = row * tile, min((row + 1) * tile, height)
        for col in range(cols):
            x0, x1 = col * tile, min((col + 1) * tile, width)
            patch = dog[y0:y1, x0:x1]
            med = float(np.median(patch))
            mad = 1.4826 * float(np.median(np.abs(patch - med)))
            noise_grid[row, col] = max(mad, global_noise)

    grid_image = Image.fromarray(noise_grid, mode="F")
    resized = grid_image.resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.maximum(np.asarray(resized, dtype=np.float64), global_noise)


def detect_stars(
    gray: np.ndarray, config: DetectorConfig | None = None
) -> tuple[list[Star], dict[str, float | int], np.ndarray]:
    """Detect stars in a 2-D grayscale array with cloud/wisp suppression."""
    cfg = config or DetectorConfig()
    cfg.validate()
    if gray.ndim != 2 or min(gray.shape) < 3:
        raise ValueError(f"Expected a non-trivial 2-D image, got {gray.shape}")

    finite = _finite_values(gray)
    fill_value = float(np.median(finite))
    clean = np.nan_to_num(
        gray.astype(np.float64, copy=False),
        nan=fill_value,
        posinf=float(np.max(finite)),
        neginf=float(np.min(finite)),
    )
    background = estimate_background(clean, cfg.background_tile)
    raw_residual = clean - background

    height, width = gray.shape
    if cfg.cloud_suppress:
        small_sigma = max(cfg.blur_sigma, 0.8)
        large_sigma = max(cfg.cloud_sigma, small_sigma * 5.0)
        small_blur = gaussian_blur(raw_residual, small_sigma)
        large_blur = gaussian_blur(raw_residual, large_sigma)
        detection_map = small_blur - large_blur
        local_residual = raw_residual - large_blur
        noise = robust_sigma(detection_map)
        local_noise = _estimate_local_noise(detection_map, cfg.background_tile, noise)
        threshold_map = cfg.threshold_sigma * local_noise
        threshold = cfg.threshold_sigma * noise
        mask = detection_map > threshold_map
        residual_out = np.maximum(local_residual, 0.0)
    else:
        residual_out = np.maximum(raw_residual, 0.0)
        detection_map = gaussian_blur(residual_out, cfg.blur_sigma)
        local_residual = residual_out
        noise = robust_sigma(raw_residual)
        local_noise = np.full((height, width), noise, dtype=np.float64)
        threshold = cfg.threshold_sigma * noise
        threshold_map = np.full((height, width), threshold, dtype=np.float64)
        mask = detection_map > threshold

    candidates: list[dict[str, float | int]] = []

    for pixels in _components(mask, cfg.connectivity):
        area = int(len(pixels))
        if area < cfg.min_area or area > cfg.max_area:
            continue
        ys = pixels[:, 0]
        xs = pixels[:, 1]
        if (
            xs.min() < cfg.edge_margin
            or ys.min() < cfg.edge_margin
            or xs.max() >= width - cfg.edge_margin
            or ys.max() >= height - cfg.edge_margin
        ):
            continue

        values = local_residual[ys, xs]
        positive = np.maximum(values, 0.0)
        brightness = float(positive.sum())
        if brightness <= 0:
            continue

        # Require several pixels to be independently significant before blur.
        raw_support_area = int(np.count_nonzero(values > threshold_map[ys, xs]))
        if raw_support_area < cfg.min_area:
            continue

        elongation = _elongation(xs.astype(float), ys.astype(float), positive)
        if elongation > cfg.max_elongation:
            continue

        x = float(np.sum(xs * positive) / brightness)
        y = float(np.sum(ys * positive) / brightness)
        peak = float(np.max(values))
        local_sigma_here = float(np.median(local_noise[ys, xs]))
        snr = brightness / (local_sigma_here * math.sqrt(area))
        if snr < cfg.min_snr:
            continue

        radius = math.sqrt(area / math.pi)
        if cfg.cloud_suppress:
            # Local annulus contrast check: reject diffuse cloud knots/edges.
            r_in = max(4.0, radius + 2.5)
            r_out = r_in + 4.0
            iy0 = max(0, int(math.floor(y - r_out)))
            iy1 = min(height, int(math.ceil(y + r_out)) + 1)
            ix0 = max(0, int(math.floor(x - r_out)))
            ix1 = min(width, int(math.ceil(x + r_out)) + 1)
            yy, xx = np.ogrid[iy0:iy1, ix0:ix1]
            dist2 = (xx - x) ** 2 + (yy - y) ** 2
            annulus_mask = (dist2 >= r_in * r_in) & (dist2 <= r_out * r_out)
            annulus_vals = clean[iy0:iy1, ix0:ix1][annulus_mask]
            if annulus_vals.size >= 8:
                ann_med = float(np.median(annulus_vals))
                ann_mad = 1.4826 * float(np.median(np.abs(annulus_vals - ann_med)))
                ann_sigma = max(ann_mad, noise)
                raw_peak = float(np.max(clean[ys, xs]))
                peak_contrast = (raw_peak - ann_med) / ann_sigma
                if peak_contrast < max(4.0, cfg.threshold_sigma * 0.9):
                    continue

            # Concentration check: real stars peak sharply vs flat cloud patches.
            mean_val = brightness / area
            if area > 20 and (peak / max(mean_val, 1e-9)) < 1.8:
                continue

        candidates.append(
            {
                "x": x,
                "y": y,
                "brightness": brightness,
                "peak": peak,
                "radius": radius,
                "area": area,
                "snr": snr,
            }
        )

    sort_key = "peak" if cfg.cloud_suppress else "brightness"
    candidates.sort(key=lambda item: float(item[sort_key]), reverse=True)
    selected = candidates[: cfg.max_stars]
    stars = [
        Star(
            id=index,
            x=round(float(item["x"]), 3),
            y=round(float(item["y"]), 3),
            brightness=round(float(item["brightness"]), 3),
            peak=round(float(item["peak"]), 3),
            radius=round(float(item["radius"]), 3),
            area=int(item["area"]),
            snr=round(float(item["snr"]), 3),
        )
        for index, item in enumerate(selected, start=1)
    ]
    metadata: dict[str, float | int] = {
        "width": width,
        "height": height,
        "background_median": round(float(np.median(background)), 6),
        "noise_sigma": round(noise, 6),
        "detection_threshold": round(threshold, 6),
        "candidate_count": len(candidates),
        "star_count": len(stars),
    }
    return stars, metadata, residual_out


def write_json(
    path: Path, input_path: Path, stars: list[Star], metadata: dict, config: DetectorConfig
) -> None:
    payload = {
        "input": str(input_path.resolve()),
        "image": metadata,
        "parameters": asdict(config),
        "coordinate_system": "origin at top-left; x increases right; y increases down",
        "stars": [asdict(star) for star in stars],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, stars: list[Star]) -> None:
    fields = ["id", "x", "y", "brightness", "peak", "radius", "area", "snr"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(star) for star in stars)


def write_debug(path: Path, preview: Image.Image, stars: list[Star]) -> None:
    image = preview.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    line_width = max(1, round(min(image.size) / 700))
    for star in stars:
        radius = max(5.0, star.radius + 3.0)
        box = (
            star.x - radius,
            star.y - radius,
            star.x + radius,
            star.y + radius,
        )
        draw.ellipse(box, outline=(0, 255, 80), width=line_width)
        label = str(star.id)
        tx, ty = star.x + radius + 2, star.y - radius - 2
        text_box = draw.textbbox((tx, ty), label, font=font)
        draw.rectangle(text_box, fill=(0, 0, 0))
        draw.text((tx, ty), label, fill=(255, 255, 0), font=font)
    image.save(path)


def process_image(
    input_path: str | Path,
    output_dir: str | Path,
    config: DetectorConfig | None = None,
) -> tuple[list[Star], dict]:
    cfg = config or DetectorConfig()
    cfg.validate()
    source = Path(input_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    gray, preview = load_image(source)
    stars, metadata, _ = detect_stars(gray, cfg)
    write_json(destination / "stars.json", source, stars, metadata, cfg)
    write_csv(destination / "stars.csv", stars)
    write_debug(destination / "debug.png", preview, stars)
    return stars, metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect star points and output stars.json, stars.csv and debug.png."
    )
    parser.add_argument("input", help="Input JPG, PNG, TIFF or FITS image")
    parser.add_argument(
        "-o", "--output-dir", default="star_output", help="Output directory"
    )
    parser.add_argument("--max-stars", type=int, default=30)
    parser.add_argument("--threshold-sigma", type=float, default=4.5)
    parser.add_argument("--min-area", type=int, default=3)
    parser.add_argument("--max-area", type=int, default=600)
    parser.add_argument("--max-elongation", type=float, default=3.5)
    parser.add_argument("--edge-margin", type=int, default=5)
    parser.add_argument("--background-tile", type=int, default=64)
    parser.add_argument("--blur-sigma", type=float, default=0.8)
    parser.add_argument("--min-snr", type=float, default=3.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = DetectorConfig(
        max_stars=args.max_stars,
        threshold_sigma=args.threshold_sigma,
        min_area=args.min_area,
        max_area=args.max_area,
        max_elongation=args.max_elongation,
        edge_margin=args.edge_margin,
        background_tile=args.background_tile,
        blur_sigma=args.blur_sigma,
        min_snr=args.min_snr,
    )
    try:
        stars, metadata = process_image(args.input, args.output_dir, config)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Detected {len(stars)} stars in "
        f"{metadata['width']}x{metadata['height']} image."
    )
    print(f"Outputs: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
