#!/usr/bin/env python3
"""Generate a synthetic star-field image from the local Tycho-2 catalogue.

The default camera model matches the current solver assumptions:

* horizontal FOV: 1.51 deg
* vertical FOV:   1.01 deg
* default orientation: north up, south down

Rotation convention:

* ``--rotation-deg 0`` means north is up and east is right.
* positive rotation is clockwise on the generated image.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(os.environ.get("STAR_TOOLS_ROOT") or Path(__file__).resolve().parent)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tycho2_catalog import DEFAULT_CATALOG, Tycho2Catalog, gnomonic_project  # noqa: E402
from chinese_star_names import chinese_name_for_tyc  # noqa: E402


def mag_to_flux(mag: np.ndarray, zero_point: float, gamma: float) -> np.ndarray:
    flux = 10.0 ** (-0.4 * (mag - zero_point))
    flux = np.power(np.clip(flux, 0.0, None), gamma)
    return flux


def _low_frequency_noise(
    rng: np.random.Generator,
    width: int,
    height: int,
    scale: int,
    amplitude: float,
) -> np.ndarray:
    """Smooth uneven background similar to haze/cloud/sensor gradients."""
    small_w = max(4, int(math.ceil(width / scale)))
    small_h = max(4, int(math.ceil(height / scale)))
    coarse = rng.normal(0.0, 1.0, size=(small_h, small_w)).astype(np.float32)
    coarse = (coarse - float(coarse.mean())) / max(float(coarse.std()), 1e-6)
    image = Image.fromarray(((coarse + 4.0) * 24.0).clip(0, 255).astype(np.uint8), mode="L")
    image = image.resize((width, height), Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(radius=max(3, scale / 7))
    )
    arr = np.asarray(image, dtype=np.float32)
    arr = (arr - float(arr.mean())) / max(float(arr.std()), 1e-6)
    return arr * float(amplitude)


def _realistic_background(
    rng: np.random.Generator,
    width: int,
    height: int,
    background: float,
    noise_sigma: float,
) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx / max(width - 1, 1) - 0.5) * 2.0
    ny = (yy / max(height - 1, 1) - 0.5) * 2.0
    radius2 = nx * nx + ny * ny

    # Real images from this setup are not random grey clouds.  The dominant
    # background is a mostly uniform grey field with optical vignetting:
    # brightest near the image center, smoothly decreasing toward the edges.
    # Keep the model deterministic and radial; only add fine sensor noise later.
    center_boost = 30.0 * np.exp(-radius2 / 0.72)
    edge_falloff = -16.0 * np.clip(radius2 / 2.0, 0.0, 1.0) ** 1.25

    # Weak vertical banding like compressed/phone-processed low-light frames.
    col_noise = rng.normal(0.0, 1.0, size=max(8, width // 10)).astype(np.float32)
    col_image = Image.fromarray(((col_noise - col_noise.min()) / max(np.ptp(col_noise), 1e-6) * 255).astype(np.uint8)[None, :], mode="L")
    col_image = col_image.resize((width, height), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=9))
    banding = (np.asarray(col_image, dtype=np.float32) - 127.0) / 127.0 * 1.4

    shot_noise = rng.normal(0.0, max(0.1, noise_sigma), size=(height, width)).astype(np.float32)
    return (
        float(background)
        + center_boost
        + edge_falloff
        + banding
        + shot_noise
    ).astype(np.float32)


def _add_star_kernel(
    canvas: np.ndarray,
    x: float,
    y: float,
    amp: float,
    sigma: float,
    trail_length: float,
    trail_angle_rad: float,
) -> None:
    height, width = canvas.shape
    sigma_major = max(0.45, float(sigma) + float(trail_length) * 0.35)
    sigma_minor = max(0.35, float(sigma) * 0.72)
    draw_radius = max(3, int(math.ceil(max(sigma_major, sigma_minor) * 4.5)))
    x0 = max(0, int(math.floor(x - draw_radius)))
    x1 = min(width - 1, int(math.ceil(x + draw_radius)))
    y0 = max(0, int(math.floor(y - draw_radius)))
    y1 = min(height - 1, int(math.ceil(y + draw_radius)))
    if x1 < x0 or y1 < y0:
        return

    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    dx = xx.astype(np.float32) - float(x)
    dy = yy.astype(np.float32) - float(y)
    c, s = math.cos(trail_angle_rad), math.sin(trail_angle_rad)
    along = dx * c + dy * s
    across = -dx * s + dy * c
    core = amp * np.exp(-0.5 * ((along / sigma_major) ** 2 + (across / sigma_minor) ** 2))
    halo = 0.12 * amp * np.exp(-0.5 * ((dx * dx + dy * dy) / max((sigma_major * 2.6) ** 2, 1e-6)))
    canvas[y0 : y1 + 1, x0 : x1 + 1] += (core + halo).astype(np.float32)


def project_to_pixels(
    tangent_xy: np.ndarray,
    width: int,
    height: int,
    fov_width_deg: float,
    fov_height_deg: float,
    rotation_deg: float,
) -> np.ndarray:
    """Convert tangent-plane degrees to image pixels.

    Tangent x is east, tangent y is north.  At rotation=0, north is up.
    Positive rotation turns the camera clockwise on the final image.
    """
    theta = math.radians(rotation_deg)
    # To rotate the image clockwise by theta, rotate sky coordinates by -theta
    # before mapping to image pixels.
    c, s = math.cos(-theta), math.sin(-theta)
    rotation = np.array([[c, -s], [s, c]], dtype=np.float64)
    camera = tangent_xy @ rotation.T
    px = (camera[:, 0] / fov_width_deg + 0.5) * width
    py = (0.5 - camera[:, 1] / fov_height_deg) * height
    return np.column_stack((px, py))




def _load_label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a CJK-capable font on Android/Linux with safe fallback."""
    candidates = [
        "/system/fonts/NotoSansCJK-Regular.ttc",
        "/system/fonts/NotoSerifCJK-Regular.ttc",
        "/system/fonts/DroidSansFallback.ttf",
        "/system/fonts/MiSans-Regular.ttf",
        "/system/fonts/HarmonyOS_Sans_SC_Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for font_path in candidates:
        if os.path.isfile(font_path):
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _annotate_star_names(
    image_rgb: Image.Image,
    truth_stars: list[dict],
    label_mode: str = "both",
) -> Image.Image:
    """Draw star names/designations and subtle markers onto the generated starfield image.

    label_mode:
      - "name": Chinese star name only (skips stars without a Chinese name)
      - "code": Tycho-2 designation only (e.g. TYC 2642-2929-1)
      - "both": Chinese name + TYC designation when available, otherwise TYC designation
    """
    if not truth_stars:
        return image_rgb
    if label_mode not in {"name", "code", "both"}:
        label_mode = "both"

    width, height = image_rgb.size
    scale = max(1.0, min(width, height) / 1000.0)
    font_size = max(13, int(round(15 * scale)))
    font = _load_label_font(font_size)
    ring_r = max(5, int(round(7 * scale)))
    pad_x = max(4, int(round(5 * scale)))
    pad_y = max(2, int(round(3 * scale)))

    base = image_rgb.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if label_mode == "name":
        candidates_stars = [s for s in truth_stars if str(s.get("chinese_name") or "").strip()]
        ordered = sorted(candidates_stars, key=lambda s: float(s.get("vt_mag", 99.0)))
    elif label_mode == "code":
        ordered = sorted(truth_stars, key=lambda s: float(s.get("vt_mag", 99.0)))
    else:
        ordered = sorted(
            truth_stars,
            key=lambda s: (0 if s.get("chinese_name") else 1, float(s.get("vt_mag", 99.0))),
        )

    placed_boxes: list[tuple[int, int, int, int]] = []
    max_labels = 60

    for star in ordered:
        if len(placed_boxes) >= max_labels:
            break
        x = float(star["x"])
        y = float(star["y"])
        cn = str(star.get("chinese_name") or "").strip()
        tyc = str(star.get("tycho_id") or f"#{star['id']}").strip()

        if label_mode == "name":
            label = cn
        elif label_mode == "code":
            label = tyc
        else:
            label = f"{cn} · {tyc}" if cn else tyc

        if not label:
            continue

        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        box_w = tw + pad_x * 2
        box_h = th + pad_y * 2

        candidates = [
            (int(round(x + ring_r + 4)), int(round(y - box_h / 2))),
            (int(round(x - ring_r - 4 - box_w)), int(round(y - box_h / 2))),
            (int(round(x - box_w / 2)), int(round(y - ring_r - 4 - box_h))),
            (int(round(x - box_w / 2)), int(round(y + ring_r + 4))),
        ]
        chosen = None
        for lx, ly in candidates:
            if lx < 4 or ly < 4 or lx + box_w > width - 4 or ly + box_h > height - 4:
                continue
            cand_box = (lx - 2, ly - 2, lx + box_w + 2, ly + box_h + 2)
            if any(
                not (cand_box[2] < b[0] or cand_box[0] > b[2] or cand_box[3] < b[1] or cand_box[1] > b[3])
                for b in placed_boxes
            ):
                continue
            chosen = (lx, ly, cand_box)
            break

        if chosen is None:
            continue

        lx, ly, cand_box = chosen
        placed_boxes.append(cand_box)

        has_cn = bool(cn) and label_mode != "code"
        ring_color = (255, 230, 109, 215) if has_cn else (112, 232, 255, 190)
        text_color = (255, 238, 145, 255) if has_cn else (176, 240, 255, 245)

        draw.ellipse(
            (x - ring_r, y - ring_r, x + ring_r, y + ring_r),
            outline=ring_color,
            width=max(1, int(round(1.5 * scale))),
        )
        draw.rounded_rectangle(
            (lx, ly, lx + box_w, ly + box_h),
            radius=max(3, int(round(4 * scale))),
            fill=(6, 12, 22, 185),
            outline=(ring_color[0], ring_color[1], ring_color[2], 120),
            width=1,
        )
        draw.text((lx + pad_x - bbox[0], ly + pad_y - bbox[1]), label, font=font, fill=text_color)

    return Image.alpha_composite(base, overlay).convert("RGB")

def render_starfield(
    center_ra: float,
    center_dec: float,
    width: int = 1920,
    height: int = 1280,
    fov_width_deg: float = 1.51,
    fov_height_deg: float = 1.01,
    rotation_deg: float = 0.0,
    mag_min: float | None = None,
    mag_limit: float = 11.5,
    drop_rate: float = 0.0,
    noise_sigma: float = 4.8,
    background: float = 72.0,
    star_sigma: float = 0.9,
    render_style: str = "realistic",
    star_trail_pixels: float = 1.8,
    contrast: float = 0.98,
    star_gain: float = 2.0,
    zero_point: float = 5.0,
    gamma: float = 0.70,
    seed: int = 2026,
    catalog_path: Path | str = DEFAULT_CATALOG,
    show_star_names: bool = False,
) -> tuple[Image.Image, dict, dict]:
    if render_style not in {"realistic", "ideal"}:
        raise ValueError("render_style must be 'realistic' or 'ideal'")
    rng = np.random.default_rng(seed)
    catalog = Tycho2Catalog(catalog_path)
    diagonal = math.hypot(fov_width_deg, fov_height_deg)
    view = catalog.query_cone(center_ra, center_dec, diagonal / 2.0 + 0.25, mag_limit)
    if len(view.indices) == 0:
        raise RuntimeError("No Tycho-2 stars found in this field")
    if mag_min is not None:
        bright_keep = view.mag >= float(mag_min)
        view.indices = view.indices[bright_keep]
        view.ra = view.ra[bright_keep]
        view.dec = view.dec[bright_keep]
        view.mag = view.mag[bright_keep]
        if len(view.indices) == 0:
            raise RuntimeError("No Tycho-2 stars remain after magnitude range filtering")

    tx, ty = gnomonic_project(view.ra, view.dec, center_ra, center_dec)
    tangent = np.column_stack((tx, ty))
    pixels = project_to_pixels(
        tangent,
        width,
        height,
        fov_width_deg,
        fov_height_deg,
        rotation_deg,
    )
    inside = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )
    indices = np.where(inside)[0]
    if drop_rate > 0:
        keep = rng.random(len(indices)) >= drop_rate
        indices = indices[keep]
    if len(indices) == 0:
        raise RuntimeError("No stars remain after FOV crop/drop-rate")

    mag = view.mag[indices].astype(np.float64)
    flux = mag_to_flux(mag, zero_point=zero_point, gamma=gamma)
    if np.max(flux) > 0:
        flux = flux / np.max(flux)
    if render_style == "realistic":
        amplitudes = (28.0 + 300.0 * flux) * float(star_gain)
        canvas = _realistic_background(rng, width, height, background=background, noise_sigma=noise_sigma)
        trail_angle = float(rng.uniform(0.0, math.pi))
    else:
        amplitudes = (35.0 + 220.0 * flux) * float(star_gain)
        canvas = np.full((height, width), float(background), dtype=np.float32)
        trail_angle = 0.0

    truth_stars = []
    for out_id, row in enumerate(indices, start=1):
        x, y = pixels[row]
        amp = float(amplitudes[out_id - 1])
        if render_style == "realistic":
            local_sigma = float(star_sigma * rng.uniform(0.85, 1.35))
            local_trail = float(star_trail_pixels * rng.uniform(0.55, 1.45))
            _add_star_kernel(canvas, x, y, amp, local_sigma, local_trail, trail_angle + rng.normal(0, 0.08))
        else:
            _add_star_kernel(canvas, x, y, amp, star_sigma, 0.0, trail_angle)
        tyc_id = catalog.designation(int(view.indices[row]))
        cn_name = chinese_name_for_tyc(tyc_id)
        truth_stars.append(
            {
                "id": out_id,
                "x": round(float(x), 6),
                "y": round(float(y), 6),
                "brightness": round(float(amp), 6),
                "peak": round(float(amp + background), 6),
                "tycho_id": tyc_id,
                "chinese_name": cn_name,
                "display_name": f"{cn_name} · {tyc_id}" if cn_name else tyc_id,
                "ra": round(float(view.ra[row]), 10),
                "dec": round(float(view.dec[row]), 10),
                "vt_mag": round(float(view.mag[row]), 4),
            }
        )

    if render_style == "ideal" and noise_sigma > 0:
        canvas += rng.normal(0.0, noise_sigma, size=canvas.shape).astype(np.float32)

    if render_style == "realistic":
        # Gentle phone/JPEG-like tonal compression: raised black point, lower
        # contrast and a little blur.  This keeps stars detectable but avoids
        # the synthetic black-background look.
        mean = float(np.mean(canvas))
        canvas = mean + (canvas - mean) * float(contrast)
        canvas = np.clip(canvas, 0, 255).astype(np.uint8)
        image = Image.fromarray(canvas, mode="L").filter(ImageFilter.GaussianBlur(radius=0.28))
        # Tiny down/up resample softens isolated pixels and produces a mild
        # compression-like texture without writing lossy JPEG.
        if width >= 800 and height >= 600:
            image = image.resize((max(1, int(width * 0.72)), max(1, int(height * 0.72))), Image.Resampling.BILINEAR)
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        image_rgb = Image.merge("RGB", (image, image, image))
    else:
        canvas = np.clip(canvas, 0, 255).astype(np.uint8)
        image = Image.fromarray(canvas, mode="L").filter(ImageFilter.GaussianBlur(radius=0.15))
        image_rgb = Image.merge("RGB", (image, image, image))

    if show_star_names:
        image_rgb = _annotate_star_names(image_rgb, truth_stars)

    stars_json = {
        "image": {
            "width": width,
            "height": height,
            "center_ra": center_ra,
            "center_dec": center_dec,
            "fov_width_deg": fov_width_deg,
            "fov_height_deg": fov_height_deg,
            "fov_diagonal_deg": round(float(diagonal), 8),
            "rotation_deg": rotation_deg,
            "orientation": "north_up_south_down" if abs(rotation_deg) < 1e-12 else "clockwise_rotation_from_north_up",
            "mag_limit": mag_limit,
            "mag_min": mag_min,
            "drop_rate": drop_rate,
            "false_stars": 0,
            "render_style": render_style,
            "background": background,
            "noise_sigma": noise_sigma,
            "star_sigma": star_sigma,
            "star_trail_pixels": star_trail_pixels,
            "contrast": contrast,
            "star_gain": star_gain,
        },
        "stars": truth_stars,
    }
    truth_json = {
        "center": {"ra": center_ra, "dec": center_dec},
        "camera": {
            "width": width,
            "height": height,
            "fov_width_deg": fov_width_deg,
            "fov_height_deg": fov_height_deg,
            "rotation_deg": rotation_deg,
            "render_style": render_style,
        },
        "rendering": {
            "background": background,
            "noise_sigma": noise_sigma,
            "star_sigma": star_sigma,
            "star_trail_pixels": star_trail_pixels,
            "contrast": contrast,
            "star_gain": star_gain,
        },
        "magnitude_range": {
            "min_mag": mag_min,
            "max_mag": mag_limit,
        },
        "catalog": str(catalog_path),
        "star_count": len(truth_stars),
        "stars": truth_stars,
    }
    return image_rgb, stars_json, truth_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Tycho-2 synthetic star-field image")
    parser.add_argument("--center-ra", type=float, help="Field center RA in degrees; random if omitted")
    parser.add_argument("--center-dec", type=float, help="Field center Dec in degrees; random if omitted")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--fov-width", type=float, default=1.51)
    parser.add_argument("--fov-height", type=float, default=1.01)
    parser.add_argument("--rotation-deg", type=float, help="Clockwise rotation from north-up, in degrees; random if omitted")
    parser.add_argument("--north-up", action="store_true", help="Force rotation to 0°, north up and south down")
    parser.add_argument("--mag-min", type=float, help="Exclude stars brighter than this magnitude; e.g. 4 keeps mag >= 4")
    parser.add_argument("--mag-limit", type=float, default=11.5)
    parser.add_argument("--drop-rate", type=float, default=0.0)
    parser.add_argument("--render-style", choices=["realistic", "ideal"], default="realistic")
    parser.add_argument("--noise-sigma", type=float, default=4.8)
    parser.add_argument("--background", type=float, default=72.0)
    parser.add_argument("--star-sigma", type=float, default=0.9)
    parser.add_argument("--star-trail-pixels", type=float, default=1.8)
    parser.add_argument("--contrast", type=float, default=0.98)
    parser.add_argument("--star-gain", type=float, default=2.0, help="Brightness multiplier for rendered stars")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--output-dir", default="generated_starfield")
    parser.add_argument("--name", default="synthetic_starfield")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    center_ra = float(args.center_ra) if args.center_ra is not None else float(rng.uniform(0.0, 360.0))
    center_dec = float(args.center_dec) if args.center_dec is not None else float(rng.uniform(-70.0, 70.0))
    if args.north_up:
        rotation_deg = 0.0
    elif args.rotation_deg is not None:
        rotation_deg = float(args.rotation_deg)
    else:
        rotation_deg = float(rng.uniform(0.0, 360.0))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image, stars_json, truth_json = render_starfield(
        center_ra=center_ra,
        center_dec=center_dec,
        width=args.width,
        height=args.height,
        fov_width_deg=args.fov_width,
        fov_height_deg=args.fov_height,
        rotation_deg=rotation_deg,
        mag_min=args.mag_min,
        mag_limit=args.mag_limit,
        drop_rate=args.drop_rate,
        noise_sigma=args.noise_sigma,
        background=args.background,
        star_sigma=args.star_sigma,
        render_style=args.render_style,
        star_trail_pixels=args.star_trail_pixels,
        contrast=args.contrast,
        star_gain=args.star_gain,
        seed=args.seed,
        catalog_path=args.catalog,
    )
    image_path = output_dir / f"{args.name}.png"
    stars_path = output_dir / f"{args.name}_stars.json"
    truth_path = output_dir / f"{args.name}_truth.json"
    image.save(image_path)
    stars_path.write_text(json.dumps(stars_json, ensure_ascii=False, indent=2), encoding="utf-8")
    truth_path.write_text(json.dumps(truth_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "image": str(image_path),
                "stars_json": str(stars_path),
                "truth_json": str(truth_path),
                "star_count": len(stars_json["stars"]),
                "center_ra": round(center_ra, 8),
                "center_dec": round(center_dec, 8),
                "rotation_deg": round(rotation_deg, 8),
                "orientation": "north_up_south_down" if abs(rotation_deg) < 1e-12 else "clockwise_rotation_from_north_up",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
