#!/usr/bin/env python3
"""独立服务：交互星图 + 指定视场星空生成器。

只依赖 tycho2_catalog.py / star_map_catalog.py / generate_starfield.py /
chinese_star_names.py 与 web/ 下的前端资源。
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import re
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np

import io
from dataclasses import asdict
from datetime import datetime, timezone

from PIL import ExifTags, Image

from generate_starfield import _annotate_star_names, render_starfield
from star_detector import (
    DetectorConfig,
    FITS_EXTENSIONS,
    RASTER_EXTENSIONS,
    detect_stars,
    load_image,
    write_csv,
    write_debug,
    write_json,
)
from star_map_catalog import STAR_MAP_MAG_LIMIT, constellation_overlays, star_map_catalog
from tycho2_catalog import DEFAULT_CATALOG, Tycho2Catalog, gnomonic_project

ROOT = Path(os.environ.get("STAR_TOOLS_ROOT") or Path(__file__).resolve().parent)
WEB_ROOT = ROOT / "web"
OUTPUT_DIR = ROOT / "output"
IMAGE_DIR = ROOT / "Image"
RESULTS_DIR = ROOT / "results"
CATEGORY_FILE = IMAGE_DIR / ".image_catalog.json"
SUPPORTED_EXTENSIONS = RASTER_EXTENSIONS | FITS_EXTENSIONS
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_BODY_BYTES = 1_000_000


def sanitize_stem(value: str) -> str:
    stem = re.sub(r"[^\w.-]+", "_", value, flags=re.UNICODE).strip("._")
    return stem or "starfield"


def unique_target(stem: str, suffix: str = ".png") -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_DIR / f"{sanitize_stem(stem)}{suffix}"
    index = 1
    while target.exists():
        target = OUTPUT_DIR / f"{sanitize_stem(stem)}_{index}{suffix}"
        index += 1
    return target


def number(query: dict, name: str, default: float) -> float:
    value = query.get(name, [None])[0]
    return default if value in (None, "") else float(value)


def safe_image_path(name: str) -> Path:
    if not name or Path(name).name != name:
        raise ValueError("非法图片名称")
    path = (IMAGE_DIR / name).resolve()
    if path.parent != IMAGE_DIR.resolve() or not path.is_file():
        raise FileNotFoundError(name)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("不支持的图片格式")
    return path


def result_key(name: str) -> str:
    key = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return key or "image"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_timestamp(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("事件时间戳不能为空")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("事件时间戳格式无效") from exc
    return parsed.isoformat(timespec="seconds")


def load_catalog() -> dict[str, dict]:
    if not CATEGORY_FILE.is_file():
        return {}
    try:
        data = json.loads(CATEGORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_catalog(catalog: dict[str, dict]) -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CATEGORY_FILE.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(CATEGORY_FILE)


def catalog_record(path: Path, catalog: dict[str, dict] | None = None) -> dict:
    records = catalog if catalog is not None else load_catalog()
    record = records.get(path.name, {})
    stat = path.stat()
    return {
        "description": str(record.get("description", "")),
        "event_timestamp": record.get("event_timestamp"),
        "uploaded_at": record.get("uploaded_at"),
        "created_at": datetime.fromtimestamp(stat.st_ctime, timezone.utc).isoformat(
            timespec="seconds"
        ),
        "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(
            timespec="seconds"
        ),
    }


def json_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return str(value)


def read_metadata(path: Path) -> dict:
    stat = path.stat()
    metadata = {
        "file": {
            "name": path.name,
            "extension": path.suffix.lower().lstrip(".").upper(),
            "size_bytes": stat.st_size,
            **catalog_record(path),
        },
        "image": {},
        "embedded": {},
    }
    if path.suffix.lower() in FITS_EXTENSIONS:
        try:
            from astropy.io import fits
        except ImportError as exc:
            raise RuntimeError("读取 FITS 元数据需要安装 Astropy") from exc
        with fits.open(path, memmap=False) as hdul:
            hdu = next((item for item in hdul if item.data is not None), hdul[0])
            shape = list(getattr(hdu.data, "shape", ()) or ())
            metadata["image"] = {
                "format": "FITS",
                "width": shape[-1] if len(shape) >= 2 else None,
                "height": shape[-2] if len(shape) >= 2 else None,
                "axes": shape,
                "dtype": str(getattr(hdu.data, "dtype", "")),
            }
            metadata["embedded"] = {
                str(key): json_value(value)
                for key, value in hdu.header.items()
                if key and key not in {"COMMENT", "HISTORY", ""}
            }
    else:
        with Image.open(path) as image:
            metadata["image"] = {
                "format": image.format,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "frames": getattr(image, "n_frames", 1),
                "dpi": json_value(image.info.get("dpi")),
            }
            exif = image.getexif()
            metadata["embedded"] = {
                ExifTags.TAGS.get(tag, str(tag)): json_value(value)
                for tag, value in exif.items()
            }
    return metadata


def image_list() -> list[dict]:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog()
    images = []
    for path in sorted(IMAGE_DIR.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        images.append(
            {
                "name": path.name,
                "extension": path.suffix.lower().lstrip(".").upper(),
                "size": path.stat().st_size,
                "preview_url": f"/api/preview?name={quote(path.name)}",
                **catalog_record(path, catalog),
            }
        )
    return images


class Handler(BaseHTTPRequestHandler):
    server_version = "StarTools/1.0"

    def log_message(self, fmt: str, *args) -> None:  # noqa: D401
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    # ---------- 基础响应 ----------
    def send_json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self.send_json({"error": message}, int(status))

    def send_bytes(
        self,
        data: bytes,
        content_type: str,
        status: int = 200,
        download_filename: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if download_filename:
            safe = re.sub(r'[\\/:*?"<>|\r\n]+', "_", download_filename).strip() or "download"
            encoded = quote(safe)
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{safe}"; filename*=UTF-8''{encoded}',
            )
        self.end_headers()
        self.wfile.write(data)

    def redirect(self, location: str) -> None:
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", location)
        self.end_headers()

    # ---------- 路由 ----------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/images":
                self.send_json({"images": image_list()})
                return
            if parsed.path == "/api/preview":
                self.handle_preview(parse_qs(parsed.query))
                return
            if parsed.path == "/api/metadata":
                path = safe_image_path(parse_qs(parsed.query).get("name", [""])[0])
                self.send_json(read_metadata(path))
                return
            if parsed.path.startswith("/results/"):
                self.handle_result_file(parsed.path, parse_qs(parsed.query))
                return
            if parsed.path == "/api/star-map-tile":
                self.handle_tile(parse_qs(parsed.query))
                return
            if parsed.path == "/api/star-map":
                self.handle_star_map(parse_qs(parsed.query))
                return
            if parsed.path == "/api/constellation-overlays":
                self.send_json(constellation_overlays())
                return
            if parsed.path.startswith("/output/"):
                self.handle_output(parsed.path, parse_qs(parsed.query))
                return
            self.handle_static(parsed.path)
        except Exception as exc:  # noqa: BLE001
            self.send_error_json(str(exc))

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/detect":
                length = min(int(self.headers.get("Content-Length", "0")), MAX_BODY_BYTES)
                self.handle_detect(json.loads(self.rfile.read(length) or b"{}"))
                return
            if parsed.path == "/api/upload":
                self.handle_upload(parse_qs(parsed.query))
                return
            if parsed.path == "/api/image/update":
                length = min(int(self.headers.get("Content-Length", "0")), MAX_BODY_BYTES)
                self.handle_update(json.loads(self.rfile.read(length) or b"{}"))
                return
            if parsed.path == "/api/generate-starfield":
                length = min(int(self.headers.get("Content-Length", "0")), MAX_BODY_BYTES)
                payload = json.loads(self.rfile.read(length) or b"{}")
                self.handle_generate(payload)
                return
            self.send_error_json("接口不存在", HTTPStatus.NOT_FOUND)
        except json.JSONDecodeError:
            self.send_error_json("请求 JSON 格式错误")
        except Exception as exc:  # noqa: BLE001
            self.send_error_json(str(exc))

    def handle_preview(self, query: dict) -> None:
        path = safe_image_path(query.get("name", [""])[0])
        _, preview = load_image(path)
        output = io.BytesIO()
        preview.save(output, format="PNG", optimize=True)
        self.send_bytes(output.getvalue(), "image/png")


    def handle_detect(self, payload: dict) -> None:
        path = safe_image_path(str(payload.get("name", "")))
        values = payload.get("parameters") or {}
        config = DetectorConfig(
            max_stars=int(values.get("max_stars", 30)),
            threshold_sigma=float(values.get("threshold_sigma", 4.5)),
            min_area=int(values.get("min_area", 3)),
            max_area=int(values.get("max_area", 600)),
            max_elongation=float(values.get("max_elongation", 3.5)),
            edge_margin=int(values.get("edge_margin", 5)),
            background_tile=int(values.get("background_tile", 64)),
            blur_sigma=float(values.get("blur_sigma", 0.8)),
            min_snr=float(values.get("min_snr", 3.0)),
        )
        config.validate()
        gray, preview = load_image(path)
        stars, metadata, _ = detect_stars(gray, config)

        folder = RESULTS_DIR / result_key(path.name)
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "stars.json", path, stars, metadata, config)
        write_csv(folder / "stars.csv", stars)
        write_debug(folder / "debug.png", preview, stars)
        base_url = f"/results/{quote(folder.name)}"
        self.send_json(
            {
                "name": path.name,
                "image": metadata,
                "parameters": asdict(config),
                "stars": [asdict(star) for star in stars],
                "downloads": {
                    "json": f"{base_url}/stars.json",
                    "csv": f"{base_url}/stars.csv",
                    "debug": f"{base_url}/debug.png",
                },
            }
        )


    def handle_upload(self, query: dict) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            raise ValueError("上传文件为空")
        if length > MAX_UPLOAD_BYTES:
            raise ValueError("上传文件不能超过 200 MB")
        original_name = unquote(query.get("filename", [""])[0]).strip()
        if not original_name or Path(original_name).name != original_name:
            raise ValueError("文件名无效")
        suffix = Path(original_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError("仅支持 JPG、PNG、TIFF、FITS 图片")
        event_timestamp = normalize_timestamp(
            unquote(query.get("event_timestamp", [""])[0])
        )
        description = unquote(query.get("description", [""])[0]).strip()
        if len(description) > 2000:
            raise ValueError("说明不能超过 2000 字")

        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^\w.-]+", "_", Path(original_name).stem, flags=re.UNICODE)
        stem = stem.strip("._") or "image"
        target = IMAGE_DIR / f"{stem}{suffix}"
        index = 1
        while target.exists():
            target = IMAGE_DIR / f"{stem}_{index}{suffix}"
            index += 1
        target.write_bytes(self.rfile.read(length))
        try:
            read_metadata(target)
        except Exception:
            target.unlink(missing_ok=True)
            raise ValueError("文件无法作为有效图片读取")

        catalog = load_catalog()
        catalog[target.name] = {
            "original_name": original_name,
            "description": description,
            "event_timestamp": event_timestamp,
            "uploaded_at": utc_now(),
        }
        save_catalog(catalog)
        self.send_json(
            {
                "uploaded": target.name,
                "image": next(item for item in image_list() if item["name"] == target.name),
            },
            HTTPStatus.CREATED,
        )


    def handle_update(self, payload: dict) -> None:
        path = safe_image_path(str(payload.get("name", "")))
        description = str(payload.get("description", "")).strip()
        if len(description) > 2000:
            raise ValueError("说明不能超过 2000 字")
        event_value = payload.get("event_timestamp")
        catalog = load_catalog()
        record = catalog.get(path.name, {})
        record["description"] = description
        if event_value:
            record["event_timestamp"] = normalize_timestamp(str(event_value))
        record.setdefault("uploaded_at", None)
        catalog[path.name] = record
        save_catalog(catalog)
        self.send_json({"updated": path.name, "record": catalog_record(path, catalog)})


    def handle_result_file(self, url_path: str, query: dict | None = None) -> None:
        relative = url_path.removeprefix("/results/")
        parts = Path(relative).parts
        if len(parts) != 2:
            raise FileNotFoundError(relative)
        folder, filename = parts
        if filename not in {
            "stars.json", "stars.csv", "debug.png", "match.json", "match.csv",
            "tile_report.json", "generated_stars.json", "generated_truth.json"
        }:
            raise FileNotFoundError(relative)
        path = (RESULTS_DIR / folder / filename).resolve()
        if RESULTS_DIR.resolve() not in path.parents or not path.is_file():
            raise FileNotFoundError(relative)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        query = query or {}
        dl_name = None
        if query.get("download", [""])[0] in ("1", "true", "yes"):
            dl_name = unquote(query.get("filename", [path.name])[0]) or path.name
        self.send_bytes(path.read_bytes(), content_type, download_filename=dl_name)

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path != "/api/image":
                self.send_error_json("接口不存在", HTTPStatus.NOT_FOUND)
                return
            path = safe_image_path(parse_qs(parsed.query).get("name", [""])[0])
            name = path.name
            path.unlink()
            catalog = load_catalog()
            catalog.pop(name, None)
            save_catalog(catalog)
            folder = RESULTS_DIR / result_key(name)
            if folder.is_dir():
                for child in folder.iterdir():
                    if child.is_file():
                        child.unlink()
                folder.rmdir()
            self.send_json({"deleted": name})
        except FileNotFoundError as exc:
            self.send_error_json(f"文件不存在：{exc}", HTTPStatus.NOT_FOUND)
        except Exception as exc:  # noqa: BLE001
            self.send_error_json(str(exc))

    # ---------- 星图 ----------
    def handle_tile(self, query: dict) -> None:
        tile_size = max(0.5, min(30.0, number(query, "tile_size", 6.0)))
        ra_index = int(number(query, "ra_index", 0))
        dec_bins = max(1, int(math.ceil(180.0 / tile_size)))
        dec_index = max(0, min(dec_bins - 1, int(number(query, "dec_index", 0))))
        mag_limit = max(-2.0, min(STAR_MAP_MAG_LIMIT, number(query, "mag_limit", STAR_MAP_MAG_LIMIT)))
        max_stars = max(100, min(20000, int(number(query, "max_stars", 8000))))

        dec_min = max(-90.0, dec_index * tile_size - 90.0)
        dec_max = min(90.0, dec_min + tile_size)
        ra_min = (ra_index * tile_size) % 360.0
        ra_max = (ra_min + tile_size) % 360.0
        catalog = star_map_catalog()
        stars = catalog.query_rect(
            ra_min=ra_min, ra_max=ra_max, dec_min=dec_min, dec_max=dec_max,
            mag_limit=mag_limit, max_stars=max_stars,
        )
        self.send_json(
            {
                "tile": {
                    "ra_index": ra_index, "dec_index": dec_index, "tile_size": tile_size,
                    "ra_min": ra_min, "ra_max": ra_max, "dec_min": dec_min, "dec_max": dec_max,
                },
                "mag_limit": mag_limit,
                "catalog": {
                    "limit": catalog.mag_limit,
                    "stars_in_memory": catalog.count,
                    "memory_bytes": catalog.memory_bytes,
                },
                "star_count": len(stars),
                "stars": stars,
            }
        )

    def handle_star_map(self, query: dict) -> None:
        center_ra = number(query, "ra", 279.2347) % 360.0
        center_dec = max(-89.0, min(89.0, number(query, "dec", 38.7837)))
        width = max(240, min(4096, int(number(query, "width", 1280))))
        height = max(180, min(4096, int(number(query, "height", 720))))
        fov_width = max(0.2, min(160.0, number(query, "fov", 60.0)))
        fov_height = max(0.2, min(160.0, fov_width * height / width))
        radius = min(170.0, float(np.hypot(fov_width, fov_height) / 2.0 + 1.0))

        requested_mag = query.get("mag_limit", [None])[0]
        if requested_mag not in (None, "", "auto"):
            mag_limit = max(-2.0, min(12.0, float(requested_mag)))
            mag_mode = "manual"
        elif fov_width > 30.0:
            mag_limit, mag_mode = 6.0, "auto-wide"
        elif fov_width > 15.0:
            mag_limit, mag_mode = 7.0, "auto-medium"
        else:
            mag_limit, mag_mode = 8.0, "auto-zoom"

        max_stars = max(100, min(20000, int(number(query, "max_stars", 6000))))
        catalog = Tycho2Catalog(DEFAULT_CATALOG)
        view = catalog.query_cone(center_ra, center_dec, radius, mag_limit)
        stars = []
        if len(view.indices):
            x_deg, y_deg = gnomonic_project(view.ra, view.dec, center_ra, center_dec)
            keep = (
                np.isfinite(x_deg) & np.isfinite(y_deg)
                & (np.abs(x_deg) <= fov_width / 2.0) & (np.abs(y_deg) <= fov_height / 2.0)
            )
            indices, ra, dec, mag = view.indices[keep], view.ra[keep], view.dec[keep], view.mag[keep]
            x_deg, y_deg = x_deg[keep], y_deg[keep]
            if len(indices) > max_stars:
                order = np.argsort(mag)[:max_stars]
                indices, ra, dec, mag, x_deg, y_deg = (
                    values[order] for values in (indices, ra, dec, mag, x_deg, y_deg)
                )
            for i in np.argsort(mag):
                stars.append(
                    {
                        "id": int(indices[i]),
                        "tycho_id": catalog.designation(int(indices[i])),
                        "ra": round(float(ra[i]), 8),
                        "dec": round(float(dec[i]), 8),
                        "mag": round(float(mag[i]), 3),
                        "x": round(float((x_deg[i] / fov_width + 0.5) * width), 3),
                        "y": round(float((0.5 - y_deg[i] / fov_height) * height), 3),
                    }
                )
        self.send_json(
            {
                "center": {"ra": center_ra, "dec": center_dec},
                "fov": {"width_deg": fov_width, "height_deg": fov_height, "radius_deg": radius},
                "image": {"width": width, "height": height},
                "mag_limit": mag_limit,
                "mag_mode": mag_mode,
                "star_count": len(stars),
                "stars": stars,
            }
        )

    # ---------- 生图 ----------
    def handle_generate(self, payload: dict) -> None:
        if not DEFAULT_CATALOG.is_file():
            raise RuntimeError("Tycho-2 星表尚未准备完成")
        seed_value = payload.get("seed")
        seed = int(seed_value) if seed_value not in (None, "") else int(datetime.now().timestamp())
        rng = np.random.default_rng(seed)

        center_ra = payload.get("center_ra")
        center_dec = payload.get("center_dec")
        rotation = payload.get("rotation_deg")
        north_up = bool(payload.get("north_up", False))
        resolved_ra = float(center_ra) if center_ra not in (None, "") else float(rng.uniform(0.0, 360.0))
        resolved_dec = float(center_dec) if center_dec not in (None, "") else float(rng.uniform(-70.0, 70.0))
        if north_up:
            resolved_rotation = 0.0
        elif rotation not in (None, ""):
            resolved_rotation = float(rotation)
        else:
            resolved_rotation = float(rng.uniform(0.0, 360.0))

        width = max(240, min(4096, int(payload.get("width", 1920))))
        height = max(180, min(4096, int(payload.get("height", 1280))))
        fov_width = max(0.2, min(160.0, float(payload.get("fov_width", 1.51))))
        fov_height = max(0.2, min(160.0, float(payload.get("fov_height", fov_width * height / width))))

        image, stars_json, truth_json = render_starfield(
            center_ra=resolved_ra,
            center_dec=resolved_dec,
            width=width,
            height=height,
            fov_width_deg=fov_width,
            fov_height_deg=fov_height,
            rotation_deg=resolved_rotation,
            mag_min=float(payload["mag_min"]) if payload.get("mag_min") not in (None, "") else None,
            mag_limit=float(payload.get("mag_limit", 11.5)),
            drop_rate=float(payload.get("drop_rate", 0.1)),
            noise_sigma=float(payload.get("noise_sigma", 4.8)),
            background=float(payload.get("background", 72.0)),
            star_sigma=float(payload.get("star_sigma", 0.9)),
            render_style=str(payload.get("render_style", "realistic")),
            star_trail_pixels=float(payload.get("star_trail_pixels", 1.8)),
            contrast=float(payload.get("contrast", 0.98)),
            star_gain=float(payload.get("star_gain", 2.0)),
            seed=seed,
            catalog_path=DEFAULT_CATALOG,
            show_star_names=False,
        )

        requested = str(payload.get("name", "")).strip()
        if not requested:
            requested = f"starfield_ra{resolved_ra:.3f}_dec{resolved_dec:.3f}_fov{fov_width:.2f}"
        stem = sanitize_stem(Path(requested).stem)
        target = unique_target(stem, ".png")
        image.save(target)
        tag = target.stem
        labeled_name_target = unique_target(f"{tag}_name", ".png")
        labeled_code_target = unique_target(f"{tag}_code", ".png")
        labeled_both_target = unique_target(f"{tag}_both", ".png")
        _annotate_star_names(image.copy(), stars_json["stars"], "name").save(labeled_name_target)
        _annotate_star_names(image.copy(), stars_json["stars"], "code").save(labeled_code_target)
        _annotate_star_names(image.copy(), stars_json["stars"], "both").save(labeled_both_target)
        named_star_count = sum(1 for s in stars_json["stars"] if str(s.get("chinese_name") or "").strip())

        stars_path = unique_target(f"{tag}_stars", ".json")
        truth_path = unique_target(f"{tag}_truth", ".json")
        stars_path.write_text(json.dumps(stars_json, ensure_ascii=False, indent=2), encoding="utf-8")
        truth_path.write_text(json.dumps(truth_json, ensure_ascii=False, indent=2), encoding="utf-8")

        self.send_json(
            {
                "generated": target.name,
                "image": {
                    "name": target.name,
                    "preview_url": f"/output/{quote(target.name)}?v=1",
                    "labeled_previews": {
                        "name": f"/output/{quote(labeled_name_target.name)}?v=1",
                        "code": f"/output/{quote(labeled_code_target.name)}?v=1",
                        "both": f"/output/{quote(labeled_both_target.name)}?v=1",
                    },
                    "named_star_count": named_star_count,
                    "width": width,
                    "height": height,
                    "fov_width_deg": fov_width,
                    "fov_height_deg": fov_height,
                },
                "truth": {
                    "center_ra": round(resolved_ra, 8),
                    "center_dec": round(resolved_dec, 8),
                    "rotation_deg": round(resolved_rotation, 8),
                    "star_count": len(stars_json["stars"]),
                    "mag_min": float(payload["mag_min"]) if payload.get("mag_min") not in (None, "") else None,
                    "mag_limit": float(payload.get("mag_limit", 11.5)),
                    "noise_sigma": float(payload.get("noise_sigma", 4.8)),
                    "render_style": str(payload.get("render_style", "realistic")),
                    "background": float(payload.get("background", 72.0)),
                    "star_trail_pixels": float(payload.get("star_trail_pixels", 1.8)),
                    "star_gain": float(payload.get("star_gain", 2.0)),
                    "fov_width_deg": fov_width,
                    "fov_height_deg": fov_height,
                    "width": width,
                    "height": height,
                    "show_star_names": bool(payload.get("show_star_names", False)),
                },
                "downloads": {
                    "stars": f"/output/{quote(stars_path.name)}",
                    "truth": f"/output/{quote(truth_path.name)}",
                    "image": f"/output/{quote(target.name)}",
                    "labeled_images": {
                        "name": f"/output/{quote(labeled_name_target.name)}",
                        "code": f"/output/{quote(labeled_code_target.name)}",
                        "both": f"/output/{quote(labeled_both_target.name)}",
                    },
                },
            },
            HTTPStatus.CREATED,
        )

    # ---------- 静态文件 ----------
    def handle_output(self, url_path: str, query: dict | None = None) -> None:
        name = unquote(url_path[len("/output/"):])
        target = (OUTPUT_DIR / name).resolve()
        if OUTPUT_DIR.resolve() not in target.parents or not target.is_file():
            self.send_error_json("文件不存在", HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        query = query or {}
        dl_name = None
        if query.get("download", [""])[0] in ("1", "true", "yes"):
            dl_name = unquote(query.get("filename", [target.name])[0]) or target.name
        self.send_bytes(target.read_bytes(), content_type, download_filename=dl_name)

    def handle_static(self, url_path: str) -> None:
        route = "/index.html" if url_path in ("/", "") else url_path
        target = (WEB_ROOT / route.lstrip("/")).resolve()
        if WEB_ROOT.resolve() not in target.parents or not target.is_file():
            self.send_error_json("页面不存在", HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"
        self.send_bytes(target.read_bytes(), content_type)


def main() -> None:
    parser = argparse.ArgumentParser(description="独立星图与星空生成器")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"星点识别：http://{args.host}:{args.port}/")
    print(f"星图：http://{args.host}:{args.port}/star_map.html")
    print(f"生成器：http://{args.host}:{args.port}/generator.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
