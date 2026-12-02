#!/usr/bin/env python3
"""Tycho-2 catalogue preparation, spatial queries and triangle indexing."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np


ROOT = Path(os.environ.get("STAR_TOOLS_ROOT") or Path(__file__).resolve().parent)
DEFAULT_RAW_DIR = ROOT / "tycho2" / "raw"
DEFAULT_CATALOG = ROOT / "tycho2" / "tycho2_compact.npz"
DEFAULT_TRIANGLES = ROOT / "tycho2" / "triangle_index.npz"


def _number(text: str, default: float = math.nan) -> float:
    text = text.strip()
    return float(text) if text else default


def parse_tycho_line(line: str) -> tuple:
    fields = line.rstrip("\n").split("|")
    identifier = fields[0].split()
    mean_ra = _number(fields[2])
    mean_dec = _number(fields[3])
    # Entries flagged X have no mean J2000 position; retain them using the
    # observed Tycho-2 position instead of silently dropping catalogue rows.
    ra = mean_ra if np.isfinite(mean_ra) else _number(fields[24])
    dec = mean_dec if np.isfinite(mean_dec) else _number(fields[25])
    return (
        int(identifier[0]),
        int(identifier[1]),
        int(identifier[2]),
        ra,
        dec,
        _number(fields[4], 0.0),
        _number(fields[5], 0.0),
        _number(fields[17]),
        _number(fields[19]),
    )


def build_compact_catalog(
    raw_dir: Path = DEFAULT_RAW_DIR, output: Path = DEFAULT_CATALOG
) -> None:
    files = sorted(raw_dir.glob("tyc2.dat.*.gz"))
    if len(files) != 20:
        raise FileNotFoundError(
            f"Expected 20 Tycho-2 files in {raw_dir}, found {len(files)}"
        )
    columns: list[list] = [[] for _ in range(9)]
    for number, path in enumerate(files, start=1):
        print(f"[{number:02d}/20] parsing {path.name}")
        with gzip.open(path, "rt", encoding="ascii", errors="replace") as stream:
            for line in stream:
                record = parse_tycho_line(line)
                if not np.isfinite(record[3]) or not np.isfinite(record[4]):
                    continue
                for column, value in zip(columns, record):
                    column.append(value)

    tyc1, tyc2, tyc3, ra, dec, pmra, pmdec, btmag, vtmag = columns
    ra_array = np.asarray(ra, dtype=np.float64)
    dec_array = np.asarray(dec, dtype=np.float64)
    cell_ra_bins, cell_dec_bins = 360, 180
    ra_cell = np.floor(ra_array).astype(np.int32) % cell_ra_bins
    dec_cell = np.clip(np.floor(dec_array + 90).astype(np.int32), 0, 179)
    cell_id = dec_cell * cell_ra_bins + ra_cell
    order = np.argsort(cell_id, kind="stable")
    sorted_cells = cell_id[order]
    offsets = np.searchsorted(
        sorted_cells, np.arange(cell_ra_bins * cell_dec_bins + 1), side="left"
    ).astype(np.int64)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        tyc1=np.asarray(tyc1, dtype=np.uint16)[order],
        tyc2=np.asarray(tyc2, dtype=np.uint16)[order],
        tyc3=np.asarray(tyc3, dtype=np.uint8)[order],
        ra=ra_array[order],
        dec=dec_array[order],
        pmra=np.asarray(pmra, dtype=np.float32)[order],
        pmdec=np.asarray(pmdec, dtype=np.float32)[order],
        btmag=np.asarray(btmag, dtype=np.float32)[order],
        vtmag=np.asarray(vtmag, dtype=np.float32)[order],
        cell_offsets=offsets,
        cell_ra_bins=np.int32(cell_ra_bins),
        cell_dec_bins=np.int32(cell_dec_bins),
    )
    print(f"wrote {len(order):,} stars to {output}")


@dataclass
class CatalogView:
    indices: np.ndarray
    ra: np.ndarray
    dec: np.ndarray
    mag: np.ndarray


class Tycho2Catalog:
    def __init__(self, path: Path | str = DEFAULT_CATALOG):
        data = np.load(path, allow_pickle=False)
        self.tyc1 = data["tyc1"]
        self.tyc2 = data["tyc2"]
        self.tyc3 = data["tyc3"]
        self.ra = data["ra"]
        self.dec = data["dec"]
        self.pmra = data["pmra"]
        self.pmdec = data["pmdec"]
        self.btmag = data["btmag"]
        self.vtmag = data["vtmag"]
        self.offsets = data["cell_offsets"]
        self.ra_bins = int(data["cell_ra_bins"])
        self.dec_bins = int(data["cell_dec_bins"])

    def designation(self, index: int) -> str:
        return (
            f"TYC {int(self.tyc1[index])}-"
            f"{int(self.tyc2[index])}-{int(self.tyc3[index])}"
        )

    def magnitude(self, indices: np.ndarray) -> np.ndarray:
        vt = self.vtmag[indices].astype(np.float64)
        bt = self.btmag[indices].astype(np.float64)
        return np.where(np.isfinite(vt), vt, bt)

    def query_cone(
        self, ra_deg: float, dec_deg: float, radius_deg: float, mag_limit: float = 12
    ) -> CatalogView:
        dec_min = max(-90, dec_deg - radius_deg)
        dec_max = min(90, dec_deg + radius_deg)
        cos_dec = max(math.cos(math.radians(dec_deg)), 0.05)
        ra_radius = min(180, radius_deg / cos_dec + 1)
        dec_cells = range(
            max(0, int(math.floor(dec_min + 90))),
            min(self.dec_bins - 1, int(math.floor(dec_max + 90))) + 1,
        )
        if ra_radius >= 180:
            ra_cells = list(range(self.ra_bins))
        else:
            start = int(math.floor(ra_deg - ra_radius))
            end = int(math.floor(ra_deg + ra_radius))
            ra_cells = sorted({value % self.ra_bins for value in range(start, end + 1)})

        chunks = []
        for dec_cell in dec_cells:
            for ra_cell in ra_cells:
                cell = dec_cell * self.ra_bins + ra_cell
                start, end = int(self.offsets[cell]), int(self.offsets[cell + 1])
                if end > start:
                    chunks.append(np.arange(start, end, dtype=np.int32))
        if not chunks:
            empty = np.array([], dtype=np.float64)
            return CatalogView(np.array([], dtype=np.int32), empty, empty, empty)
        indices = np.concatenate(chunks)
        ra = self.ra[indices]
        dec = self.dec[indices]
        separation = angular_distance_deg(ra, dec, ra_deg, dec_deg)
        mag = self.magnitude(indices)
        keep = (separation <= radius_deg) & np.isfinite(mag) & (mag <= mag_limit)
        return CatalogView(indices[keep], ra[keep], dec[keep], mag[keep])


def angular_distance_deg(ra, dec, center_ra: float, center_dec: float):
    ra_r = np.radians(ra)
    dec_r = np.radians(dec)
    cra = math.radians(center_ra)
    cdec = math.radians(center_dec)
    cosine = (
        np.sin(dec_r) * math.sin(cdec)
        + np.cos(dec_r) * math.cos(cdec) * np.cos(ra_r - cra)
    )
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def gnomonic_project(ra, dec, center_ra: float, center_dec: float):
    ra_r = np.radians(ra)
    dec_r = np.radians(dec)
    cra = math.radians(center_ra)
    cdec = math.radians(center_dec)
    delta = ra_r - cra
    denominator = (
        math.sin(cdec) * np.sin(dec_r)
        + math.cos(cdec) * np.cos(dec_r) * np.cos(delta)
    )
    x = np.cos(dec_r) * np.sin(delta) / denominator
    y = (
        math.cos(cdec) * np.sin(dec_r)
        - math.sin(cdec) * np.cos(dec_r) * np.cos(delta)
    ) / denominator
    return np.degrees(x), np.degrees(y)


def inverse_gnomonic(x_deg, y_deg, center_ra: float, center_dec: float):
    x = np.radians(x_deg)
    y = np.radians(y_deg)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    cra, cdec = math.radians(center_ra), math.radians(center_dec)
    rho_safe = np.where(rho == 0, 1, rho)
    dec = np.arcsin(
        np.cos(c) * math.sin(cdec)
        + y * np.sin(c) * math.cos(cdec) / rho_safe
    )
    ra = cra + np.arctan2(
        x * np.sin(c),
        rho_safe * math.cos(cdec) * np.cos(c)
        - y * math.sin(cdec) * np.sin(c),
    )
    ra = np.where(rho == 0, cra, ra)
    dec = np.where(rho == 0, cdec, dec)
    return np.degrees(ra) % 360, np.degrees(dec)


def triangle_signature(points: np.ndarray) -> tuple[float, float, np.ndarray]:
    distances = np.array(
        [
            np.linalg.norm(points[1] - points[2]),
            np.linalg.norm(points[0] - points[2]),
            np.linalg.norm(points[0] - points[1]),
        ]
    )
    order = np.argsort(distances)
    longest = distances[order[-1]]
    if longest <= 0:
        return 0.0, 0.0, order
    return distances[order[0]] / longest, distances[order[1]] / longest, order


def build_triangle_index(
    catalog_path: Path = DEFAULT_CATALOG,
    output: Path = DEFAULT_TRIANGLES,
    mag_limit: float = 9.5,
    neighbors: int = 10,
    min_separation: float = 0.08,
    max_separation: float = 12.0,
    quantization: int = 1000,
) -> None:
    catalog = Tycho2Catalog(catalog_path)
    all_indices = np.arange(len(catalog.ra), dtype=np.int32)
    magnitudes = catalog.magnitude(all_indices)
    bright_indices = all_indices[np.isfinite(magnitudes) & (magnitudes <= mag_limit)]
    print(f"building triangles from {len(bright_indices):,} stars (mag <= {mag_limit})")

    key_values: list[int] = []
    triangle_values: list[tuple[int, int, int]] = []
    center_values: list[tuple[float, float]] = []
    scale_values: list[float] = []
    for position, anchor in enumerate(bright_indices):
        if position % 10000 == 0:
            print(f"  {position:,}/{len(bright_indices):,}")
        ra0, dec0 = float(catalog.ra[anchor]), float(catalog.dec[anchor])
        nearby = catalog.query_cone(ra0, dec0, max_separation, mag_limit)
        if len(nearby.indices) < 3:
            continue
        candidate_mask = nearby.indices != anchor
        nearby_indices = nearby.indices[candidate_mask]
        nearby_magnitudes = nearby.mag[candidate_mask]
        order = np.argsort(nearby_magnitudes)
        selected = nearby_indices[order][:neighbors]
        if len(selected) < 2:
            continue
        candidate_indices = np.concatenate(([anchor], selected))
        x, y = gnomonic_project(
            catalog.ra[candidate_indices], catalog.dec[candidate_indices], ra0, dec0
        )
        projected = np.column_stack((x, y))
        for b, c in itertools.combinations(range(1, len(candidate_indices)), 2):
            points = projected[[0, b, c]]
            sides = [
                np.linalg.norm(points[0] - points[1]),
                np.linalg.norm(points[0] - points[2]),
                np.linalg.norm(points[1] - points[2]),
            ]
            if min(sides) < min_separation or max(sides) > max_separation:
                continue
            ratio1, ratio2, vertex_order = triangle_signature(points)
            if ratio1 < 0.05 or ratio2 > 0.999:
                continue
            triangle = candidate_indices[[0, b, c]][vertex_order]
            q1 = min(quantization, int(round(ratio1 * quantization)))
            q2 = min(quantization, int(round(ratio2 * quantization)))
            key_values.append(q1 * (quantization + 1) + q2)
            triangle_values.append(tuple(int(item) for item in triangle))
            center_values.append((ra0, dec0))
            scale_values.append(float(max(sides)))

    keys = np.asarray(key_values, dtype=np.int32)
    order = np.argsort(keys, kind="stable")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        keys=keys[order],
        triangles=np.asarray(triangle_values, dtype=np.int32)[order],
        centers=np.asarray(center_values, dtype=np.float32)[order],
        longest_sides=np.asarray(scale_values, dtype=np.float32)[order],
        quantization=np.int32(quantization),
        mag_limit=np.float32(mag_limit),
    )
    print(f"wrote {len(keys):,} triangles to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Tycho-2 for star matching")
    subparsers = parser.add_subparsers(dest="command", required=True)
    compact = subparsers.add_parser("build-catalog")
    compact.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    compact.add_argument("--output", type=Path, default=DEFAULT_CATALOG)
    triangles = subparsers.add_parser("build-index")
    triangles.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    triangles.add_argument("--output", type=Path, default=DEFAULT_TRIANGLES)
    triangles.add_argument("--mag-limit", type=float, default=9.5)
    triangles.add_argument("--neighbors", type=int, default=10)
    args = parser.parse_args()
    if args.command == "build-catalog":
        build_compact_catalog(args.raw_dir, args.output)
    else:
        build_triangle_index(
            args.catalog, args.output, args.mag_limit, args.neighbors
        )


if __name__ == "__main__":
    main()
