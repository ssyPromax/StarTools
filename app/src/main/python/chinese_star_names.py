"""Chinese asterism/star-name helpers for Tycho-2 matches.

The Tycho-2 catalogue itself stores astrometric identifiers, not traditional
Chinese star names.  This module adds a small, explicit overlay keyed by TYC
designation.  It is intentionally data-driven so more asterism names can be
added without changing the matching algorithm.
"""

from __future__ import annotations

import json
import re
import os
from pathlib import Path


def normalize_tyc_id(value: str) -> str:
    """Return a compact, case-insensitive TYC key such as ``TYC264229291``."""
    return re.sub(r"[^A-Z0-9]", "", value.upper())


# Seed names used by the current Lyra workflow.  Close Tycho-2 components of
# beta Lyrae are mapped to the same traditional system name because low
# resolution / saturated images may match either component.
MANUAL_CHINESE_STAR_NAMES_BY_TYC = {
    normalize_tyc_id("TYC 2642-2929-1"): "渐台二",
    normalize_tyc_id("TYC 2642-2930-1"): "渐台二",
    normalize_tyc_id("TYC 2643-3346-1"): "渐台三",
}


def _load_stellarium_tyc_names() -> tuple[dict[str, str], dict[str, dict]]:
    """Load generated Stellarium HIP/TYC Chinese names if available."""
    path = Path(os.environ.get("STAR_TOOLS_ROOT") or Path(__file__).resolve().parent) / "tycho2" / "chinese_hip_tyc_names.json"
    if not path.is_file():
        return {}, {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}

    names: dict[str, str] = {}
    details: dict[str, dict] = {}
    for tyc, item in payload.get("tyc_to_chinese", {}).items():
        key = normalize_tyc_id(tyc)
        chinese_name = str(item.get("primary_chinese_name", "")).strip()
        if not chinese_name:
            continue
        names[key] = chinese_name
        details[key] = {**item, "tyc_id": tyc}
    return names, details


STELLARIUM_CHINESE_STAR_NAMES_BY_TYC, STELLARIUM_TYC_NAME_DETAILS = _load_stellarium_tyc_names()

CHINESE_STAR_NAMES_BY_TYC = {
    **STELLARIUM_CHINESE_STAR_NAMES_BY_TYC,
    **MANUAL_CHINESE_STAR_NAMES_BY_TYC,
}

# Common bright-star Chinese asterism/star names.  These are used by the
# interactive star map to attach labels to the nearest Tycho-2 star when a
# direct TYC mapping is not yet present.  RA/Dec are J2000 degrees.
#
# This is intentionally data-driven: adding more rows here immediately extends
# the star-map labels without changing rendering code.
CHINESE_STAR_NAMES_BY_POSITION = [
    {"name": "织女一", "ra": 279.234735, "dec": 38.783689},
    {"name": "河鼓二", "ra": 297.695827, "dec": 8.868322},
    {"name": "天津四", "ra": 310.357980, "dec": 45.280339},
    {"name": "大角", "ra": 213.915300, "dec": 19.182410},
    {"name": "角宿一", "ra": 201.298247, "dec": -11.161319},
    {"name": "心宿二", "ra": 247.351915, "dec": -26.431946},
    {"name": "毕宿五", "ra": 68.980163, "dec": 16.509302},
    {"name": "参宿四", "ra": 88.792939, "dec": 7.407064},
    {"name": "参宿七", "ra": 78.634467, "dec": -8.201638},
    {"name": "天狼", "ra": 101.287155, "dec": -16.716116},
    {"name": "老人", "ra": 95.987958, "dec": -52.695661},
    {"name": "南河三", "ra": 114.825493, "dec": 5.224993},
    {"name": "五车二", "ra": 79.172328, "dec": 45.997991},
    {"name": "北河二", "ra": 113.649428, "dec": 31.888276},
    {"name": "北河三", "ra": 116.328958, "dec": 28.026199},
    {"name": "轩辕十四", "ra": 152.092962, "dec": 11.967209},
    {"name": "北落师门", "ra": 344.412693, "dec": -29.622237},
    {"name": "水委一", "ra": 24.428523, "dec": -57.236753},
    {"name": "壁宿二", "ra": 2.096916, "dec": 29.090432},
    {"name": "大陵五", "ra": 47.042215, "dec": 40.955647},
    {"name": "天枢", "ra": 165.932000, "dec": 61.751000},
    {"name": "天璇", "ra": 165.460000, "dec": 56.382000},
    {"name": "天玑", "ra": 178.458000, "dec": 53.695000},
    {"name": "天权", "ra": 183.856000, "dec": 57.032000},
    {"name": "玉衡", "ra": 193.507000, "dec": 55.959000},
    {"name": "开阳", "ra": 200.981000, "dec": 54.925000},
    {"name": "摇光", "ra": 206.885000, "dec": 49.313000},
]


# Supplemental bright-star layer for the interactive sky map.  Tycho-2 is not a
# complete visual atlas for very bright stars in this project’s compact table,
# so these stars are drawn explicitly and can also be used by constellation
# lines.  IDs are deliberately non-Tycho identifiers.
SUPPLEMENTAL_BRIGHT_STARS = [
    {"id": "HIP 91262", "name": "Vega", "chinese_name": "织女一", "ra": 279.234735, "dec": 38.783689, "mag": 0.03},
    {"id": "HIP 97649", "name": "Altair", "chinese_name": "河鼓二", "ra": 297.695827, "dec": 8.868322, "mag": 0.77},
    {"id": "HIP 102098", "name": "Deneb", "chinese_name": "天津四", "ra": 310.357980, "dec": 45.280339, "mag": 1.25},
    {"id": "HIP 69673", "name": "Arcturus", "chinese_name": "大角", "ra": 213.915300, "dec": 19.182410, "mag": -0.05},
    {"id": "HIP 65474", "name": "Spica", "chinese_name": "角宿一", "ra": 201.298247, "dec": -11.161319, "mag": 0.98},
    {"id": "HIP 80763", "name": "Antares", "chinese_name": "心宿二", "ra": 247.351915, "dec": -26.431946, "mag": 1.06},
    {"id": "HIP 21421", "name": "Aldebaran", "chinese_name": "毕宿五", "ra": 68.980163, "dec": 16.509302, "mag": 0.85},
    {"id": "HIP 27989", "name": "Betelgeuse", "chinese_name": "参宿四", "ra": 88.792939, "dec": 7.407064, "mag": 0.50},
    {"id": "HIP 24436", "name": "Rigel", "chinese_name": "参宿七", "ra": 78.634467, "dec": -8.201638, "mag": 0.18},
    {"id": "HIP 32349", "name": "Sirius", "chinese_name": "天狼", "ra": 101.287155, "dec": -16.716116, "mag": -1.46},
    {"id": "HIP 30438", "name": "Canopus", "chinese_name": "老人", "ra": 95.987958, "dec": -52.695661, "mag": -0.74},
    {"id": "HIP 37279", "name": "Procyon", "chinese_name": "南河三", "ra": 114.825493, "dec": 5.224993, "mag": 0.40},
    {"id": "HIP 24608", "name": "Capella", "chinese_name": "五车二", "ra": 79.172328, "dec": 45.997991, "mag": 0.08},
    {"id": "HIP 36850", "name": "Castor", "chinese_name": "北河二", "ra": 113.649428, "dec": 31.888276, "mag": 1.58},
    {"id": "HIP 37826", "name": "Pollux", "chinese_name": "北河三", "ra": 116.328958, "dec": 28.026199, "mag": 1.14},
    {"id": "HIP 49669", "name": "Regulus", "chinese_name": "轩辕十四", "ra": 152.092962, "dec": 11.967209, "mag": 1.35},
    {"id": "HIP 113368", "name": "Fomalhaut", "chinese_name": "北落师门", "ra": 344.412693, "dec": -29.622237, "mag": 1.16},
    {"id": "HIP 7588", "name": "Achernar", "chinese_name": "水委一", "ra": 24.428523, "dec": -57.236753, "mag": 0.46},
    {"id": "HIP 677", "name": "Alpheratz", "chinese_name": "壁宿二", "ra": 2.096916, "dec": 29.090432, "mag": 2.07},
    {"id": "HIP 14576", "name": "Algol", "chinese_name": "大陵五", "ra": 47.042215, "dec": 40.955647, "mag": 2.12},
    {"id": "HIP 53910", "name": "Dubhe", "chinese_name": "天枢", "ra": 165.932000, "dec": 61.751000, "mag": 1.79},
    {"id": "HIP 53961", "name": "Merak", "chinese_name": "天璇", "ra": 165.460000, "dec": 56.382000, "mag": 2.37},
    {"id": "HIP 58001", "name": "Phecda", "chinese_name": "天玑", "ra": 178.458000, "dec": 53.695000, "mag": 2.44},
    {"id": "HIP 59774", "name": "Megrez", "chinese_name": "天权", "ra": 183.856000, "dec": 57.032000, "mag": 3.31},
    {"id": "HIP 62956", "name": "Alioth", "chinese_name": "玉衡", "ra": 193.507000, "dec": 55.959000, "mag": 1.76},
    {"id": "HIP 65378", "name": "Mizar", "chinese_name": "开阳", "ra": 200.981000, "dec": 54.925000, "mag": 2.23},
    {"id": "HIP 67301", "name": "Alkaid", "chinese_name": "摇光", "ra": 206.885000, "dec": 49.313000, "mag": 1.86},
    {"id": "HIP 91971", "name": "Zeta Lyrae", "chinese_name": "", "ra": 281.414100, "dec": 37.605100, "mag": 4.34},
    {"id": "HIP 92791", "name": "Delta Lyrae", "chinese_name": "", "ra": 283.626200, "dec": 36.898600, "mag": 4.22},
]


CHINESE_STAR_NAMES_BY_COMMON_NAME = {
    "织女星": "织女星",
    "vega": "织女星",
    "渐台二": "渐台二",
    "beta lyrae": "渐台二",
    "β lyrae": "渐台二",
    "渐台三": "渐台三",
    "gamma lyrae": "渐台三",
    "γ lyrae": "渐台三",
}


def chinese_name_for_tyc(tycho_id: str) -> str:
    """Look up a Chinese asterism/star name for a Tycho-2 designation."""
    return CHINESE_STAR_NAMES_BY_TYC.get(normalize_tyc_id(tycho_id), "")


def display_name_for_tyc(tycho_id: str) -> str:
    """Return a combined display label, preserving the original TYC id."""
    chinese_name = chinese_name_for_tyc(tycho_id)
    return f"{chinese_name} · {tycho_id}" if chinese_name else tycho_id
