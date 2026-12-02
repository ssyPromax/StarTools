"""星图后端：Tycho-2 内存缓存、矩形查询、星等/色温/光谱、星座叠加。

从 star_detection/web_app.py 中抽取，去掉图片库与星点识别相关部分。
"""
from __future__ import annotations

import json
import math
import re
import os
from pathlib import Path

import numpy as np

from chinese_star_names import (
    CHINESE_STAR_NAMES_BY_POSITION,
    STELLARIUM_TYC_NAME_DETAILS,
    SUPPLEMENTAL_BRIGHT_STARS,
    chinese_name_for_tyc,
)
from tycho2_catalog import DEFAULT_CATALOG, Tycho2Catalog, gnomonic_project

ROOT = Path(os.environ.get("STAR_TOOLS_ROOT") or Path(__file__).resolve().parent)

STAR_MAP_MAG_LIMIT = 15.5
_STAR_MAP_CATALOG = None
_CONSTELLATION_OVERLAYS = None

WESTERN_CONSTELLATION_ZH = {
    "And": "仙女座",
    "Ant": "唧筒座",
    "Aps": "天燕座",
    "Aql": "天鹰座",
    "Aqr": "宝瓶座",
    "Ara": "天坛座",
    "Ari": "白羊座",
    "Aur": "御夫座",
    "Boo": "牧夫座",
    "Cae": "雕具座",
    "Cam": "鹿豹座",
    "Cap": "摩羯座",
    "Car": "船底座",
    "Cas": "仙后座",
    "Cen": "半人马座",
    "Cep": "仙王座",
    "Cet": "鲸鱼座",
    "Cha": "蝘蜓座",
    "Cir": "圆规座",
    "CMa": "大犬座",
    "CMi": "小犬座",
    "Cnc": "巨蟹座",
    "Col": "天鸽座",
    "Com": "后发座",
    "CrA": "南冕座",
    "CrB": "北冕座",
    "Crt": "巨爵座",
    "Cru": "南十字座",
    "Crv": "乌鸦座",
    "CVn": "猎犬座",
    "Cyg": "天鹅座",
    "Del": "海豚座",
    "Dor": "剑鱼座",
    "Dra": "天龙座",
    "Equ": "小马座",
    "Eri": "波江座",
    "For": "天炉座",
    "Gem": "双子座",
    "Gru": "天鹤座",
    "Her": "武仙座",
    "Hor": "时钟座",
    "Hya": "长蛇座",
    "Hyi": "水蛇座",
    "Ind": "印第安座",
    "Lac": "蝎虎座",
    "Leo": "狮子座",
    "Lep": "天兔座",
    "Lib": "天秤座",
    "LMi": "小狮座",
    "Lup": "豺狼座",
    "Lyn": "天猫座",
    "Lyr": "天琴座",
    "Men": "山案座",
    "Mic": "显微镜座",
    "Mon": "麒麟座",
    "Mus": "苍蝇座",
    "Nor": "矩尺座",
    "Oct": "南极座",
    "Oph": "蛇夫座",
    "Ori": "猎户座",
    "Pav": "孔雀座",
    "Peg": "飞马座",
    "Per": "英仙座",
    "Phe": "凤凰座",
    "Pic": "绘架座",
    "PsA": "南鱼座",
    "Psc": "双鱼座",
    "Pup": "船尾座",
    "Pyx": "罗盘座",
    "Ret": "网罟座",
    "Scl": "玉夫座",
    "Sco": "天蝎座",
    "Sct": "盾牌座",
    "Ser": "巨蛇座",
    "Sex": "六分仪座",
    "Sge": "天箭座",
    "Sgr": "人马座",
    "Tau": "金牛座",
    "Tel": "望远镜座",
    "Tra": "南三角座",
    "TrA": "南三角座",
    "Tri": "三角座",
    "Tuc": "杜鹃座",
    "UMa": "大熊座",
    "UMi": "小熊座",
    "Vel": "船帆座",
    "Vir": "室女座",
    "Vol": "飞鱼座",
    "Vul": "狐狸座",
}


BRIGHT_STAR_SPECTRAL_FALLBACKS = {
    # Used only when Tycho BT/VT is missing for very bright named stars.
    # Spectral types and temperatures are approximate display metadata.
    "TYC 3105-2070-1": {"spectral_type": "A0V", "temperature": 9600},  # Vega / 织女一
    "HIP 91262": {"spectral_type": "A0V", "temperature": 9600},
    "Vega": {"spectral_type": "A0V", "temperature": 9600},
    "织女一": {"spectral_type": "A0V", "temperature": 9600},
    "HIP 97649": {"spectral_type": "A7V", "temperature": 7550},  # Altair / 河鼓二
    "Altair": {"spectral_type": "A7V", "temperature": 7550},
    "河鼓二": {"spectral_type": "A7V", "temperature": 7550},
    "HIP 32349": {"spectral_type": "A1V", "temperature": 9940},  # Sirius / 天狼
    "Sirius": {"spectral_type": "A1V", "temperature": 9940},
    "天狼": {"spectral_type": "A1V", "temperature": 9940},
}


def _finite_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def tycho_bv_from_bt_vt(btmag, vtmag) -> float | None:
    """Approximate Johnson B-V from Tycho BT/VT photometry.

    Tycho-2 does not carry a complete MK spectral type.  For display we derive
    an approximate Johnson colour index from BT-VT and use that for colour and
    a coarse spectral-class label.
    """
    bt = _finite_float(btmag)
    vt = _finite_float(vtmag)
    if bt is None or vt is None:
        return None
    tycho_color = bt - vt
    if not math.isfinite(tycho_color):
        return None
    return max(-0.4, min(2.2, 0.85 * tycho_color))


def color_temperature_from_bv(bv: float | None) -> int | None:
    if bv is None:
        return None
    bv = max(-0.4, min(2.2, float(bv)))
    # Ballesteros-style colour-index to effective-temperature approximation.
    temperature = 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62))
    if not math.isfinite(temperature):
        return None
    return int(round(max(1800.0, min(40000.0, temperature))))


def spectral_class_from_temperature(temperature: int | None) -> str:
    if temperature is None:
        return ""
    if temperature >= 30000:
        return "O"
    if temperature >= 10000:
        return "B"
    if temperature >= 7500:
        return "A"
    if temperature >= 6000:
        return "F"
    if temperature >= 5200:
        return "G"
    if temperature >= 3700:
        return "K"
    return "M"


def photometry_payload(btmag, vtmag) -> dict:
    bt = _finite_float(btmag)
    vt = _finite_float(vtmag)
    bv = tycho_bv_from_bt_vt(bt, vt)
    temperature = color_temperature_from_bv(bv)
    spectral_class = spectral_class_from_temperature(temperature)
    return {
        "btmag": round(bt, 3) if bt is not None else None,
        "vtmag": round(vt, 3) if vt is not None else None,
        "bv": round(float(bv), 3) if bv is not None else None,
        "color_temperature": temperature,
        "spectral_class": spectral_class,
        "spectral_type": spectral_class,
        "spectrum_label": (
            f"{spectral_class}≈{temperature}K"
            if spectral_class and temperature is not None
            else ""
        ),
    }


def apply_spectral_fallback(payload: dict, *keys: str) -> dict:
    if payload.get("color_temperature") is not None:
        return payload
    for key in keys:
        fallback = BRIGHT_STAR_SPECTRAL_FALLBACKS.get(str(key or "").strip())
        if not fallback:
            continue
        spectral_type = str(fallback["spectral_type"])
        temperature = int(fallback["temperature"])
        payload["color_temperature"] = temperature
        payload["spectral_class"] = spectral_type[:1]
        payload["spectral_type"] = spectral_type
        payload["spectrum_label"] = f"{spectral_type}≈{temperature}K"
        payload["spectral_source"] = "fallback"
        return payload
    return payload


class BrightStarMapCatalog:
    """Small in-memory catalogue for the interactive star map.

    The solver still uses the full Tycho-2 catalogue.  This cache keeps the
    Tycho-2 visual stars in memory and lets the tile API apply the current
    magnitude limit, so wide views stay light while zoomed views can reveal
    fainter stars.
    """

    def __init__(self, path: Path | str = DEFAULT_CATALOG, mag_limit: float = STAR_MAP_MAG_LIMIT):
        data = np.load(path, allow_pickle=False)
        vt = data["vtmag"].astype(np.float32)
        bt = data["btmag"].astype(np.float32)
        mag = np.where(np.isfinite(vt), vt, bt).astype(np.float32)
        keep = np.isfinite(mag) & (mag <= float(mag_limit))
        source_indices = np.nonzero(keep)[0].astype(np.int32)
        order = np.argsort(mag[keep], kind="stable")
        source_indices = source_indices[order]

        self.source_indices = source_indices
        self.ra = data["ra"][source_indices].astype(np.float32)
        self.dec = data["dec"][source_indices].astype(np.float32)
        self.mag = mag[source_indices].astype(np.float32)
        self.btmag = bt[source_indices].astype(np.float32)
        self.vtmag = vt[source_indices].astype(np.float32)
        self.tyc1 = data["tyc1"][source_indices].astype(np.uint16)
        self.tyc2 = data["tyc2"][source_indices].astype(np.uint16)
        self.tyc3 = data["tyc3"][source_indices].astype(np.uint8)
        self.mag_limit = float(mag_limit)
        self.chinese_names_by_position = self._build_positional_chinese_names()
        supplement_keys = {
            key
            for row in STELLARIUM_TYC_NAME_DETAILS.values()
            for key in [self.designation_key_from_text(str(row.get("tyc_id", "") or ""))]
            if key is not None
        }
        self.compact_designation_keys = set()
        if supplement_keys:
            for pos in range(len(self.source_indices)):
                key = (int(self.tyc1[pos]), int(self.tyc2[pos]), int(self.tyc3[pos]))
                if key in supplement_keys:
                    self.compact_designation_keys.add(key)
        self.supplemental_stars = self._build_supplemental_stars()
        self.memory_bytes = int(
            self.source_indices.nbytes
            + self.ra.nbytes
            + self.dec.nbytes
            + self.mag.nbytes
            + self.btmag.nbytes
            + self.vtmag.nbytes
            + self.tyc1.nbytes
            + self.tyc2.nbytes
            + self.tyc3.nbytes
        )

    def _build_supplemental_stars(self) -> list[dict]:
        stars = []
        generated_hips: set[int] = set()
        for row in STELLARIUM_TYC_NAME_DETAILS.values():
            original_tyc = str(row.get("tyc_id", "") or "")
            tyc_key = self.designation_key_from_text(original_tyc)
            if not original_tyc or (tyc_key is not None and tyc_key in self.compact_designation_keys):
                continue
            mag_value = row.get("mag")
            ra_value = row.get("ra")
            dec_value = row.get("dec")
            hip_value = row.get("hip")
            if mag_value is None or ra_value is None or dec_value is None or hip_value is None:
                continue
            if math.isfinite(float(mag_value)) and float(mag_value) <= self.mag_limit:
                generated_hips.add(int(hip_value))

        for row in SUPPLEMENTAL_BRIGHT_STARS:
            catalog_id = str(row["id"])
            hip_match = re.fullmatch(r"HIP\s+(\d+)", catalog_id)
            if hip_match and int(hip_match.group(1)) in generated_hips:
                continue
            chinese_name = str(row.get("chinese_name", "")).strip()
            photometry = apply_spectral_fallback(
                photometry_payload(row.get("btmag"), row.get("vtmag")),
                catalog_id,
                row.get("name", ""),
                chinese_name,
            )
            spectrum_label = photometry.get("spectrum_label") or ""
            catalog_label = f"{catalog_id} · {spectrum_label}" if spectrum_label else catalog_id
            display_name = f"{chinese_name} · {catalog_label}" if chinese_name else catalog_label
            star = {
                    "id": f"supp:{catalog_id}",
                    "catalog": "supplemental",
                    "tycho_id": catalog_id,
                    "name": str(row.get("name", "")),
                    "chinese_name": chinese_name,
                    "display_name": display_name,
                    "ra": round(float(row["ra"]) % 360.0, 8),
                    "dec": round(float(row["dec"]), 8),
                    "mag": round(float(row["mag"]), 3),
                    "supplemental": True,
                }
            star.update(photometry)
            stars.append(star)
        for tyc_id, row in STELLARIUM_TYC_NAME_DETAILS.items():
            original_tyc = str(row.get("tyc_id", "") or "")
            if not original_tyc:
                # STELLARIUM_TYC_NAME_DETAILS is keyed by normalized TYC id,
                # while the generated JSON values do not repeat the original
                # display key.  Reconstructing from the normalized key is
                # intentionally avoided; the loader below injects tyc_id.
                continue
            tyc_key = self.designation_key_from_text(original_tyc)
            if tyc_key is not None and tyc_key in self.compact_designation_keys:
                continue
            mag_value = row.get("mag")
            if mag_value is None or not math.isfinite(float(mag_value)):
                continue
            if float(mag_value) > self.mag_limit:
                continue
            ra_value = row.get("ra")
            dec_value = row.get("dec")
            if ra_value is None or dec_value is None:
                continue
            chinese_name = str(row.get("primary_chinese_name", "")).strip()
            if not chinese_name:
                continue
            hip = row.get("hip")
            photometry = apply_spectral_fallback(
                photometry_payload(row.get("btmag"), row.get("vtmag")),
                original_tyc,
                f"HIP {hip}" if hip is not None else "",
                chinese_name,
            )
            spectrum_label = photometry.get("spectrum_label") or ""
            tyc_label = f"{original_tyc} · {spectrum_label}" if spectrum_label else original_tyc
            star = {
                    "id": f"supp:{original_tyc}",
                    "catalog": str(row.get("source_table", "tycho2_supplement")),
                    "tycho_id": original_tyc,
                    "hip": int(hip) if hip is not None else None,
                    "name": "",
                    "chinese_name": chinese_name,
                    "display_name": f"{chinese_name} · {tyc_label}",
                    "ra": round(float(ra_value) % 360.0, 8),
                    "dec": round(float(dec_value), 8),
                    "mag": round(float(mag_value), 3),
                    "supplemental": True,
                }
            star.update(photometry)
            stars.append(star)
        stars.sort(key=lambda item: float(item["mag"]))
        return stars

    def _build_positional_chinese_names(self) -> dict[int, str]:
        names: dict[int, str] = {}
        if not len(self.ra):
            return names
        ra_rad = np.radians(self.ra.astype(np.float64))
        dec_rad = np.radians(self.dec.astype(np.float64))
        sin_dec = np.sin(dec_rad)
        cos_dec = np.cos(dec_rad)
        for row in CHINESE_STAR_NAMES_BY_POSITION:
            target_ra = math.radians(float(row["ra"]))
            target_dec = math.radians(float(row["dec"]))
            cosine = (
                sin_dec * math.sin(target_dec)
                + cos_dec * math.cos(target_dec) * np.cos(ra_rad - target_ra)
            )
            distance = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
            pos = int(np.argmin(distance))
            if float(distance[pos]) <= 0.05:
                names[int(self.source_indices[pos])] = str(row["name"])
        return names

    @property
    def count(self) -> int:
        return int(len(self.source_indices))

    def designation(self, position: int) -> str:
        return (
            f"TYC {int(self.tyc1[position])}-"
            f"{int(self.tyc2[position])}-{int(self.tyc3[position])}"
        )

    @staticmethod
    def designation_key_from_text(value: str) -> tuple[int, int, int] | None:
        match = re.fullmatch(r"\s*TYC\s+(\d+)-(\d+)-(\d+)\s*", value)
        if not match:
            return None
        return (int(match.group(1)), int(match.group(2)), int(match.group(3)))

    def query_rect(
        self,
        ra_min: float,
        ra_max: float,
        dec_min: float,
        dec_max: float,
        mag_limit: float,
        max_stars: int,
    ) -> list[dict]:
        effective_mag = min(float(mag_limit), self.mag_limit)
        if ra_min <= ra_max:
            ra_keep = (self.ra >= ra_min) & (self.ra < ra_max)
        else:
            ra_keep = (self.ra >= ra_min) | (self.ra < ra_max)
        keep = (
            ra_keep
            & (self.dec >= dec_min)
            & (self.dec < dec_max)
            & (self.mag <= effective_mag)
        )
        positions = np.nonzero(keep)[0]
        if len(positions) > max_stars:
            positions = positions[np.argsort(self.mag[positions], kind="stable")[:max_stars]]
        else:
            positions = positions[np.argsort(self.mag[positions], kind="stable")]
        stars = [
            self.star_payload(int(pos))
            for pos in positions
        ]
        for star in self.supplemental_stars:
            if float(star["mag"]) > effective_mag:
                continue
            ra = float(star["ra"])
            dec = float(star["dec"])
            if ra_min <= ra_max:
                ra_in_range = ra_min <= ra < ra_max
            else:
                ra_in_range = ra >= ra_min or ra < ra_max
            if ra_in_range and dec_min <= dec < dec_max:
                stars.append(dict(star))
        stars.sort(key=lambda item: float(item["mag"]))
        return stars

    def star_payload(self, position: int) -> dict:
        tycho_id = self.designation(position)
        source_index = int(self.source_indices[position])
        chinese_name = chinese_name_for_tyc(tycho_id) or self.chinese_names_by_position.get(source_index, "")
        photometry = apply_spectral_fallback(
            photometry_payload(self.btmag[position], self.vtmag[position]),
            tycho_id,
            chinese_name,
        )
        spectrum_label = photometry.get("spectrum_label") or ""
        tycho_label = f"{tycho_id} · {spectrum_label}" if spectrum_label else tycho_id
        label = f"{chinese_name} · {tycho_label}" if chinese_name else tycho_label
        return {
            "id": source_index,
            "catalog": "tycho2",
            "tycho_id": tycho_id,
            "chinese_name": chinese_name,
            "display_name": label,
            "ra": round(float(self.ra[position]), 8),
            "dec": round(float(self.dec[position]), 8),
            "mag": round(float(self.mag[position]), 3),
            "supplemental": False,
            **photometry,
        }


def star_map_catalog() -> BrightStarMapCatalog:
    global _STAR_MAP_CATALOG
    if _STAR_MAP_CATALOG is None:
        _STAR_MAP_CATALOG = BrightStarMapCatalog(DEFAULT_CATALOG)
        print(
            "[star-map] loaded in-memory Tycho-2 subset: "
            f"mag<={_STAR_MAP_CATALOG.mag_limit:g}, stars={_STAR_MAP_CATALOG.count:,}, "
            f"arrays={_STAR_MAP_CATALOG.memory_bytes / 1024 / 1024:.2f} MiB"
        )
    return _STAR_MAP_CATALOG


def _load_western_constellation_lines() -> tuple[list[dict], dict]:
    """Build western constellation stick-figure lines from Stellarium skycultures.

    Stellarium stores western constellation line definitions as HIP number
    polylines.  The generated ``hip_tycho_positions.json`` cache adds local
    Tycho-2 coordinates for every HIP used by the line table.
    """
    skyculture_path = ROOT / "external" / "stellarium-skycultures" / "western" / "index.json"
    position_cache_path = ROOT / "tycho2" / "hip_tycho_positions.json"
    if not skyculture_path.is_file() or not position_cache_path.is_file():
        return [], {
            "source": "missing",
            "skyculture_path": str(skyculture_path),
            "position_cache_path": str(position_cache_path),
        }

    skyculture = json.loads(skyculture_path.read_text(encoding="utf-8"))
    position_cache = json.loads(position_cache_path.read_text(encoding="utf-8"))

    hip_points: dict[int, dict] = {}
    for hip_text, item in position_cache.get("hip_positions", {}).items():
        hip = int(hip_text)
        ra = item.get("ra")
        dec = item.get("dec")
        mag = item.get("mag")
        if ra is None or dec is None:
            continue
        payload = {
            "hip": hip,
            "tyc_id": item.get("tyc_id"),
            "ra": float(ra) % 360.0,
            "dec": float(dec),
            "mag": float(mag) if mag is not None and math.isfinite(float(mag)) else 99.0,
        }
        previous = hip_points.get(hip)
        if previous is None or payload["mag"] < previous["mag"]:
            hip_points[hip] = payload

    constellation_lines: list[dict] = []
    missing_hips: set[int] = set()
    total_segments = 0
    skipped_segments = 0
    for constellation in skyculture.get("constellations", []):
        common_name = constellation.get("common_name", {})
        native_name = str(common_name.get("native") or "").strip()
        english_name = str(common_name.get("english") or constellation.get("id") or "").strip()
        display_name = native_name or english_name
        iau = str(constellation.get("iau") or constellation.get("id") or "").strip()

        segments = []
        hip_segments = []
        for line in constellation.get("lines", []):
            total_segments += 1
            segment = []
            hip_segment = []
            for item in line:
                if not isinstance(item, int):
                    continue
                hip = item
                hip_int = int(hip)
                point_data = hip_points.get(hip_int)
                if point_data is None:
                    missing_hips.add(hip_int)
                    continue
                segment.append([round(point_data["ra"], 6), round(point_data["dec"], 6)])
                hip_segment.append(hip_int)
            if len(segment) >= 2:
                segments.append(segment)
                hip_segments.append(hip_segment)
            else:
                skipped_segments += 1

        if segments:
            chinese_name = WESTERN_CONSTELLATION_ZH.get(iau, "")
            display_label = f"{display_name} / {chinese_name}" if chinese_name else display_name
            constellation_lines.append(
                {
                    "abbr": iau,
                    "name": display_name,
                    "chinese_name": chinese_name,
                    "display_label": display_label,
                    "english_name": english_name,
                    "pronounce": common_name.get("pronounce", ""),
                    "segments": segments,
                    "hip_segments": hip_segments,
                }
            )

    stats = {
        "source": "Stellarium/stellarium-skycultures western/index.json",
        "constellations": len(constellation_lines),
        "segments": total_segments,
        "skipped_segments": skipped_segments,
        "missing_hips": len(missing_hips),
    }
    return constellation_lines, stats


def constellation_overlays() -> dict:
    global _CONSTELLATION_OVERLAYS
    if _CONSTELLATION_OVERLAYS is not None:
        return _CONSTELLATION_OVERLAYS

    bundled_data_dir = ROOT / "astropy_data"
    if (bundled_data_dir / "constellation_data_roman87.dat").is_file():
        data_dir = bundled_data_dir
    else:
        try:
            import astropy.coordinates as coordinates
        except Exception as exc:
            raise RuntimeError("星座边界需要 Astropy 数据文件") from exc
        data_dir = Path(coordinates.__file__).resolve().parent / "data"
    boundary_path = data_dir / "constellation_data_roman87.dat"
    names_path = data_dir / "constellation_names.dat"
    names = {}
    if names_path.is_file():
        for line in names_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                names[parts[0]] = parts[1]

    boundaries = []
    label_accumulator: dict[str, list[tuple[float, float]]] = {}
    for line in boundary_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        ra_min_h, ra_max_h, dec_deg, abbr = float(parts[0]), float(parts[1]), float(parts[2]), parts[3]
        ra_min = (ra_min_h * 15.0) % 360.0
        ra_max = (ra_max_h * 15.0) % 360.0
        boundaries.append(
            {
                "abbr": abbr,
                "name": names.get(abbr, abbr),
                "ra_min": round(ra_min, 6),
                "ra_max": round(ra_max, 6),
                "dec": round(dec_deg, 6),
            }
        )
        mid_ra = (ra_min + ((ra_max - ra_min + 360.0) % 360.0) / 2.0) % 360.0
        label_accumulator.setdefault(abbr, []).append((mid_ra, dec_deg))

    labels = []
    for abbr, values in label_accumulator.items():
        if not values:
            continue
        sin_sum = sum(math.sin(ra * math.pi / 180.0) for ra, _ in values)
        cos_sum = sum(math.cos(ra * math.pi / 180.0) for ra, _ in values)
        ra = (math.degrees(math.atan2(sin_sum, cos_sum)) + 360.0) % 360.0
        dec = sum(dec for _, dec in values) / len(values)
        labels.append(
            {
                "abbr": abbr,
                "name": names.get(abbr, abbr),
                "ra": round(ra, 6),
                "dec": round(dec, 6),
            }
        )

    lines, line_stats = _load_western_constellation_lines()

    _CONSTELLATION_OVERLAYS = {
        "source": "Astropy Roman 1987 IAU boundaries + Stellarium western constellation lines",
        "line_source": line_stats,
        "boundaries": boundaries,
        "labels": labels,
        "lines": lines,
    }
    return _CONSTELLATION_OVERLAYS


