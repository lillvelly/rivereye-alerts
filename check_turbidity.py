import csv
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ee
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
SITES_CONFIG_PATH = BASE_DIR / "sites.json"

EE_PROJECT_ID = os.environ.get("EE_PROJECT_ID", "").strip()
ALERT_WEBHOOK_URL = os.environ.get("ALERT_WEBHOOK_URL", "").strip()

NDTI_BASELINE = float(os.environ.get("NDTI_BASELINE", "0.05"))
NDTI_SPIKE_DELTA = float(os.environ.get("NDTI_SPIKE_DELTA", "0.12"))
GALAMSEY_NDTI_MIN = float(os.environ.get("GALAMSEY_NDTI_MIN", "0.25"))
GALAMSEY_DELTA_MIN = float(os.environ.get("GALAMSEY_DELTA_MIN", "0.12"))
MAX_CLOUD_PCT = float(os.environ.get("MAX_CLOUD_PCT", "35"))
MAX_AOI_CLOUD_PCT = float(os.environ.get("MAX_AOI_CLOUD_PCT", "20"))
COOLDOWN_DAYS = int(os.environ.get("COOLDOWN_DAYS", "7"))
MIN_WATER_PIXELS = int(os.environ.get("MIN_WATER_PIXELS", "25"))
ROLLING_BASELINE_WINDOW = int(os.environ.get("ROLLING_BASELINE_WINDOW", "5"))
SAR_ALERT_DB = float(os.environ.get("SAR_ALERT_DB", "-11.5"))
SAR_WATER_DB_THRESHOLD = float(os.environ.get("SAR_WATER_DB_THRESHOLD", "-15.5"))
MIN_FLOOD_AREA_HA = float(os.environ.get("MIN_FLOOD_AREA_HA", "0.5"))
LOOKBACK_DAYS = int(os.environ.get("LOOKBACK_DAYS", "20"))
FORCE_ALERT = os.environ.get("FORCE_ALERT", "").strip().lower() in {"1", "true", "yes"}

CSV_PATH = BASE_DIR / "logs" / "turbidity_checks.csv"
CSV_FIELDS = [
    "site_name",
    "role",
    "scene_id",
    "scene_date",
    "cloud_pct",
    "aoi_cloud_pct",
    "water_pixels",
    "sensor",
    "ndti_median",
    "baseline_ndti",
    "s2_status",
    "sar_scene_id",
    "sar_date",
    "sar_vv_db",
    "sar_vh_db",
    "sar_water_area_ha",
    "sar_status",
    "status",
    "alert_sent",
    "logged_at_utc",
]


def init_ee() -> None:
    if not EE_PROJECT_ID:
        raise ValueError("EE_PROJECT_ID is missing in .env or environment")
    ee.Initialize(project=EE_PROJECT_ID)


def default_aoi_specs() -> dict[str, dict]:
    return {
        "lake_volta_akosombo": {
            "role": "reference",
            "alerts_enabled": True,
            "coords": [[
                [0.0960917107728454, 6.394513943160889],
                [0.09111353084120477, 6.386495990478676],
                [0.10304399653944696, 6.383254654802167],
                [0.09549089595350946, 6.3631237953634905],
                [0.10922380610975946, 6.359541102035493],
                [0.12330003901991571, 6.389225520392904],
                [0.0988382928040954, 6.393405084853522],
                [0.0960917107728454, 6.394513943160889],
            ]],
        },
        "akim_oda_plume": {
            "role": "target",
            "alerts_enabled": True,
            "coords": [[
                [-0.992958, 5.945369],
                [-0.991317, 5.944058],
                [-0.985303, 5.950353],
                [-0.986822, 5.951733],
                [-0.992958, 5.945369],
            ]],
        },
        "akim_oda_downstream": {
            "role": "target",
            "alerts_enabled": True,
            "coords": [[
                [-0.996428, 5.937081],
                [-0.997886, 5.937967],
                [-0.997853, 5.940581],
                [-0.996494, 5.942406],
                [-0.996428, 5.937081],
            ]],
        },
    }


def get_aoi_zones() -> dict[str, dict]:
    specs = default_aoi_specs()
    if SITES_CONFIG_PATH.exists():
        raw = json.loads(SITES_CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw:
            specs = raw

    zones: dict[str, dict] = {}
    for site_name, cfg in specs.items():
        coords = cfg["coords"]
        zones[site_name] = {
            "role": cfg.get("role", "monitored"),
            "alerts_enabled": bool(cfg.get("alerts_enabled", True)),
            "galamsey_ndti_min": float(cfg.get("galamsey_ndti_min", GALAMSEY_NDTI_MIN)),
            "geometry": ee.Geometry.Polygon(coords),
        }
    return zones


def get_akim_oda_aoi() -> ee.Geometry:
    zones = get_aoi_zones()
    if "akim_oda_plume" in zones:
        return zones["akim_oda_plume"]["geometry"]
    return next(iter(zones.values()))["geometry"]


def cloud_shadow_mask(img: ee.Image) -> ee.Image:
    scl = img.select("SCL")
    return (
        scl.eq(0)
        .Or(scl.eq(1))
        .Or(scl.eq(3))
        .Or(scl.eq(8))
        .Or(scl.eq(9))
        .Or(scl.eq(10))
        .Or(scl.eq(11))
    )


def mask_s2_sr(img: ee.Image) -> ee.Image:
    return img.updateMask(cloud_shadow_mask(img).Not())


def compute_aoi_cloud_pct(img: ee.Image, aoi: ee.Geometry) -> float | None:
    bad = cloud_shadow_mask(img).rename("bad")
    stats = (
        bad.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=20,
            maxPixels=1e6,
        )
        .getInfo()
        or {}
    )
    frac = stats.get("bad")
    if frac is None:
        return None
    return round(float(frac) * 100.0, 2)


def ensure_csv() -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
        with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()


def read_rows() -> list[dict]:
    ensure_csv()
    with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_effective_baseline(rows: list[dict], site_name: str) -> tuple[float, str]:
    vals: list[float] = []
    for r in reversed(rows):
        if (r.get("site_name") or "").strip() != site_name:
            continue
        if (r.get("s2_status") or r.get("status") or "").strip() not in {"ok", "spike"}:
            continue
        raw = (r.get("ndti_median") or "").strip()
        if not raw:
            continue
        try:
            vals.append(float(raw))
        except ValueError:
            continue
        if len(vals) >= ROLLING_BASELINE_WINDOW:
            break

    if not vals:
        return NDTI_BASELINE, "static"

    vals.sort()
    mid = len(vals) // 2
    if len(vals) % 2 == 1:
        return round(vals[mid], 4), "rolling"
    return round((vals[mid - 1] + vals[mid]) / 2.0, 4), "rolling"


def compute_sar_area_delta_pct(rows: list[dict], site_name: str, current_area_raw: object) -> str:
    try:
        current_area = float(current_area_raw)
    except (TypeError, ValueError):
        return ""

    for r in reversed(rows):
        if (r.get("site_name") or "").strip() != site_name:
            continue
        raw_prev = (r.get("sar_water_area_ha") or "").strip()
        try:
            prev_area = float(raw_prev)
        except ValueError:
            continue
        if prev_area > 0:
            delta_pct = ((current_area - prev_area) / prev_area) * 100.0
            return f"{delta_pct:+.1f}%"
    return ""


def fetch_sar_metrics(aoi: ee.Geometry, start_dt: datetime, end_dt: datetime) -> dict:
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(
            start_dt.strftime("%Y-%m-%d"),
            (end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
        )
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .sort("system:time_start", False)
    )

    if s1.size().getInfo() == 0:
        return {
            "sar_scene_id": f"s1_none_{end_dt.strftime('%Y-%m-%d')}",
            "sar_date": end_dt.strftime("%Y-%m-%d"),
            "sar_vv_db": "",
            "sar_vh_db": "",
            "sar_water_area_ha": "",
            "sar_status": "no_data",
        }

    img = ee.Image(s1.first())
    scene_id = img.get("system:index").getInfo() or f"s1_{end_dt.strftime('%Y-%m-%d')}"
    ts_ms = img.get("system:time_start").getInfo()
    scene_date = (
        datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        if ts_ms is not None
        else end_dt.strftime("%Y-%m-%d")
    )

    bands = img.bandNames().getInfo() or []
    vv = img.select("VV").focal_median(50, "circle", "meters").rename("VV")
    has_vh = "VH" in bands
    stack = vv.addBands(img.select("VH").focal_median(50, "circle", "meters").rename("VH")) if has_vh else vv

    sar_stats = (
        stack.reduceRegion(
            reducer=ee.Reducer.median(),
            geometry=aoi,
            scale=20,
            maxPixels=1e6,
        )
        .getInfo()
        or {}
    )
    vv_db = sar_stats.get("VV")
    vh_db = sar_stats.get("VH") if has_vh else None

    water_area_stats = (
        vv.lt(SAR_WATER_DB_THRESHOLD)
        .multiply(ee.Image.pixelArea())
        .divide(10000)
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=aoi,
            scale=20,
            maxPixels=1e6,
        )
        .getInfo()
        or {}
    )
    water_area_ha = water_area_stats.get("VV")

    if vv_db is None:
        sar_status = "no_data"
    elif float(vv_db) >= SAR_ALERT_DB:
        area_val = float(water_area_ha) if water_area_ha is not None else 0.0
        sar_status = "sar_elevated_open_water" if area_val >= MIN_FLOOD_AREA_HA else "sar_elevated_bank_check"
    else:
        sar_status = "sar_normal"

    return {
        "sar_scene_id": f"S1_{scene_id}",
        "sar_date": scene_date,
        "sar_vv_db": round(float(vv_db), 4) if vv_db is not None else "",
        "sar_vh_db": round(float(vh_db), 4) if vh_db is not None else "",
        "sar_water_area_ha": round(float(water_area_ha), 2) if water_area_ha is not None else "",
        "sar_status": sar_status,
    }


def fetch_s2_metrics(
    aoi: ee.Geometry,
    effective_baseline: float,
    start_dt: datetime,
    end_dt: datetime,
) -> dict:
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(
            start_dt.strftime("%Y-%m-%d"),
            (end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
        )
        .sort("system:time_start", False)
    )

    if col.size().getInfo() == 0:
        return {
            "scene_id": f"s2_none_{end_dt.strftime('%Y-%m-%d')}",
            "scene_date": end_dt.strftime("%Y-%m-%d"),
            "cloud_pct": "",
            "aoi_cloud_pct": "",
            "water_pixels": 0,
            "sensor": "S2_SR",
            "ndti_median": "",
            "baseline_ndti": effective_baseline,
            "s2_status": "no_data",
        }

    img = ee.Image(col.first())
    props = img.toDictionary(["PRODUCT_ID", "CLOUDY_PIXEL_PERCENTAGE", "system:time_start"]).getInfo() or {}

    scene_id = props.get("PRODUCT_ID") or img.id().getInfo() or f"unknown_{end_dt.strftime('%Y-%m-%d')}"
    cloud_raw = props.get("CLOUDY_PIXEL_PERCENTAGE")
    ts_ms = props.get("system:time_start")
    scene_date = (
        datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        if ts_ms is not None
        else end_dt.strftime("%Y-%m-%d")
    )
    cloud_pct = round(float(cloud_raw), 2) if cloud_raw is not None else ""
    aoi_cloud_pct = compute_aoi_cloud_pct(img, aoi)

    if (cloud_raw is not None and float(cloud_raw) > MAX_CLOUD_PCT) or (
        aoi_cloud_pct is not None and aoi_cloud_pct > MAX_AOI_CLOUD_PCT
    ):
        return {
            "scene_id": f"{scene_id}|cloudy_s2",
            "scene_date": scene_date,
            "cloud_pct": cloud_pct,
            "aoi_cloud_pct": aoi_cloud_pct if aoi_cloud_pct is not None else "",
            "water_pixels": 0,
            "sensor": "S2_SR",
            "ndti_median": "",
            "baseline_ndti": effective_baseline,
            "s2_status": "cloud_masked",
        }

    masked = mask_s2_sr(img)
    mndwi = masked.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    ndwi = masked.normalizedDifference(["B3", "B8"]).rename("NDWI")
    ndti = masked.normalizedDifference(["B4", "B3"]).rename("NDTI")

    water_mask = mndwi.gt(0.0).Or(ndwi.gt(0.05))
    water_ndti = ndti.updateMask(water_mask)

    count_stats = (
        water_mask.selfMask()
        .reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=aoi,
            scale=10,
            maxPixels=1e6,
        )
        .getInfo()
        or {}
    )
    water_pixels = int(count_stats.get("MNDWI") or count_stats.get("NDWI") or 0)
    if water_pixels < MIN_WATER_PIXELS:
        return {
            "scene_id": f"{scene_id}|low_water_s2",
            "scene_date": scene_date,
            "cloud_pct": cloud_pct,
            "aoi_cloud_pct": aoi_cloud_pct if aoi_cloud_pct is not None else "",
            "water_pixels": water_pixels,
            "sensor": "S2_SR",
            "ndti_median": "",
            "baseline_ndti": effective_baseline,
            "s2_status": "low_water",
        }

    stats = (
        water_ndti.reduceRegion(
            reducer=ee.Reducer.median(),
            geometry=aoi,
            scale=10,
            maxPixels=1e6,
        )
        .getInfo()
        or {}
    )

    ndti_median = stats.get("NDTI")
    if ndti_median is None:
        return {
            "scene_id": f"{scene_id}|no_ndti_s2",
            "scene_date": scene_date,
            "cloud_pct": cloud_pct,
            "aoi_cloud_pct": aoi_cloud_pct if aoi_cloud_pct is not None else "",
            "water_pixels": water_pixels,
            "sensor": "S2_SR",
            "ndti_median": "",
            "baseline_ndti": effective_baseline,
            "s2_status": "cloud_masked",
        }

    ndti_val = float(ndti_median)
    is_spike = ndti_val >= (effective_baseline + NDTI_SPIKE_DELTA)
    return {
        "scene_id": scene_id,
        "scene_date": scene_date,
        "cloud_pct": cloud_pct,
        "aoi_cloud_pct": aoi_cloud_pct if aoi_cloud_pct is not None else "",
        "water_pixels": water_pixels,
        "sensor": "S2_SR",
        "ndti_median": round(ndti_val, 4),
        "baseline_ndti": effective_baseline,
        "s2_status": "spike" if is_spike else "ok",
    }


def is_sar_elevated(sar_status: str) -> bool:
    return sar_status.startswith("sar_elevated")


def resolve_overall_status(s2_status: str, sar_status: str) -> str:
    sar_hi = is_sar_elevated(sar_status)
    if s2_status == "spike" and sar_hi:
        return f"spike+{sar_status}"
    if s2_status == "spike":
        return "spike"
    if sar_hi:
        return sar_status
    if s2_status in {"cloud_masked", "low_water", "no_data"}:
        return f"{s2_status}+{sar_status}"
    return "ok"


def evaluate_galamsey_risk(
    rows: list[dict],
    site_name: str,
    s2_metrics: dict,
    effective_baseline: float,
    site_ndti_min: float,
) -> tuple[bool, str, float | None]:
    """Return (is_flagged, persistence_label, delta_vs_baseline)."""
    s2_status = s2_metrics.get("s2_status", "")
    ndti_raw = s2_metrics.get("ndti_median")
    if s2_status not in {"ok", "spike"} or ndti_raw in ("", None):
        return False, "unavailable", None

    ndti_val = float(ndti_raw)
    delta = round(ndti_val - float(effective_baseline), 4)
    is_flagged = (ndti_val >= site_ndti_min) and (delta >= GALAMSEY_DELTA_MIN)

    prev_high = False
    for r in reversed(rows):
        if (r.get("site_name") or "").strip() != site_name:
            continue
        if (r.get("s2_status") or "").strip() not in {"ok", "spike"}:
            continue
        prev_status = (r.get("status") or "").lower()
        prev_raw = (r.get("ndti_median") or "").strip()
        try:
            prev_val = float(prev_raw)
        except ValueError:
            prev_val = -999.0
        prev_high = ("galamsey_potential" in prev_status) or (prev_val >= site_ndti_min)
        break

    if not is_flagged:
        return False, "none", delta
    return True, ("persistent" if prev_high else "single_pass"), delta


def scene_already_logged(rows: list[dict], site_name: str, scene_id: str, sar_scene_id: str) -> bool:
    composite_key = f"{scene_id}||{sar_scene_id}"
    for r in rows:
        if (r.get("site_name") or "").strip() != site_name:
            continue
        existing_s2 = (r.get("scene_id") or "").strip()
        existing_s1 = (r.get("sar_scene_id") or "").strip()
        if existing_s2 == scene_id and (not existing_s1 or existing_s1 == sar_scene_id):
            return True
        if f"{existing_s2}||{existing_s1}" == composite_key:
            return True
    return False


def recent_alert_exists(rows: list[dict], site_name: str) -> bool:
    cutoff_dt = datetime.now(timezone.utc) - timedelta(days=COOLDOWN_DAYS)
    for r in rows:
        if (r.get("site_name") or "").strip() != site_name:
            continue
        if str(r.get("alert_sent", "")).strip().lower() != "true":
            continue
        raw_date = (r.get("scene_date") or "").strip()
        try:
            scene_dt = datetime.strptime(raw_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if scene_dt >= cutoff_dt:
            return True
    return False


def append_row(row: dict) -> None:
    ensure_csv()
    needs_leading_newline = False
    with CSV_PATH.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size > 0:
            f.seek(-1, os.SEEK_END)
            needs_leading_newline = f.read(1) != b"\n"

    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        if needs_leading_newline:
            f.write("\n")
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def send_alert(
    row: dict,
    baseline_source: str,
    area_delta_pct: str,
    galamsey_flag: bool,
    galamsey_persistence: str,
    ndti_delta: float | None,
) -> None:
    webhook = os.environ.get("ALERT_WEBHOOK_URL", ALERT_WEBHOOK_URL).strip()
    if not webhook:
        return

    delta_note = f" ({area_delta_pct} vs prior)" if area_delta_pct else ""
    ndti_delta_note = f", Δ{ndti_delta:+.4f}" if ndti_delta is not None else ""
    mining_line = ""
    if galamsey_flag:
        mining_line = (
            f"Screening: POTENTIAL GALAMSEY SEDIMENT ({galamsey_persistence}) — "
            f"high NDTI vs site baseline; verify against rainfall/ground reports.\n"
        )

    msg = (
        f"[RiverEye GH Prototype] {row['status']} at {row['site_name']} ({row['role']})\n"
        f"S2 ({row['scene_date']}): {row['s2_status']} | NDTI: {row.get('ndti_median') or 'N/A'} "
        f"(base {row.get('baseline_ndti')} [{baseline_source}]{ndti_delta_note}) | "
        f"Cloud: {row.get('cloud_pct')}% / AOI {row.get('aoi_cloud_pct')}%\n"
        f"S1 ({row['sar_date']}): {row['sar_status']} | VV: {row.get('sar_vv_db')} dB | "
        f"Water Area: {row.get('sar_water_area_ha')} ha{delta_note}\n"
        f"{mining_line}"
    )

    combined_status = str(row.get("status") or "").lower()
    sar_status = str(row.get("sar_status") or "").lower()
    if sar_status == "sar_elevated_bank_check":
        action = "Check site/polygon — elevated radar signal (likely bank/terrain bounce)."
    elif "cloud_masked" in combined_status and "sar_normal" in sar_status:
        action = "No action needed — optical blocked by clouds, but radar looks normal."
    elif "turbid" in combined_status or "alert" in combined_status or "spike" in combined_status or "galamsey" in combined_status:
        action = "Flag for human/ground verification."
    else:
        action = "No action needed."

    msg = f"{msg}Action: {action}"
    resp = requests.post(webhook, json={"content": msg, "text": msg}, timeout=15)
    resp.raise_for_status()


def main() -> None:
    init_ee()
    rows = read_rows()
    zones = get_aoi_zones()
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=LOOKBACK_DAYS)

    for site_name, cfg in zones.items():
        aoi = cfg["geometry"]
        role = cfg.get("role", "monitored")
        alerts_enabled = bool(cfg.get("alerts_enabled", True))
        effective_baseline, baseline_source = compute_effective_baseline(rows, site_name)

        s2_metrics = fetch_s2_metrics(aoi, effective_baseline, start_dt, end_dt)
        sar_metrics = fetch_sar_metrics(aoi, start_dt, end_dt)
        area_delta_pct = compute_sar_area_delta_pct(rows, site_name, sar_metrics.get("sar_water_area_ha"))

        is_duplicate = scene_already_logged(
            rows, site_name, s2_metrics["scene_id"], sar_metrics["sar_scene_id"]
        )
        if is_duplicate and not FORCE_ALERT:
            print(
                f"Skipped duplicate scene for {site_name}: {s2_metrics['scene_id']} / {sar_metrics['sar_scene_id']}",
                flush=True,
            )
            continue

        galamsey_flag, galamsey_persistence, ndti_delta = evaluate_galamsey_risk(
            rows,
            site_name,
            s2_metrics,
            effective_baseline,
            cfg["galamsey_ndti_min"],
        )

        status = resolve_overall_status(s2_metrics["s2_status"], sar_metrics["sar_status"])
        if galamsey_flag:
            status = f"{status}+galamsey_potential"

        row = {
            "site_name": site_name,
            "role": role,
            "alert_sent": False,
            **s2_metrics,
            **sar_metrics,
            "status": status,
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        has_anomaly = (
            row["s2_status"] == "spike"
            or is_sar_elevated(row["sar_status"])
            or galamsey_flag
        )
        should_alert = alerts_enabled and (
            FORCE_ALERT or (has_anomaly and not recent_alert_exists(rows, site_name))
        )
        if should_alert:
            send_alert(
                row,
                baseline_source,
                area_delta_pct,
                galamsey_flag,
                galamsey_persistence,
                ndti_delta,
            )
            row["alert_sent"] = True

        if not is_duplicate:
            append_row(row)
            rows.append(row)
        print(row, flush=True)


if __name__ == "__main__":
    main()