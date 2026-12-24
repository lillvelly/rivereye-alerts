import csv
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ee
import requests
from dotenv import load_dotenv

load_dotenv()

EE_PROJECT_ID = os.environ["EE_PROJECT_ID"].strip()
ALERT_WEBHOOK_URL = os.environ.get("ALERT_WEBHOOK_URL", "").strip()

NDTI_BASELINE = float(os.environ.get("NDTI_BASELINE", "0.05"))
NDTI_SPIKE_DELTA = float(os.environ.get("NDTI_SPIKE_DELTA", "0.12"))
MAX_CLOUD_PCT = float(os.environ.get("MAX_CLOUD_PCT", "35"))
MAX_AOI_CLOUD_PCT = float(os.environ.get("MAX_AOI_CLOUD_PCT", "20"))
COOLDOWN_DAYS = int(os.environ.get("COOLDOWN_DAYS", "7"))
MIN_WATER_PIXELS = int(os.environ.get("MIN_WATER_PIXELS", "25"))
ROLLING_BASELINE_WINDOW = int(os.environ.get("ROLLING_BASELINE_WINDOW", "5"))
SAR_ALERT_DB = float(os.environ.get("SAR_ALERT_DB", "-11.5"))

CSV_PATH = Path(__file__).resolve().parent / "logs" / "turbidity_checks.csv"
CSV_FIELDS = [
    "site_name",
    "scene_id",
    "scene_date",
    "cloud_pct",
    "aoi_cloud_pct",
    "water_pixels",
    "sensor",
    "ndti_median",
    "baseline_ndti",
    "status",
    "alert_sent",
    "logged_at_utc",
]


def init_ee() -> None:
    if not EE_PROJECT_ID:
        raise ValueError("EE_PROJECT_ID is missing in .env")
    ee.Initialize(project=EE_PROJECT_ID)


def get_akim_oda_aoi() -> ee.Geometry:
    return ee.Geometry.Polygon([[
        [-0.982119, 5.950119],
        [-0.991886, 5.939825],
        [-0.998964, 5.945961],
        [-0.988556, 5.954014],
    ]])


def get_aoi_zones() -> dict[str, ee.Geometry]:
    dx, dy = 0.006, -0.006
    downstream_coords = [[
        [-0.982119 + dx, 5.950119 + dy],
        [-0.991886 + dx, 5.939825 + dy],
        [-0.998964 + dx, 5.945961 + dy],
        [-0.988556 + dx, 5.954014 + dy],
    ]]
    return {
        "akim_oda_plume": get_akim_oda_aoi(),
        "akim_oda_downstream": ee.Geometry.Polygon(downstream_coords),
    }

def cloud_shadow_mask(img: ee.Image) -> ee.Image:
    scl = img.select("SCL")
    # 0: no data, 1: saturated/defective, 3: cloud shadow,
    # 8/9: cloud med/high, 10: cirrus, 11: snow/ice
    bad = (
        scl.eq(0)
        .Or(scl.eq(1))
        .Or(scl.eq(3))
        .Or(scl.eq(8))
        .Or(scl.eq(9))
        .Or(scl.eq(10))
        .Or(scl.eq(11))
    )
    return bad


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


def compute_effective_baseline(rows: list[dict], site_name: str) -> float:
    vals: list[float] = []
    for r in reversed(rows):
        if (r.get("site_name") or "").strip() != site_name:
            continue
        if (r.get("status") or "").strip() not in {"ok", "spike"}:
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
        return NDTI_BASELINE

    vals.sort()
    mid = len(vals) // 2
    if len(vals) % 2 == 1:
        return round(vals[mid], 4)
    return round((vals[mid - 1] + vals[mid]) / 2.0, 4)


def fetch_sar_fallback(aoi: ee.Geometry, effective_baseline: float, start_dt: datetime, end_dt: datetime) -> dict:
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
            "status": "no_data",
            "sensor": "S1_GRD",
            "scene_id": f"s1_none_{end_dt.strftime('%Y-%m-%d')}",
            "scene_date": end_dt.strftime("%Y-%m-%d"),
            "cloud_pct": "",
            "aoi_cloud_pct": "",
            "water_pixels": 0,
            "ndti_median": "",
            "baseline_ndti": effective_baseline,
        }

    img = ee.Image(s1.first())
    scene_id = img.get("system:index").getInfo() or f"s1_{end_dt.strftime('%Y-%m-%d')}"
    ts_ms = img.get("system:time_start").getInfo()
    scene_date = (
        datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        if ts_ms is not None
        else end_dt.strftime("%Y-%m-%d")
    )

    vv_stats = (
        img.select("VV")
        .reduceRegion(
            reducer=ee.Reducer.median(),
            geometry=aoi,
            scale=10,
            maxPixels=1e6,
        )
        .getInfo()
        or {}
    )
    vv_db = vv_stats.get("VV")
    if vv_db is None:
        status = "no_data"
    elif float(vv_db) >= SAR_ALERT_DB:
        status = "sar_elevated"
    else:
        status = "sar_normal"

    return {
        "status": status,
        "sensor": "S1_GRD",
        "scene_id": f"S1_{scene_id}",
        "scene_date": scene_date,
        "cloud_pct": "",
        "aoi_cloud_pct": "",
        "water_pixels": 0,
        "ndti_median": round(float(vv_db), 4) if vv_db is not None else "",
        "baseline_ndti": effective_baseline,
    }


def fetch_latest_metrics(aoi: ee.Geometry, effective_baseline: float) -> dict:
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=20)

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
        return fetch_sar_fallback(aoi, effective_baseline, start_dt, end_dt)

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
        fallback = fetch_sar_fallback(aoi, effective_baseline, start_dt, end_dt)
        fallback["cloud_pct"] = cloud_pct
        fallback["aoi_cloud_pct"] = aoi_cloud_pct if aoi_cloud_pct is not None else ""
        fallback["scene_id"] = f"{scene_id}|cloudy_s2"
        return fallback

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
        fallback = fetch_sar_fallback(aoi, effective_baseline, start_dt, end_dt)
        fallback["cloud_pct"] = cloud_pct
        fallback["aoi_cloud_pct"] = aoi_cloud_pct if aoi_cloud_pct is not None else ""
        fallback["water_pixels"] = water_pixels
        fallback["scene_id"] = f"{scene_id}|low_water_s2"
        return fallback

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
        return fetch_sar_fallback(aoi, effective_baseline, start_dt, end_dt)

    ndti_val = float(ndti_median)
    is_spike = ndti_val >= (effective_baseline + NDTI_SPIKE_DELTA)
    return {
        "status": "spike" if is_spike else "ok",
        "sensor": "S2_SR",
        "scene_id": scene_id,
        "scene_date": scene_date,
        "cloud_pct": cloud_pct,
        "aoi_cloud_pct": aoi_cloud_pct if aoi_cloud_pct is not None else "",
        "water_pixels": water_pixels,
        "ndti_median": round(ndti_val, 4),
        "baseline_ndti": effective_baseline,
    }

import os

def force_alert_enabled() -> bool:
    return os.getenv("FORCE_ALERT", "").strip().lower() == "true"

def scene_already_logged(rows: list[dict], scene_id: str) -> bool:
    if force_alert_enabled():
        return False
    return any((r.get("scene_id") or "").strip() == scene_id for r in rows)


def recent_alert_exists(rows: list[dict], site_name: str) -> bool:
    if force_alert_enabled():
        return False
    cutoff = (datetime.now(timezone.utc) - timedelta(days=COOLDOWN_DAYS)).strftime("%Y-%m-%d")
    for r in rows:
        if (
            (r.get("site_name") or "").strip() == site_name
            and str(r.get("alert_sent", "")).strip().lower() == "true"
            and (r.get("scene_date") or "").strip() >= cutoff
        ):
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


def send_alert(row: dict) -> None:
    if not ALERT_WEBHOOK_URL:
        return
    msg = (
        f"[RiverEye GH Prototype] {row['status']} at {row['site_name']} ({row['sensor']})\n"
        f"Date: {row['scene_date']} | Scene Cloud: {row.get('cloud_pct')}% | AOI Cloud: {row.get('aoi_cloud_pct')}%\n"
        f"Value: {row.get('ndti_median')} (baseline {row.get('baseline_ndti')})\n"
        f"Action: Flag for human/ground verification."
    )
    resp = requests.post(ALERT_WEBHOOK_URL, json={"content": msg, "text": msg}, timeout=15)
    resp.raise_for_status()


def main() -> None:
    init_ee()
    rows = read_rows()
    zones = get_aoi_zones()

    for site_name, aoi in zones.items():
        effective_baseline = compute_effective_baseline(rows, site_name)
        metrics = fetch_latest_metrics(aoi, effective_baseline)

        if scene_already_logged(rows, metrics["scene_id"]):
            print(f"Skipped duplicate scene for {site_name}: {metrics['scene_id']}", flush=True)
            continue

        row = {
            "site_name": site_name,
            "alert_sent": False,
            **metrics,
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        if row["status"] in {"spike", "sar_elevated"} and not recent_alert_exists(rows, site_name):
            send_alert(row)
            row["alert_sent"] = True

        append_row(row)
        rows.append(row)
        print(row, flush=True)


if __name__ == "__main__":
    main()