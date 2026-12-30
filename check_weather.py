import json
import os
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

from map_pin import post_alert_with_multi_pin_map

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

SITES_CONFIG_PATH = BASE_DIR / "sites.json"

WATCH_DAY_MM_THRESHOLD = float(os.environ.get("WATCH_DAY_MM_THRESHOLD", "30.0"))
WATCH_3DAY_MM_THRESHOLD = float(os.environ.get("WATCH_3DAY_MM_THRESHOLD", "60.0"))
HEAVY_DAY_MM_THRESHOLD = float(os.environ.get("HEAVY_DAY_MM_THRESHOLD", "50.0"))
HEAVY_3DAY_MM_THRESHOLD = float(os.environ.get("HEAVY_3DAY_MM_THRESHOLD", "80.0"))
FORCE_WEATHER_ALERT = os.environ.get("FORCE_WEATHER_ALERT", "").strip().lower() in {"1", "true", "yes"}

COLOR_HEAVY_BLUE = 3447003
COLOR_WATCH_AMBER = 15105570


def default_centroids() -> dict[str, tuple[float, float]]:
    return {
        "lake_volta_akosombo": (6.379, 0.104),
        "akim_oda_plume": (5.948, -0.989),
        "akim_oda_downstream": (5.939, -0.997),
    }


def load_site_centroids() -> dict[str, tuple[float, float]]:
    if not SITES_CONFIG_PATH.exists():
        return default_centroids()

    raw = json.loads(SITES_CONFIG_PATH.read_text(encoding="utf-8"))
    centroids: dict[str, tuple[float, float]] = {}
    for name, cfg in raw.items():
        ring = cfg["coords"][0]
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        centroids[name] = (round(sum(lats) / len(lats), 4), round(sum(lons) / len(lons), 4))
    return centroids


def fetch_forecast(lat: float, lon: float) -> dict:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "precipitation_sum,precipitation_probability_max",
        "forecast_days": 3,
        "timezone": "GMT",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json().get("daily", {})


def classify_rainfall(max_day: float, total_3d: float) -> str:
    if max_day >= HEAVY_DAY_MM_THRESHOLD or total_3d >= HEAVY_3DAY_MM_THRESHOLD:
        return "heavy"
    if max_day >= WATCH_DAY_MM_THRESHOLD or total_3d >= WATCH_3DAY_MM_THRESHOLD:
        return "watch"
    return "normal"


def send_weather_alert(
    webhook_url: str,
    flagged_sites: list[dict],
    centroids: dict[str, tuple[float, float]],
) -> None:
    has_heavy = any(item["tier"] == "heavy" for item in flagged_sites)
    if has_heavy:
        title = "RiverEye — Heavy Rainfall Forecast Alert"
        color = COLOR_HEAVY_BLUE
        description = (
            f"Upcoming rainfall crossed **Heavy Alert** thresholds "
            f"(≥ `{HEAVY_DAY_MM_THRESHOLD}` mm/day or ≥ `{HEAVY_3DAY_MM_THRESHOLD}` mm / 3 days). "
            f"Expect elevated flood risk & runoff turbidity."
        )
    else:
        title = "RiverEye — Moderate Rainfall Watch"
        color = COLOR_WATCH_AMBER
        description = (
            f"Upcoming rainfall crossed **Moderate Watch** thresholds "
            f"(≥ `{WATCH_DAY_MM_THRESHOLD}` mm/day or ≥ `{WATCH_3DAY_MM_THRESHOLD}` mm / 3 days). "
            f"Early heads-up for possible runoff turbidity."
        )

    fields = []
    map_sites = []
    for item in flagged_sites:
        badge = "HEAVY ALERT" if item["tier"] == "heavy" else "WATCH"
        lines = [
            f"• `{d}`: **{p:.1f} mm** (prob `{prob}%`)"
            for d, p, prob in zip(item["dates"], item["precip_mm"], item["prob_pct"])
        ]
        lines.append(f"• 3-day total: **{item['total_3d']:.1f} mm**")
        fields.append({
            "name": f"[{badge}] {item['site_name']}  •  Max {item['max_day']:.1f} mm/day",
            "value": "\n".join(lines),
            "inline": False,
        })

        lat, lon = centroids[item["site_name"]]
        map_sites.append({
            "name": item["site_name"],
            "lat": lat,
            "lon": lon,
            "tier": item["tier"],
        })

    post_alert_with_multi_pin_map(
        webhook_url=webhook_url,
        title=title,
        description=description,
        fields=fields,
        sites=map_sites,
        color=color,
        timestamp=datetime.now(timezone.utc).isoformat(),
        footer_text="Source: Open-Meteo 3-day forecast • RiverEye",
    )


def main() -> None:
    webhook_url = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
    centroids = load_site_centroids()
    flagged = []

    for site_name, (lat, lon) in centroids.items():
        daily = fetch_forecast(lat, lon)
        dates = daily.get("time", [])
        precip_mm = [float(x or 0.0) for x in daily.get("precipitation_sum", [])]
        prob_pct = [int(x or 0) for x in daily.get("precipitation_probability_max", [])]

        max_day = max(precip_mm, default=0.0)
        total_3d = sum(precip_mm)
        tier = classify_rainfall(max_day, total_3d)
        print(f"{site_name} ({lat}, {lon}): max={max_day:.1f} mm/day, 3d={total_3d:.1f} mm [{tier}]")

        if tier != "normal" or FORCE_WEATHER_ALERT:
            flagged.append({
                "site_name": site_name,
                "tier": tier if tier != "normal" else "watch",
                "dates": dates,
                "precip_mm": precip_mm,
                "prob_pct": prob_pct,
                "max_day": max_day,
                "total_3d": total_3d,
            })

    if flagged and webhook_url:
        send_weather_alert(webhook_url, flagged, centroids)
        print(f"Sent weather alert for {len(flagged)} site(s).")
    elif flagged:
        print("Threshold crossed, but ALERT_WEBHOOK_URL is not set.")
    else:
        print("No rainfall watch or heavy alert triggered.")


if __name__ == "__main__":
    main()