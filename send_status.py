import csv
from datetime import datetime, timezone
import os
from pathlib import Path

from dotenv import load_dotenv
import requests

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "logs" / "turbidity_checks.csv"

load_dotenv(BASE_DIR / ".env", override=True)

COLOR_RED = 15158332
COLOR_AMBER = 15105570
COLOR_GREEN = 3066993


def human_summary(row: dict) -> tuple[str, int]:
    """Return (plain-English + technical summary, embed color)."""
    status = (row.get("status") or "").lower()
    s2_status = (row.get("s2_status") or "").lower()
    sar_status = (row.get("sar_status") or "").lower()
    ndti = (row.get("ndti_median") or "").strip()
    baseline = (row.get("baseline_ndti") or "").strip()
    vv = (row.get("sar_vv_db") or "").strip()
    area = (row.get("sar_water_area_ha") or "").strip()
    cloud = (row.get("aoi_cloud_pct") or "").strip()
    pixels = (row.get("water_pixels") or "0").strip()

    try:
        area_val = float(area)
    except ValueError:
        area_val = 0.0

    is_bank_bounce = "sar_elevated" in sar_status and area_val <= 0.1

    if "galamsey_potential" in status:
        color = COLOR_RED
        verdict = (
            "Potential galamsey sediment signature — high NDTI vs baseline; "
            "verify against rainfall/upstream activity."
        )
    elif "spike" in status or ("sar_elevated" in sar_status and not is_bank_bounce):
        color = COLOR_RED
        verdict = "Elevated signal detected — review recommended."
    elif is_bank_bounce:
        color = COLOR_AMBER
        verdict = "Elevated radar signal — likely bank/terrain bounce; verify."
    elif "cloud_masked" in s2_status or "low_water" in s2_status:
        color = COLOR_AMBER
        verdict = "Optical view limited; radar stayed active."
    else:
        color = COLOR_GREEN
        verdict = "Conditions look normal on the latest pass."

    if ndti:
        s2_line = (
            f"Water clarity looks measurable (`NDTI: {ndti}` vs baseline "
            f"`{baseline}`, cloud `{cloud}%`)."
        )
    else:
        s2_line = (
            f"Optical camera blocked (`{s2_status}`, cloud `{cloud}%`, "
            f"water pixels `{pixels}`)."
        )

    sar_line = (
        f"Radar active (`SAR: {sar_status}`, `VV: {vv} dB`, "
        f"water area `{area} ha`)."
    )

    text = (
        f"**{verdict}**\n"
        f"• **Optical (S2):** {s2_line}\n"
        f"• **Radar (S1):** {sar_line}"
    )
    return text, color


def load_latest_per_site(csv_path: Path) -> list[dict]:
    latest: dict[str, dict] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            site = (row.get("site_name") or "").strip()
            if site:
                latest[site] = row
    return list(latest.values())


def latest_logged_utc(rows: list[dict]) -> str | None:
    timestamps = []
    for row in rows:
        raw = (row.get("logged_at_utc") or "").strip()
        if not raw:
            continue
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            timestamps.append(dt.astimezone(timezone.utc))
        except ValueError:
            continue
    if not timestamps:
        return None
    return max(timestamps).strftime("%Y-%m-%d %H:%M UTC")


def main() -> None:
    webhook_url = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH}")
    if not webhook_url:
        raise ValueError("Set ALERT_WEBHOOK_URL in your environment or .env")

    rows = load_latest_per_site(CSV_PATH)
    if not rows:
        print("No rows found in CSV.")
        return

    fields = []
    embed_color = COLOR_GREEN
    for row in rows:
        summary, color = human_summary(row)
        if color == COLOR_RED:
            embed_color = COLOR_RED
        elif color == COLOR_AMBER and embed_color != COLOR_RED:
            embed_color = COLOR_AMBER

        fields.append({
            "name": (
                f"{row['site_name']}  •  "
                f"S2: {row.get('scene_date', 'n/a')} | "
                f"S1: {row.get('sar_date', 'n/a')}"
            ),
            "value": summary,
            "inline": False,
        })

    logged_label = latest_logged_utc(rows)
    now_iso = datetime.now(timezone.utc).isoformat()
    description = (
        "Most recent dual-stream Sentinel-2 (optical) & Sentinel-1 (radar) "
        "status from `logs/turbidity_checks.csv`."
    )
    if logged_label:
        description += f"\n**Last logged check:** {logged_label}"

    payload = {
        "embeds": [{
            "title": "RiverEye — Latest Satellite Coverage",
            "color": embed_color,
            "description": description,
            "fields": fields,
            "timestamp": now_iso,
            "footer": {"text": "On-demand status snapshot • RiverEye"},
        }]
    }

    resp = requests.post(webhook_url, json=payload, timeout=15)
    resp.raise_for_status()
    print(f"Sent status for {len(rows)} site(s) to Discord (HTTP {resp.status_code}).")


if __name__ == "__main__":
    main()