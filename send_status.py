import csv
from datetime import datetime, timezone
import os
from pathlib import Path

import requests

CSV_PATH = Path("logs/turbidity_checks.csv")
# Replace with your webhook or set ALERT_WEBHOOK_URL in your environment
WEBHOOK_URL = os.getenv(
    "ALERT_WEBHOOK_URL",
    "YOUR_DISCORD_WEBHOOK_URL_HERE",
)


def human_summary(row: dict) -> tuple[str, int]:
    """Return (plain-English + technical summary, embed color)."""
    status = (row.get("status") or "").lower()
    s2_status = (row.get("s2_status") or "").lower()
    sar_status = (row.get("sar_status") or "").lower()
    ndti = row.get("ndti_median", "")
    baseline = row.get("baseline_ndti", "")
    vv = row.get("sar_vv_db", "")
    area = row.get("sar_water_area_ha", "")
    cloud = row.get("aoi_cloud_pct", "")

    # Plain-English status headline + color
    if "sar_elevated" in sar_status or "spike" in status:
        color = 15158332  # Red
        verdict = "Elevated signal detected — review recommended."
    elif "cloud_masked" in s2_status or "low_water" in s2_status:
        color = 15105570  # Amber
        verdict = "Optical view limited; radar stayed active."
    else:
        color = 3066993  # Green
        verdict = "Conditions look normal on the latest pass."

    # Optical line
    if ndti not in ("", None):
        s2_line = (
            f"Water clarity looks measurable (`NDTI: {ndti}` vs baseline "
            f"`{baseline}`, cloud `{cloud}%`)."
        )
    else:
        s2_line = (
            f"Optical camera blocked (`{s2_status}`, cloud `{cloud}%`, "
            f"water pixels `{row.get('water_pixels', '0')}`)."
        )

    # Radar line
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
    latest = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            site = row.get("site_name")
            if site:
                latest[site] = row
    return list(latest.values())


def latest_logged_utc(rows: list[dict]) -> str | None:
    """Return the newest logged_at_utc value formatted cleanly, if present."""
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
    newest = max(timestamps)
    return newest.strftime("%Y-%m-%d %H:%M UTC")


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH}")
    if "YOUR_DISCORD_WEBHOOK_URL_HERE" in WEBHOOK_URL:
        raise ValueError(
            "Set ALERT_WEBHOOK_URL or paste your webhook URL in send_status.py"
        )

    rows = load_latest_per_site(CSV_PATH)
    if not rows:
        print("No rows found in CSV.")
        return

    fields = []
    embed_color = 3066993
    for row in rows:
        summary, color = human_summary(row)
        if color == 15158332:
            embed_color = 15158332
        elif color == 15105570 and embed_color != 15158332:
            embed_color = 15105570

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

    resp = requests.post(WEBHOOK_URL, json=payload, timeout=15)
    resp.raise_for_status()
    print(
        f"Sent status for {len(rows)} site(s) to Discord "
        f"(HTTP {resp.status_code})."
    )


if __name__ == "__main__":
    main()