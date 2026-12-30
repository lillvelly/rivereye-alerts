import io
import json
import math
from typing import Iterable

import requests
from PIL import Image, ImageDraw, ImageFont

TILE_URL = "https://a.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png"
HEADERS = {"User-Agent": "RiverEye-GH/1.0 (contact@rivereye.local)"}

TIER_COLORS = {
    "heavy": (220, 38, 38),      # Red
    "watch": (217, 119, 6),      # Amber
    "normal": (37, 99, 235),     # Blue
    "reference": (15, 118, 110), # Teal
}


def _latlon_to_world_px(lat: float, lon: float, zoom: int, tile_size: int = 256) -> tuple[float, float]:
    lat_rad = math.radians(max(min(lat, 85.05112878), -85.05112878))
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n * tile_size
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * tile_size
    return x, y


def _choose_zoom(points: list[tuple[float, float]], width: int, height: int, pad_px: int = 90) -> int:
    if len(points) <= 1:
        return 12

    for zoom in range(14, 4, -1):
        coords = [_latlon_to_world_px(lat, lon, zoom) for lat, lon in points]
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)
        if span_x <= max(1, width - pad_px * 2) and span_y <= max(1, height - pad_px * 2):
            return zoom
    return 6


def _draw_pin(draw: ImageDraw.ImageDraw, x: float, y: float, color: tuple[int, int, int], label: str | None = None) -> None:
    r = 13
    draw.polygon([(x - 8, y + 3), (x + 8, y + 3), (x, y + 27)], fill=color)
    draw.ellipse((x - r, y - r, x + r, y - r), fill=color)
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=(255, 255, 255), width=3)
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 255, 255))

    if label:
        font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        bx = x + r + 6
        by = y - th / 2 - 2
        draw.rounded_rectangle((bx - 4, by - 2, bx + tw + 6, by + th + 3), radius=4, fill=(17, 24, 39))
        draw.text((bx + 1, by), label, fill=(255, 255, 255), font=font)


def render_multi_pin_map_png(
    sites: Iterable[dict],
    width: int = 800,
    height: int = 440,
) -> bytes:
    """
    sites items: {"name": str, "lat": float, "lon": float, "tier": str (optional)}
    """
    site_list = list(sites)
    if not site_list:
        raise ValueError("At least one site is required to render a map.")

    tile_size = 256
    latlons = [(float(s["lat"]), float(s["lon"])) for s in site_list]
    zoom = _choose_zoom(latlons, width, height)

    world_pts = [_latlon_to_world_px(lat, lon, zoom, tile_size) for lat, lon in latlons]
    center_x = (min(p[0] for p in world_pts) + max(p[0] for p in world_pts)) / 2.0
    center_y = (min(p[1] for p in world_pts) + max(p[1] for p in world_pts)) / 2.0

    left_world = center_x - width / 2.0
    top_world = center_y - height / 2.0
    right_world = left_world + width
    bottom_world = top_world + height

    min_tx = math.floor(left_world / tile_size)
    max_tx = math.floor(right_world / tile_size)
    min_ty = math.floor(top_world / tile_size)
    max_ty = math.floor(bottom_world / tile_size)

    grid_w = (max_tx - min_tx + 1) * tile_size
    grid_h = (max_ty - min_ty + 1) * tile_size
    canvas = Image.new("RGB", (grid_w, grid_h), (229, 233, 236))

    for tx in range(min_tx, max_tx + 1):
        for ty in range(min_ty, max_ty + 1):
            url = TILE_URL.format(z=zoom, x=tx, y=ty)
            try:
                resp = requests.get(url, headers=HEADERS, timeout=15)
                if resp.ok:
                    tile = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    canvas.paste(tile, ((tx - min_tx) * tile_size, (ty - min_ty) * tile_size))
            except requests.RequestException:
                pass

    crop_left = int(left_world - min_tx * tile_size)
    crop_top = int(top_world - min_ty * tile_size)
    cropped = canvas.crop((crop_left, crop_top, crop_left + width, crop_top + height))

    draw = ImageDraw.Draw(cropped)
    for idx, (site, (wx, wy)) in enumerate(zip(site_list, world_pts), start=1):
        px = wx - left_world
        py = wy - top_world
        tier = (site.get("tier") or "normal").lower()
        color = TIER_COLORS.get(tier, TIER_COLORS["normal"])
        short_name = site["name"].replace("_", " ")
        _draw_pin(draw, px, py, color=color, label=f"{idx}. {short_name}")

    out = io.BytesIO()
    cropped.save(out, format="PNG", optimize=True)
    return out.getvalue()


def multi_site_map_links(sites: Iterable[dict]) -> str:
    parts = []
    for idx, s in enumerate(sites, start=1):
        lat, lon = s["lat"], s["lon"]
        osm = f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=13/{lat}/{lon}"
        parts.append(f"`{idx}.` [{s['name']}]({osm})")
    return " • ".join(parts)


def post_alert_with_multi_pin_map(
    webhook_url: str,
    title: str,
    description: str,
    fields: list[dict],
    sites: list[dict],
    color: int = 3447003,
    timestamp: str | None = None,
    footer_text: str | None = None,
) -> None:
    png_bytes = render_multi_pin_map_png(sites)

    all_fields = list(fields) + [
        {"name": "Map Pins", "value": multi_site_map_links(sites), "inline": False}
    ]

    embed: dict = {
        "title": title,
        "description": description,
        "color": color,
        "fields": all_fields,
        "image": {"url": "attachment://river_map.png"},
    }
    if timestamp:
        embed["timestamp"] = timestamp
    if footer_text:
        embed["footer"] = {"text": footer_text}

    payload = {"embeds": [embed]}

    resp = requests.post(
        webhook_url,
        data={"payload_json": json.dumps(payload)},
        files={"file": ("river_map.png", png_bytes, "image/png")},
        timeout=25,
    )
    resp.raise_for_status()