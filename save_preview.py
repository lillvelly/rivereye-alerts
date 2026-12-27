import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ee
import requests

from check_turbidity import get_aoi_zones, init_ee, mask_s2_sr


def save_png(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save RGB and water-masked NDTI preview PNGs.")
    parser.add_argument("--site", default="akim_oda_plume", help="Site key from sites.json or defaults.")
    parser.add_argument("--out-dir", default="outputs", help="Output directory for preview PNGs.")
    parser.add_argument("--lookback-days", type=int, default=20, help="Lookback window in days.")
    parser.add_argument("--max-cloud-pct", type=float, default=35.0, help="Scene cloud filter.")
    args = parser.parse_args()

    init_ee()
    zones = get_aoi_zones()
    if args.site not in zones:
        raise ValueError(f"Unknown site '{args.site}'. Available: {', '.join(zones.keys())}")

    aoi = zones[args.site]["geometry"]
    region = aoi.buffer(800).bounds()

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=args.lookback_days)

    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(
            start_dt.strftime("%Y-%m-%d"),
            (end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
        )
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", args.max_cloud_pct))
        .sort("system:time_start", False)
    )
    if col.size().getInfo() == 0:
        print(f"No S2 scene under {args.max_cloud_pct}% cloud for {args.site}; skipping preview.", flush=True)
        return

    img = ee.Image(col.first())
    props = img.toDictionary(["PRODUCT_ID"]).getInfo() or {}
    scene_id = props.get("PRODUCT_ID") or img.id().getInfo()
    print(f"[{args.site}] Previewing scene: {scene_id}", flush=True)

    masked = mask_s2_sr(img)
    rgb_vis = img.visualize(bands=["B4", "B3", "B2"], min=0, max=3000)
    rgb_url = rgb_vis.getThumbURL({"region": region, "dimensions": 1024, "format": "png"})

    out_dir = Path(args.out_dir)
    rgb_path = out_dir / f"{args.site}_rgb.png"
    save_png(rgb_url, rgb_path)

    mndwi = masked.normalizedDifference(["B3", "B11"])
    ndwi = masked.normalizedDifference(["B3", "B8"])
    water_mask = mndwi.gt(0.0).Or(ndwi.gt(0.05))
    ndti_vis = (
        masked.normalizedDifference(["B4", "B3"])
        .updateMask(water_mask)
        .visualize(
            min=-0.05,
            max=0.45,
            palette=["08306b", "2171b5", "6baed6", "fee391", "fe9929", "cc4c02"],
        )
    )

    outline = (
        ee.Image()
        .byte()
        .paint(
            featureCollection=ee.FeatureCollection([ee.Feature(aoi)]),
            color=1,
            width=3,
        )
        .visualize(palette=["ffffff"])
    )

    composite = rgb_vis.blend(ndti_vis).blend(outline)
    ndti_url = composite.getThumbURL({"region": region, "dimensions": 1024, "format": "png"})
    ndti_path = out_dir / f"{args.site}_ndti.png"
    save_png(ndti_url, ndti_path)

    print(f"Saved {rgb_path} and {ndti_path}", flush=True)


if __name__ == "__main__":
    main()