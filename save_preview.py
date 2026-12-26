from datetime import datetime, timedelta, timezone
from pathlib import Path

import ee
import requests

from check_turbidity import get_akim_oda_aoi, init_ee, mask_s2_sr


def save_png(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)


def main() -> None:
    init_ee()
    aoi = get_akim_oda_aoi()
    region = aoi.buffer(800).bounds()

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=20)

    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(
            start_dt.strftime("%Y-%m-%d"),
            (end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
        )
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 35))
        .sort("system:time_start", False)
    )
    if col.size().getInfo() == 0:
        print("No S2 scene under 35% cloud in lookback window; skipping preview.", flush=True)
        return

    img = ee.Image(col.first())
    props = img.toDictionary(["PRODUCT_ID"]).getInfo() or {}
    scene_id = props.get("PRODUCT_ID") or img.id().getInfo()
    print(f"Previewing scene: {scene_id}", flush=True)

    # Raw diagnostics inside AOI (before SR/cloud/water masking)
    raw_ndwi = img.normalizedDifference(["B3", "B8"])
    raw_ndti = img.normalizedDifference(["B4", "B3"])
    reducer = ee.Reducer.minMax().combine(ee.Reducer.median(), "", True)
    print(
        "Raw NDWI min/med/max:",
        raw_ndwi.reduceRegion(reducer=reducer, geometry=aoi, scale=10, maxPixels=1e6).getInfo(),
        flush=True,
    )
    print(
        "Raw NDTI min/med/max:",
        raw_ndti.reduceRegion(reducer=reducer, geometry=aoi, scale=10, maxPixels=1e6).getInfo(),
        flush=True,
    )

    # Check how many pixels inside AOI survive strict SCL == 6
    scl_water_pixels = (
        img.select("SCL")
        .eq(6)
        .selfMask()
        .reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=aoi,
            scale=10,
            maxPixels=1e6,
        )
        .getInfo()
        or {}
    )
    print("SCL == 6 pixel count in AOI:", scl_water_pixels.get("SCL", 0), flush=True)

    masked = mask_s2_sr(img)

    # RGB base from unmasked scene so surrounding terrain stays visible
    rgb_vis = img.visualize(bands=["B4", "B3", "B2"], min=0, max=3000)
    rgb_url = rgb_vis.getThumbURL({
        "region": region,
        "dimensions": 1024,
        "format": "png",
    })
    save_png(rgb_url, Path("outputs/akim_oda_rgb.png"))

    # Water-masked NDTI blended over RGB (aligned with check_turbidity.py)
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
    ndti_url = composite.getThumbURL({
        "region": region,
        "dimensions": 1024,
        "format": "png",
    })
    save_png(ndti_url, Path("outputs/akim_oda_ndti.png"))
    print("Saved outputs/akim_oda_rgb.png and outputs/akim_oda_ndti.png", flush=True)


if __name__ == "__main__":
    main()