import logging
from pathlib import Path

import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
import rasterio.features
from shapely.ops import nearest_points
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    data_dir = Path("data/")
    tree_inventory_path = data_dir / "street_tree.shp"
    tree_segment_path = data_dir / "crowns_out_flexi_40_30.gpkg"
    imagery = data_dir / "UpperArlington.tif"

    tree_inventory_points = gpd.read_file(tree_inventory_path)
    tree_segment_polygons = gpd.read_file(tree_segment_path)

    valid_conditions = ["Good", "Fair", "Poor", "Critical", "Dead"]
    ndvi_threshold = 30  # for healthy_ratio (NDVI scaled 0-100)
    inventory_year = 2025

    # 1. Filter tree points
    tree_points = clean_tree_points(tree_inventory_points, valid_conditions, inventory_year)

    # 2. Inner Join
    tree_polygons = match_tree_inventory_to_segments(tree_points, tree_segment_polygons, strict=True)

    # 3. Compute vegetation indices
    tree_polygons = compute_vi_for_trees(tree_polygons, imagery, ndvi_threshold)

    # 4. Map health conditions to numeric
    cond_stress_map = {"Dead":1, "Critical":1, "Poor":1, "Fair":0, "Good":0}
    tree_polygons['stress'] = tree_polygons['Cond'].map(cond_stress_map)

    # 5. Export
    output_dir = Path("outputs_logistic")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "tree_polygons.gpkg"
    tree_polygons.to_file(output_path, driver="GPKG")
    logger.info(f"Exported tree polygons to {output_path}")


def clean_tree_points(tree_points, valid_conditions, inventory_year=None):
    tree_points = tree_points[tree_points['Cond'].isin(valid_conditions)].copy()

    if inventory_year:
        tree_points['inspect_dt'] = pd.to_datetime(tree_points['inspect_dt'])
        tree_points = tree_points[tree_points['inspect_dt'].dt.year == inventory_year]
        logger.info(f"Filtered to {len(tree_points)} trees of year {inventory_year}.")
    else:
        logger.info(f"Tree points with valid condition: {len(tree_points)}")

    return tree_points

def match_tree_inventory_to_segments(tree_points, tree_polygons, buffer_dist=1.0, strict=True):
    """
    Match tree inventory points to tree crown polygons based on spatial relationship and proximity.

    Parameters
    ----------
    tree_points : gpd.GeoDataFrame
        Tree inventory points with 'Cond' column.
    tree_polygons : gpd.GeoDataFrame
        Tree crown polygons to be matched.
    buffer_dist : float
        Distance (in CRS units) used to consider "close" matches when no point is strictly inside.
    strict : bool, default=True
        - If True: only keeps 1-to-1 clean matches (exactly one point per polygon).
        - If False: tries to find the closest point when multiple candidates exist.

    Returns
    -------
    gpd.GeoDataFrame
        A copy of tree_polygons with columns 'Cond' merged.
    """
    # Ensure same CRS
    if tree_points.crs != tree_polygons.crs:
        tree_points = tree_points.to_crs(tree_polygons.crs)

    polygons = tree_polygons.copy()
    polygons["centroid"] = polygons.geometry.centroid

    results = []

    for idx, row in tqdm(polygons.iterrows(), total=len(polygons)):
        poly = row.geometry
        centroid = row.centroid

        # Step 1: find candidate points inside or near the polygon
        candidates = tree_points[
            tree_points.geometry.within(poly.buffer(buffer_dist))
        ]

        if len(candidates) == 1:
            # Case 1: Exactly one match
            results.append((idx, candidates.iloc[0]["Cond"]))
        elif len(candidates) > 1 and not strict:
            # Case 2: Multiple matches - choose the closest to polygon centroid
            candidates["dist_to_centroid"] = candidates.geometry.distance(centroid)
            chosen = candidates.sort_values("dist_to_centroid").iloc[0]
            results.append((idx, chosen["Cond"]))
        elif len(candidates) == 0 and not strict:
            # Case 3: No points inside but maybe near multiple polygons -> find nearest point
            nearest_geom = nearest_points(centroid, tree_points.unary_union)[1]
            nearest_point = tree_points[tree_points.geometry == nearest_geom].iloc[0]
            results.append((idx, nearest_point["Cond"]))
        else:
            continue

    # Merge results back
    result_df = pd.DataFrame(results, columns=["index", "Cond"]).set_index("index")
    polygons = polygons.loc[result_df.index].join(result_df)

    # Drop helper column
    polygons = polygons.drop(columns=["centroid"])

    return polygons


def compute_vi_for_trees(tree_polygons, imagery, ndvi_threshold=30):
    """
    Compute vegetation indices (NDVI, GNDVI, EVI, VARI, SAVI) and healthy_ratio for tree crown polygons.

    Parameters
    ----------
    tree_polygons : gpd.GeoDataFrame
        Tree crown polygons, must have a valid geometry column.
    imagery : str
        Path to 4-band (R,G,B,NIR) raster imagery.
    ndvi_threshold : float, default=30
        NDVI threshold (0–100 scale) used to define 'healthy' pixels.

    Returns
    -------
    gpd.GeoDataFrame
        Input GeoDataFrame with new columns for NDVI, GNDVI, EVI, VARI, SAVI, and healthy_ratio.
    """
    
    # Ensure unique tree_id exists
    if "tree_id" not in tree_polygons.columns:
        tree_polygons = tree_polygons.reset_index(drop=True)
        tree_polygons["tree_id"] = tree_polygons.index + 1
    
    with rasterio.open(imagery) as src:
        band_data = src.read().astype(float)
        dtype = src.dtypes[0]
        if dtype.startswith("uint8"):
            logger.info("Rescaling uint8 raster (0–255) to 0–1.")
            band_data /= 255.0 

        NIR, R, G, B = band_data
        transform = src.transform
        out_shape = src.shape            

        # Rasterize polygons
        shapes = zip(tree_polygons.geometry, tree_polygons["tree_id"])
        tree_raster = rasterio.features.rasterize(
            shapes=shapes,
            out_shape=out_shape,
            transform=transform,
            fill=0,
            all_touched=True,
            dtype=np.int32
        )

        # Compute VIs
        NDVI = 100 * (NIR - R) / (NIR + R)
        GNDVI = 100 * (NIR - G) / (NIR + G)
        EVI = 100 * np.clip(2.5 * (NIR - R) / (NIR + 6*R - 7.5*B + 1e-6), -1, 1)
        VARI = 100 * np.clip((G - R) / (G + R - B + 1e-6), -1, 1)
        SAVI = 100 * 1.5 * (NIR - R) / (NIR + R + 0.5)
        healthy_mask = NDVI >= ndvi_threshold

        tree_raster_flat = tree_raster.flatten()

        def mean_by_id(values):
            values_flat = values.flatten()
            mask = (tree_raster_flat > 0) & ~np.isnan(values_flat)
            sum_per_id = np.bincount(tree_raster_flat[mask], values_flat[mask], minlength=len(tree_polygons)+1)
            count_per_id = np.bincount(tree_raster_flat[mask], minlength=len(tree_polygons)+1)
            return sum_per_id / np.maximum(count_per_id, 1)

        def ratio_by_id(bool_mask):
            values_flat = bool_mask.flatten()
            mask = (tree_raster_flat > 0) & ~np.isnan(values_flat)
            true_counts = np.bincount(tree_raster_flat[mask], values_flat[mask].astype(int), minlength=len(tree_polygons)+1)
            total_counts = np.bincount(tree_raster_flat[mask], minlength=len(tree_polygons)+1)
            return 100 * true_counts / np.maximum(total_counts, 1)

        # Aggregate means back to polygons
        tree_polygons = tree_polygons.copy()
        tree_polygons["NDVI"] = mean_by_id(NDVI)[1:]
        tree_polygons["GNDVI"] = mean_by_id(GNDVI)[1:]
        tree_polygons["EVI"] = mean_by_id(EVI)[1:]
        tree_polygons["VARI"] = mean_by_id(VARI)[1:]
        tree_polygons["SAVI"] = mean_by_id(SAVI)[1:]
        tree_polygons["healthy_ratio"] = ratio_by_id(healthy_mask)[1:]

    return tree_polygons


if __name__=="__main__":
    main()
