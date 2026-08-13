import logging
from pathlib import Path

import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
import rasterio.features
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    data_dir = Path("data/")
    tree_inventory_path = data_dir / "tree_points.gpkg"
    # tree_segment_path = data_dir / "akron_tree_segmentation.gdb"
    tree_segment_path = data_dir / "akron23_p_prediction.gpkg"
    imagery = data_dir / "Akron_23.tif"

    tree_inventory_points = gpd.read_file(tree_inventory_path)
    tree_segment_polygons = gpd.read_file(tree_segment_path)

    valid_conditions = ["Excellent", "Good", "Fair", "Poor", "Critical", "Dead"]
    ndvi_threshold = 30  # for healthy_ratio (NDVI scaled 0-100)
    inventory_year = 2023

    # 1. Filter tree points
    # tree_points = clean_tree_points(tree_inventory_points, valid_conditions, inventory_year)

    # # # 2. Inner Join
    # tree_polygons = match_tree_inventory_to_segments(tree_points, tree_segment_polygons)
    # tree_polygons.to_file(data_dir / "tree_polygons.gpkg", driver="GPKG")

    tree_polygons = gpd.read_file(data_dir / "tree_polygons.gpkg")
    # 3. Compute vegetation indices
    tree_polygons = compute_vi_for_trees(tree_polygons, imagery, ndvi_threshold)

    # 4. Map health conditions to numeric
    cond_stress_map = {"Dead":1, "Critical":1, "Poor":1, "Fair":1, "Good":0, "Excellent": 0}
    tree_polygons['stress'] = tree_polygons["Cond"].map(cond_stress_map)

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
        tree_points = tree_points[tree_points['inspect_dt'].dt.year >= inventory_year]
        logger.info(f"Filtered to {len(tree_points)} trees of year {inventory_year}.")
    else:
        logger.info(f"Tree points with valid condition: {len(tree_points)}")

    return tree_points

def match_tree_inventory_to_segments(tree_points, tree_polygons, buffer_dist=1.0):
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

    Returns
    -------
    gpd.GeoDataFrame
        A copy of tree_polygons with columns 'Cond' merged.
    """
    # Ensure same CRS
    if tree_points.crs != tree_polygons.crs:
        tree_points = tree_points.to_crs(tree_polygons.crs)

    tree_polygons["centroid"] = tree_polygons.geometry.centroid

    joined = gpd.sjoin(
        tree_points,
        tree_polygons[["geometry", "centroid"]],
        how="inner",
        predicate="dwithin",
        distance=buffer_dist
    ).reset_index()

    # joined index = point index
    # index_right = polygon index

    joined["dist"] = joined.geometry.distance(joined["centroid"])

    joined = joined.sort_values("dist").drop_duplicates(subset="index")
    joined = joined.sort_values("dist").drop_duplicates(subset="index_right")
    joined = joined.drop_duplicates(subset="index_right")

    result = tree_polygons.loc[joined["index_right"]].copy()
    result = result.join(
        joined.set_index(joined["index_right"])[["inspect_dt", "Cond", "CondLvs"]]
        )

    result = result.drop(columns=["centroid"])

    return result


def compute_vi_for_trees(tree_polygons, imagery, ndvi_threshold=30, chunk_size=1024):
    """
    Compute vegetation indices (NDVI, GNDVI, EVI, VARI, SAVI) and healthy_ratio for tree crown polygons. 
    Memory-efficient with chunked processing.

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

    if "tree_id" not in tree_polygons.columns:
        tree_polygons = tree_polygons.reset_index(drop=True)
        tree_polygons["tree_id"] = tree_polygons.index + 1
    
    # Initialize accumulators
    n_trees = len(tree_polygons)
    vi_sums = {
        'NDVI': np.zeros(n_trees + 1),
        'GNDVI': np.zeros(n_trees + 1),
        'EVI': np.zeros(n_trees + 1),
        'VARI': np.zeros(n_trees + 1),
        'SAVI': np.zeros(n_trees + 1)
    }
    healthy_counts = np.zeros(n_trees + 1)
    total_counts = np.zeros(n_trees + 1)
    
    with rasterio.open(imagery) as src:
        transform = src.transform
        dtype = src.dtypes[0]
        scale = 255.0 if dtype.startswith("uint8") else 1.0
        
        if dtype.startswith("uint8"):
            logger.info("Rescaling uint8 raster (0–255) to 0–1.")

        # Process in chunks
        for ji, window in tqdm(src.block_windows(1), desc="Computing vi by chunk", unit="chunk"):
            # Read chunk
            band_chunk = src.read(window=window).astype(float)
            if scale != 1.0:
                band_chunk /= scale
            
            R, G, B, NIR = band_chunk
            
            # Rasterize polygons for this chunk
            chunk_transform = rasterio.windows.transform(window, transform)
            shapes = zip(tree_polygons.geometry, tree_polygons["tree_id"])
            tree_raster_chunk = rasterio.features.rasterize(
                shapes=shapes,
                out_shape=(window.height, window.width),
                transform=chunk_transform,
                fill=0,
                all_touched=True,
                dtype=np.int32
            )

            # Compute VIs for chunk
            NDVI = 100 * (NIR - R) / (NIR + R + 1e-10)
            GNDVI = 100 * (NIR - G) / (NIR + G + 1e-10)
            EVI = 100 * np.clip(2.5 * (NIR - R) / (NIR + 6*R - 7.5*B + 1e-6), -1, 1)
            VARI = 100 * np.clip((G - R) / (G + R - B + 1e-6), -1, 1)
            SAVI = 100 * 1.5 * (NIR - R) / (NIR + R + 0.5 + 1e-10)
            healthy_mask = NDVI >= ndvi_threshold

            # Accumulate statistics
            tree_flat = tree_raster_chunk.flatten()
            mask = tree_flat > 0

            for vi_name, vi_data in [('NDVI', NDVI), ('GNDVI', GNDVI), 
                                      ('EVI', EVI), ('VARI', VARI), ('SAVI', SAVI)]:
                vi_flat = vi_data.flatten()
                valid = mask & ~np.isnan(vi_flat)
                vi_sums[vi_name] += np.bincount(tree_flat[valid], vi_flat[valid], 
                                                 minlength=n_trees+1)
            
            # Count healthy pixels and total pixels
            healthy_flat = healthy_mask.flatten()
            valid = mask & ~np.isnan(healthy_flat)
            healthy_counts += np.bincount(tree_flat[valid], healthy_flat[valid].astype(int), 
                                          minlength=n_trees+1)
            total_counts += np.bincount(tree_flat[valid], minlength=n_trees+1)

            # Clean up chunk data
            del band_chunk, R, G, B, NIR, NDVI, GNDVI, EVI, VARI, SAVI
            del tree_raster_chunk, healthy_mask

    # Compute final means and ratios
    tree_polygons = tree_polygons.copy()
    for vi_name in vi_sums.keys():
        tree_polygons[vi_name] = (vi_sums[vi_name] / np.maximum(total_counts, 1))[1:]
    tree_polygons["healthy_ratio"] = (100 * healthy_counts / np.maximum(total_counts, 1))[1:]
    
    return tree_polygons


if __name__=="__main__":
    main()
