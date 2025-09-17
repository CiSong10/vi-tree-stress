"""
This script links remote sensing-derived vegetation indices (VIs) to tree inventory points.
"""

import logging
from pathlib import Path

import pandas as pd
import geopandas as gpd
import rasterio
import rasterio.features
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    data_dir = Path("data/")
    tree_shp = data_dir / "street_tree.shp"
    canopy_mask = data_dir / "Canopy_Mask.tif"
    imagery = data_dir / "Imagery_Canopy.tif"  # multi-band raster: R,G,B,NIR

    buffer_distance = 9  # 30 ft buffer in meters
    valid_conditions = ["Good", "Fair", "Poor", "Critical", "Dead"]
    canopy_threshold = 0.3  # >=30% canopy fraction
    ndvi_threshold = 30  # for healthy_ratio (NDVI scaled 0-100)
    inventory_year = 2025

    # 1. Filter tree points by canopy fraction
    tree_points = get_tree_points(tree_shp, canopy_mask, 
                                  valid_conditions, buffer_distance, 
                                  canopy_threshold, inventory_year)

    # 2. Compute vegetation indices
    tree_points = compute_vi_for_trees(tree_points, imagery, canopy_mask, ndvi_threshold)

    # 3. Map health conditions to numeric
    cond_stress_map = {"Dead":1, "Critical":1, "Poor":1, "Fair":0, "Good":0}
    tree_points['stress'] = tree_points['Cond'].map(cond_stress_map)

    # 4. Convert buffers back to points
    tree_points["geometry"] = tree_points.geometry.centroid

    # 5. Export
    output_dir = Path("outputs_model")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "tree_points_with_VIs.gpkg"
    tree_points.to_file(output_path, driver="GPKG")
    logger.info(f"Exported tree points with VIs to {output_path}")


def get_tree_points(tree_shp, canopy_mask, valid_conditions, 
                    buffer_distance=6, canopy_threshold=0.3, inventory_year=None):
    """
    Filter tree points by condition, inventory year, and canopy fraction.
    Returns a GeoDataFrame with buffered geometries (in raster CRS).
    """
    tree_points = gpd.read_file(tree_shp)
    tree_points = tree_points[tree_points['Cond'].isin(valid_conditions)].copy()

    if inventory_year:
        tree_points['inspect_dt'] = pd.to_datetime(tree_points['inspect_dt'])
        tree_points = tree_points[tree_points['inspect_dt'].dt.year == inventory_year]
        logger.info(f"Filtered to {len(tree_points)} trees of year {inventory_year}.")
    else:
        logger.info(f"Tree points with valid condition: {len(tree_points)}")

    with rasterio.open(canopy_mask) as src:
        raster_crs = src.crs
        transform = src.transform
        out_shape = src.shape
        canopy_data = src.read(1)

    # Reproject, buffer trees and assign IDs
    tree_points = tree_points.to_crs(raster_crs)
    tree_points['geometry'] = tree_points.geometry.buffer(buffer_distance)
    tree_points = tree_points.reset_index(drop=True)
    tree_points['tree_id'] = tree_points.index + 1  # ID starts at 1

    shapes = zip(tree_points.geometry, tree_points["tree_id"])
    tree_raster = rasterio.features.rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=transform,
        all_touched=True,
        dtype=np.int32
    )

    # Compute canopy fraction
    mask_buffers = tree_raster > 0  

    pixel_counts = np.bincount(tree_raster[mask_buffers], minlength=len(tree_points) + 1)
    canopy_counts = np.bincount(tree_raster[mask_buffers & (canopy_data == 1)], minlength=len(tree_points) + 1)

    with np.errstate(divide='ignore', invalid='ignore'): # Avoid division by zero
        canopy_fraction = canopy_counts / pixel_counts

    # 5. Filter tree_points
    valid_ids = np.flatnonzero(canopy_fraction >= canopy_threshold) # buffer IDs are 1..N, index 0 is background so ignore it
    filtered_points = tree_points[tree_points["tree_id"].isin(valid_ids)].copy()
    
    # Reassign tree_id 
    filtered_points = filtered_points.reset_index(drop=True)
    filtered_points['tree_id'] = filtered_points.index + 1

    logger.info(f"Valid trees after canopy filter: {len(filtered_points)} "
                f"({len(filtered_points)/len(tree_points)*100:.1f}%).")
    return filtered_points


def compute_vi_for_trees(tree_points, imagery, canopy_mask, ndvi_threshold=30):
    """
    Compute NDVI, GNDVI, EVI, VARI, SAVI, healthy_ratio for all tree buffers.
    """

    # Ensure tree_id exists
    if "tree_id" not in tree_points.columns:
        tree_points = tree_points.reset_index(drop=True)
        tree_points["tree_id"] = tree_points.index + 1
    
    # Read imagery
    with rasterio.open(imagery) as src:
        band_data = src.read().astype(float)
        dtype = src.dtypes[0]
        if dtype.startswith("uint8"):
            logger.info("Rescaling uint8 raster (0–255) to 0–1.")
            band_data /= 255.0 
        R, G, B, NIR = band_data
        transform = src.transform
        out_shape = src.shape

        # Apply canopy mask
        with rasterio.open(canopy_mask) as msrc:
            mask = msrc.read(1).astype(bool)
        R[~mask] = G[~mask] = B[~mask] = NIR[~mask] = np.nan

        # Rasterize buffers
        shapes = zip(tree_points.geometry, tree_points["tree_id"])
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
            tree_mask = (tree_raster_flat > 0) & ~np.isnan(values_flat)
            sum_per_id = np.bincount(tree_raster_flat[tree_mask], values_flat[tree_mask], minlength=len(tree_points)+1)
            count_per_id = np.bincount(tree_raster_flat[tree_mask], minlength=len(tree_points)+1)
            return sum_per_id / count_per_id
        
        def ratio_by_id(bool_mask):
            values_flat = bool_mask.flatten()
            tree_mask = (tree_raster_flat > 0) & ~np.isnan(values_flat)
            true_counts = np.bincount(tree_raster_flat[tree_mask], values_flat[tree_mask].astype(int), minlength=len(tree_points)+1)
            total_counts = np.bincount(tree_raster_flat[tree_mask], minlength=len(tree_points)+1)
            return 100 * true_counts / total_counts

        # Aggregate means
        tree_points["NDVI"] = mean_by_id(NDVI)[1:]
        tree_points["GNDVI"] = mean_by_id(GNDVI)[1:]
        tree_points["EVI"] = mean_by_id(EVI)[1:]
        tree_points["VARI"] = mean_by_id(VARI)[1:]
        tree_points["SAVI"] = mean_by_id(SAVI)[1:]
        tree_points["healthy_ratio"] = ratio_by_id(healthy_mask)[1:]

    return tree_points

if __name__=="__main__":
    main()