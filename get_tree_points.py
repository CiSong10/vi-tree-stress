from pathlib import Path

import pandas as pd
import geopandas as gpd

data_dir = Path("data/")

tree_inventory_path = data_dir / "akron_tree_inventory.gdb"
layers = ["park_trees", "street_trees"]

gdfs = []
for layer in layers:
    gdf = gpd.read_file(tree_inventory_path, layer=layer)
    gdf = gdf[["geometry", "inspect_dt", "Cond", "CondLvs",]]
    gdf['inspect_dt'] = pd.to_datetime(gdf['inspect_dt'])
    gdf = gdf[gdf["inspect_dt"].dt.year >= 2023]
    gdfs.append(gdf)

tree_gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))

output_path = data_dir / "tree_points.gpkg"
tree_gdf.to_file(output_path, driver="GPKG")