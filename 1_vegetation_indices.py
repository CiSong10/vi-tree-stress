import rasterio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, entropy
from itertools import combinations
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    output_dir = Path("outputs_VI")
    data_dir = Path("data")

    # Step 1: Read Rasters and Calculate VIs
    imagery = data_dir / "Imagery_Canopy.tif"
    canopy_mask = data_dir / "Canopy_Mask.tif"

    logger.info(f"Reading imagery {imagery} and canopy mask {canopy_mask} ...")
    R, G, B, NIR = load_raster_with_mask(imagery, canopy_mask)

    logger.info("Calculating Vegetation Indices...")
    VIs = compute_vegetation_indices(R, G, B, NIR)

    # === Save and read === 
    save_vis_geotiff(VIs, reference_tif=imagery, output_file= output_dir / "vegetation_indices.tif")
    # VIs = load_vis_geotiff("vegetation_indices.tif")
    # ======================

    # # Step 2: Calculate VI stats
    # logger.info("Calculating VI stats...")
    # stats = [summarize_vi(name, arr, output_dir) for name, arr in VIs.items()]
    # pd.DataFrame(stats).to_csv(output_dir / "VI_statistics.csv", index=False)
    # plot_combined_kde(VIs, output_file= output_dir / "VIs_KDE_comparision.png")

    # # Step 3: Compare VIs - correlation analysis
    # logger.info("Cross examing VIs...")
    # comparisons = compare_indices(VIs)
    # for measure, matrix in comparisons.items():
    #     matrix.to_csv(output_dir / f"VI_{measure}.csv")
    #     plot_heatmap(matrix, f"{measure} between VIs", f"{measure} heatmap.png")

    # Step 4: Relationship with NDVI

    for vi in VIs.keys():
        if vi != "NDVI":
            # scatter_vs_ndvi(VIs, vi, output_file=output_dir / f"{vi}_NDVI_scatter.png")
            binned_vi_relationship(VIs, vi, bins=np.arange(0,81,10), output_file=output_dir / f"{vi}_bins.png")

    print("Processing complete.")


def load_raster_with_mask(imagery_path, mask_path):
    with rasterio.open(imagery_path) as src:
        band_data = src.read().astype(float)
        dtype = src.dtypes[0]

        if dtype.startswith("uint8"):
            logger.info("Input raster data type is uint8 (0-255), rescaling to 0-1.")
            band_data /= 255.0 

    R, G, B, NIR = band_data

    with rasterio.open(mask_path) as msrc:
        mask = msrc.read(1).astype(bool)
    R[~mask] = G[~mask] = B[~mask] = NIR[~mask] = np.nan
    
    return R, G, B, NIR


def save_vis_geotiff(VIs, reference_tif, output_file="vegetation_indices.tif"):
    """
    Save vegetation indices as a multi-band GeoTIFF.
    
    Parameters
    ----------
    VIs : dict
        Dictionary of {index_name: numpy_array}.
    reference_tif : str
        Path to a reference GeoTIFF (to copy georeferencing).
    output_file : str
        Output file path.
    """
    # Open reference raster for metadata
    with rasterio.open(reference_tif) as src:
        meta = src.meta.copy()

    # Update metadata for multiple bands
    meta.update(count=len(VIs), dtype="float32")

    # Write each VI as one band
    with rasterio.open(output_file, "w", **meta) as dst:
        for i, (name, arr) in enumerate(VIs.items(), start=1):
            dst.write(arr.astype("float32"), i)
            dst.set_band_description(i, name)

    logger.info(f"Saved vegetation indices to {output_file}")


def load_vis_geotiff(geotiff_file):
    """
    Read vegetation indices back from a stacked GeoTIFF.
    
    Returns
    -------
    dict : {band_name: numpy_array}
    """
    VIs = {}
    with rasterio.open(geotiff_file) as src:
        for i in range(1, src.count + 1):
            band_name = src.descriptions[i-1] or f"band_{i}"
            VIs[band_name] = src.read(i)  # returns numpy array
    return VIs


def compute_vegetation_indices(R, G, B, NIR, L=0.5):
    def safe_divide(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan), where=(b != 0))

    VIs = {
        'NDVI':  100 * safe_divide(NIR - R, NIR + R),
        'GNDVI': 100 * safe_divide(NIR - G, NIR + G),
        'EVI':   100 * 2.5 * safe_divide(NIR - R, NIR + 6*R - 7.5*B + 1),
        'VARI':  100 * safe_divide(G - R, G + R - B),
        'SAVI':  100 * (1 + L) * safe_divide(NIR - R, NIR + R + L)
    }

    for k, v in VIs.items():
        v[v < -100] = -100
        v[v > 100] = 100

    return VIs


def summarize_vi(name, arr, output_dir="."):
    values = arr[np.isfinite(arr)]
    mean_val = np.mean(values)
    median_val = np.median(values)
    std_val = np.std(values)

    # Histogram plot
    plt.figure(figsize=(6, 4))
    sns.histplot(values, bins=50, kde=True, stat="density", color="green")

    plt.axvline(mean_val, color="red", linestyle="-", linewidth=1.5, label=f"Mean: {mean_val:.1f}")

    plt.axvline(median_val, color="blue", linestyle="-", linewidth=1.5, label=f"Median: {median_val:.1f}")

    plt.axvline(mean_val - std_val, color="orange", linestyle="--", linewidth=1, label=f"Mean - Std: {mean_val-std_val:.1f}")
    plt.axvline(mean_val + std_val, color="orange", linestyle="--", linewidth=1, label=f"Mean + Std: {mean_val+std_val:.1f}")

    plt.title(f"{name} Histogram")
    plt.xlabel(name)
    plt.ylabel("Density")
    plt.xlim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper right") 
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{name} histogram.png", dpi=200)
    plt.close()

    # Bin percentages for values >= 0
    bin_edges = np.arange(0, 101, 10)
    pos_values = values[values >= 0]
    counts, _ = np.histogram(pos_values, bins=bin_edges)
    percentages = counts / counts.sum() * 100

    stat_entry = {"VI": name, "Mean": mean_val, "Median": median_val, "Std": std_val}
    for i in range(len(percentages)):
        stat_entry[f"Bin_{bin_edges[i]:.1f}_{bin_edges[i+1]:.1f}"] = percentages[i]
    return stat_entry


def plot_combined_kde(VIs, output_file="VI KDE Comparison.png"):
    plt.figure(figsize=(8, 6))
    for name, arr in VIs.items():
        values = arr[np.isfinite(arr)]
        sns.kdeplot(values, label=name, linewidth=1.5)
    plt.title("KDE Comparison of Vegetation Indices")
    plt.xlabel("Index Value")
    plt.ylabel("Density")
    plt.xlim(-10, 105)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def kl_divergence(a, b, bins=100):
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    p_hist, _ = np.histogram(a, bins=bins, range=(-1, 1), density=True)
    q_hist, _ = np.histogram(b, bins=bins, range=(-1, 1), density=True)
    p_hist += 1e-12
    q_hist += 1e-12
    return entropy(p_hist, q_hist)


def compare_indices(VIs):
    VI_names = list(VIs.keys())
    measures = ["Pearson correlation", "Spearman correlation", "KL divergence"]
    results = {m: pd.DataFrame(np.nan, index=VI_names, columns=VI_names) for m in measures}

    for v1, v2 in combinations(VI_names, 2):
        arr1 = VIs[v1].flatten()
        arr2 = VIs[v2].flatten()

        # mask for valid pixels in both arrays
        valid_mask = np.isfinite(arr1) & np.isfinite(arr2)
        arr1 = arr1[valid_mask]
        arr2 = arr2[valid_mask]

        results["Pearson correlation"].loc[v1, v2] = results["Pearson correlation"].loc[v2, v1] = pearsonr(arr1, arr2)[0]
        results["Spearman correlation"].loc[v1, v2] = results["Spearman correlation"].loc[v2, v1] = spearmanr(arr1, arr2)[0]
        results["KL divergence"].loc[v1, v2] = results["KL divergence"].loc[v2, v1] = kl_divergence(arr1, arr2)

    for m in measures:
        np.fill_diagonal(results[m].values, 1.0 if m != "KL divergence" else 0.0)

    return results


def plot_heatmap(matrix, title, output_file):
    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(matrix.astype(float), annot=True, cmap="viridis" if "KL divergence" in title else "coolwarm")

    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')

    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def scatter_vs_ndvi(VIs, other_vi='EVI', sample_frac=0.05, output_file=None):
    """
    Scatter plot of another VI vs NDVI
    """

    ndvi = VIs['NDVI'].flatten()
    vi = VIs[other_vi].flatten()

    mask = np.isfinite(ndvi) & np.isfinite(vi)
    ndvi, vi = ndvi[mask], vi[mask]

    # subsample for plotting (optional, avoid huge scatterplots)
    if sample_frac < 1.0:
        n = int(len(ndvi) * sample_frac)
        idx = np.random.choice(len(ndvi), n, replace=False)
        ndvi, vi = ndvi[idx], vi[idx]

    plt.figure(figsize=(6, 5))
    sns.scatterplot(x=ndvi, y=vi, s=5, alpha=0.4)
    plt.xlabel("NDVI")
    plt.ylabel(other_vi)
    plt.title(f"{other_vi} vs NDVI")
    plt.grid(alpha=0.3)

    # Add y=x line
    lims = (-20, 100)
    plt.plot(lims, lims, 'r--', alpha=0.7)
    plt.xlim(lims)
    plt.ylim(lims)

    if output_file:
        plt.savefig(output_file, dpi=200, bbox_inches="tight")
    plt.close()


def binned_vi_relationship(VIs, other_vi="EVI", bins=np.arange(0, 101, 10), output_file=None):
    """
    Compute and plot mean of other_vi across NDVI bins.
    """
    ndvi = VIs["NDVI"].flatten()
    vi = VIs[other_vi].flatten()
    mask = np.isfinite(ndvi) & np.isfinite(vi)
    ndvi, vi = ndvi[mask], vi[mask]
    
    bin_labels = [f"{bins[i]}-{bins[i+1]}" for i in range(len(bins)-1)]
    ndvi_bins = pd.cut(ndvi, bins=bins, labels=bin_labels)
    
    df = pd.DataFrame({"NDVI_bin": ndvi_bins, other_vi: vi})
    summary = df.groupby("NDVI_bin", observed=True)[other_vi].agg(["mean","std","count"])
    
    plt.figure(figsize=(7, 5))
    plt.errorbar(summary.index.astype(str), summary["mean"], yerr=summary["std"], fmt="o-", capsize=4)
    plt.xticks(rotation=45)
    plt.xlabel("NDVI bin")
    plt.ylabel(f"Mean {other_vi}")
    plt.title(f"{other_vi} vs NDVI (binned)")
    plt.grid(alpha=0.3)
    if output_file:
        plt.savefig(output_file, dpi=200, bbox_inches="tight")
    plt.close()
    
    return summary


if __name__=="__main__":
    main()