from pathlib import Path

### These libraries need to be installed if not done already ##
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt



BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output_files"
PREDICTIONS = OUTPUT_DIR / "2022_gb_test_predictions.csv"

def create_heatmap_gb():
    #Obtain the borders for each county using US Census data from 2021, to match the FIPS codes used in our datasets 
    COUNTY_URL = (
        "https://www2.census.gov/geo/tiger/TIGER2021/COUNTY/"
        "tl_2021_us_county.zip"
    )
    dates = ["2022-12-01", "2022-12-25"]

    data = pd.read_csv(PREDICTIONS)
    # Ensure FIPS codes are consistently formatted
    data["fips_code"] = (
        data["fips_code"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )
    for date in dates:
        # Filter by date
        daily_data = data[data["date"] == date].copy()

        if daily_data.empty:
            raise ValueError(
                f"No predictions found for {date}"
            )

        # Load US county boundaries
        counties = gpd.read_file(COUNTY_URL)

        # Match FIPS codes
        counties["GEOID"] = counties["GEOID"].astype(str).str.zfill(5)

        # Merge predictions with geographic data
        merged = counties.merge(
            daily_data,
            left_on="GEOID",
            right_on="fips_code",
            how="left"
        )

        #Filter Results to tri-state Area
        merged = merged[merged["STATEFP"].isin(["09", "34", "36"])]

        # Plot heatmap
        fig, ax = plt.subplots(figsize=(18, 12))

        merged.plot(
            column="gb_prediction",
            cmap="RdYlGn_r",
            linewidth=0.5,
            edgecolor="black",
            legend=True,
            vmin=0,
            vmax=1,
            missing_kwds={
                "color": "lightgray",
                "label": "No prediction available"
            },
            legend_kwds={
                "label": "Predicted Outage Risk Probability",
                "shrink": 0.6
            },
            ax=ax
        )

        ax.set_title(
            f"Power Outage Risk Predictions For the Tri-State Area - {date}",
            fontsize=16,
            pad=15
        )

        ax.axis("off")

        plt.tight_layout()

        # Save and display
        plt.savefig(OUTPUT_DIR / f"outage_heatmap_{date}.png", dpi=300, bbox_inches="tight")

        plt.show()
        plt.close()


def main():
    if not PREDICTIONS.exists():
        raise FileNotFoundError(
            f"{PREDICTIONS} does not exist, please make sure to run outage_prediction_models.py first."
        )
    create_heatmap_gb()


if __name__ == "__main__":
    main()
