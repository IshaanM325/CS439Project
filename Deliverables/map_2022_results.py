from pathlib import Path

### These libraries need to be installed if not done already ##
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt


#This module visualizes the power outage predictions from our models on a heatmap of the tri state area.
#Run outage_prediction_models.py before running this file, otherwise you will get an error.

#Constants for filepaths 
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output_files"
GB_PREDICTIONS = OUTPUT_DIR / "2022_gb_test_predictions.csv"
GD_PREDICTIONS = OUTPUT_DIR / "2022_gd_test_predictions.csv" 
FOREST_PREDICTIONS = OUTPUT_DIR / "2022_Forest_test_predictions.csv"
#Obtain the borders for each county using US Census data from 2021, to match the FIPS codes used in our datasets 
COUNTY_URL = "https://www2.census.gov/geo/tiger/TIGER2021/COUNTY/tl_2021_us_county.zip"

#creates and display predictions from the gradient boosting model
def create_heatmap_gb():
    #Any date in 2022 is valid, December 1st and 25th are included as an example
    dates = ["2022-12-01", "2022-12-25"]

    data = pd.read_csv(GB_PREDICTIONS)
    # Ensure FIPS codes are consistently formatted
    data["fips_code"] = (
        data["fips_code"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )
    for date in dates:
        print(f"Creating heatmap for {date}\n")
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
            f"Gradient Boosting Power Outage Risk Predictions For the Tri-State Area - {date}",
            fontsize=16,
            pad=15
        )

        ax.axis("off")

        plt.tight_layout()

        # Save and display
        plt.savefig(OUTPUT_DIR / f"gb_outage_heatmap_{date}.png", dpi=300, bbox_inches="tight")

        plt.show()
        plt.close()
    print(f"Gradient boosting Heatmaps saved to {OUTPUT_DIR}\n")

#Create and display predictions from the gradient descent model
def create_heatmap_gd():
    #Any date in 2022 is valid, December 1st and 25th are included as an example
    dates = ["2022-12-01", "2022-12-25"]

    #Read data from the gradient descent predictions
    data = pd.read_csv(GD_PREDICTIONS)
    # Ensure FIPS codes are consistently formatted
    data["fips_code"] = (
        data["fips_code"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )
    for date in dates:
        print(f"Creating heatmap for {date}\n")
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
            column="gd_prediction",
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
            f"Gradient Descent Power Outage Risk Predictions For the Tri-State Area - {date}",
            fontsize=16,
            pad=15
        )

        ax.axis("off")

        plt.tight_layout()

        # Save and display
        plt.savefig(OUTPUT_DIR / f"gd_outage_heatmap_{date}.png", dpi=300, bbox_inches="tight")

        plt.show()
        plt.close()
    print(f"Gradient Descent Heatmaps saved to {OUTPUT_DIR}\n")

#Create and visualize predictions from the random forest classifier
def create_heatmap_forest():
    #Any date in 2022 is valid, December 1st and 25th included as an example
    dates = ["2022-12-01", "2022-12-25"]

    #Read data from Random Forest predictions
    data = pd.read_csv(FOREST_PREDICTIONS)
    # Ensure FIPS codes are consistently formatted
    data["fips_code"] = (
        data["fips_code"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )
    for date in dates:
        print(f"Creating heatmap for {date}\n")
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
            column="Forest_prediction",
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
            f"Forest Power Outage Risk Predictions For the Tri-State Area - {date}",
            fontsize=16,
            pad=15
        )

        ax.axis("off")

        plt.tight_layout()

        # Save and display
        plt.savefig(OUTPUT_DIR / f"forest_outage_heatmap_{date}.png", dpi=300, bbox_inches="tight")

        plt.show()
        plt.close()
    print(f"Random Forest Heatmaps saved to {OUTPUT_DIR}\n")


def main():
    if ((not GB_PREDICTIONS.exists()) and (not GD_PREDICTIONS.exists()) and (not FOREST_PREDICTIONS.exists())):
        raise FileNotFoundError(
            f"One or more prediction files are missing, please make sure to run outage_prediction_models.py first."
        )
    create_heatmap_gb()
    create_heatmap_gd()
    create_heatmap_forest()



if __name__ == "__main__":
    main()
