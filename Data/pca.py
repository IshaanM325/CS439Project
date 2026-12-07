import pandas as pd
import seaborn as sns
from pathlib import Path
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "project_analysis_output"
CLEANED_CSV = OUTPUT_DIR / "county_day_dataset.csv"

def visualize_correlation(data):
    #scatter plot
    key_features = [
        "month",
                "day_of_year",
                "day_of_week",
                "is_weekend",
                "observation_count",
                "average_observation_hour",
                "total_customers",
                "max_pct_covered",
                "season", 
                "state", 
                "county"
    ]

    categorical_features = ["season", "state"]

    key_data = data[key_features].copy()

    county_frequency = key_data["county"].value_counts(normalize=True)
    key_data["county"] = key_data["county"].map(county_frequency)

    converted_data = pd.get_dummies(key_data, columns=categorical_features, dtype=float)
    converted_data = pd.get_dummies(converted_data)
    
    #correlation analysis
    outage_corr = converted_data.corr(method="pearson")
    sns.heatmap(outage_corr, vmin=-1, vmax=1, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of Key Features")
    plt.tight_layout()
    plt.show()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
    

def main():
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} does not exist, please run analysis.py before pca.py"
        )

    ##read data directly from the csv file created in analysis.py to save time from data processing
    data = pd.read_csv(CLEANED_CSV)

    visualize_correlation(data)

if __name__ == "__main__":
    main()



