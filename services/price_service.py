import pandas as pd
import os


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


FILE_PATH = os.path.join(
    BASE_DIR,
    "data",
    "BrentOilPrices.csv"
)


FILE_PATH = "C:/Users/CBE/Desktop/week 10/change_point_analysis/data/BrentOilPrices.csv"


def load_prices():
    df = pd.read_csv(FILE_PATH)
    # Ensure correct column names
    df.columns = df.columns.str.lower()

    # Convert date column
    df["date"] = pd.to_datetime(df["date"])
    return df


def get_prices():
    df = load_prices()

    return df.to_dict(orient="records")