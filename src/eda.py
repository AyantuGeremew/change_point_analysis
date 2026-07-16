import pandas as pd
import numpy as np
import ruptures as rpt
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller


def clean_data(df):
    """
    Remove duplicates and missing values.
    """

    df = df.drop_duplicates()

    df = df.dropna()

    return df


def create_returns(df):

    df["Returns"] = np.log(df["price"] / df["price"].shift(1))

    return df

def plot_price(df):

    plt.figure(figsize=(14,5))

    plt.plot(df["date"], df["price"])

    plt.title("Brent Oil Prices")

    plt.xlabel("date")

    plt.ylabel("USD per Barrel")

    plt.grid(True)

    plt.show()


def rolling_mean(df, window=30):

    rolling = df["price"].rolling(window).mean()

    plt.figure(figsize=(14,5))

    plt.plot(df["date"], df["price"], label="Price")

    plt.plot(df["date"], rolling, label="Rolling Mean")

    plt.legend()

    plt.show()

def adf_test(series):

    result = adfuller(series.dropna())

    output = {

        "ADF Statistic": result[0],

        "P-value": result[1],

        "Critical Values": result[4]

    }

    return output

def rolling_volatility(df, window=30):

    volatility = df["Returns"].rolling(window).std()

    plt.figure(figsize=(14,5))

    plt.plot(df["date"], volatility)

    plt.title("30-Day Rolling Volatility")

    plt.show()

    return volatility



def detect_change_points(df, n_breaks=5):

    signal = df["price"].values

    model = rpt.Pelt(model="rbf")

    result = model.fit(signal).predict(pen=10)

    return result


def change_dates(df, change_points):

    dates = []

    for cp in change_points[:-1]:

        dates.append(df.iloc[cp]["date"])

    return dates

def plot_change_points(df, breakpoints):

    plt.figure(figsize=(16,6))

    plt.plot(df["date"], df["price"])

    for bp in breakpoints[:-1]:

        plt.axvline(df.iloc[bp]["date"],
                    color="red",
                    linestyle="--")

    plt.title("Detected Change Points")

    plt.show()



def detect_change_points2(df, penalty=10):
    """
    Detect change points using the PELT algorithm.
    """
    signal = df["price"].values

    model = rpt.Pelt(model="rbf")

    breakpoints = model.fit(signal).predict(pen=penalty)

    return breakpoints


def get_change_point_results2(df, penalty=10):
    """
    Return detailed information about detected change points.
    """
    breakpoints = detect_change_points(df, penalty)

    results = []

    for bp in breakpoints[:-1]:

        results.append({
            "index": int(bp),
            "date": str(df.iloc[bp]["date"]),
            "price": float(df.iloc[bp]["price"])
        })

    return results


def plot_change_points2(df, breakpoints):

    plt.figure(figsize=(15,6))

    plt.plot(df["date"], df["price"], label="Price")

    for bp in breakpoints[:-1]:
        plt.axvline(
            x=df.iloc[bp]["date"],
            color="red",
            linestyle="--"
        )

    plt.title("Detected Change Points")
    plt.legend()
    plt.show()

def calculate_event_correlation(price_df,event_df,window=10):

    #price_df["date"] = pd.to_datetime(price_df["date"])

    #event_df["date"] = pd.to_datetime(event_df["date"])

    results = []

    for _, event in event_df.iterrows():

        event_date = event["date"]

        before = price_df[
            price_df["date"]
            <
            event_date
        ].tail(window)


        after = price_df[
            price_df["date"]
            >
            event_date
        ].head(window)

        if len(before)>0 and len(after)>0:

            price_change = (
                after["price"].mean()
                -
                before["price"].mean()
            )

            results.append({

                "event":
                event["event"],

                "event_date":
                str(event_date.date()),

                "price_change":
                round(
                    price_change,
                    3
                )

            })

    return pd.DataFrame(results)