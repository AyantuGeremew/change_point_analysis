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


