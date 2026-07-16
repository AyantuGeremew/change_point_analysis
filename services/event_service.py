import pandas as pd

from services.price_service import *
from src.eda import *


EVENT_FILE="C:/Users/CBE/Desktop/week 10/change_point_analysis/data/events.csv"

def get_event_results2():
    prices = load_prices()
    events = pd.read_csv(EVENT_FILE)
    results = calculate_event_correlation(prices,events)

    return results

def get_event_results():

    prices = load_prices()

    events = pd.read_csv(EVENT_FILE)


    print("PRICE DATA")
    print(prices.head())
    print(prices.columns)


    print("EVENT DATA")
    print(events.head())
    print(events.columns)


    results = calculate_event_correlation(
        prices,
        events
    )


    return results