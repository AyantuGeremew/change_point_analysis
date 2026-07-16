import pandas as pd
import json

from services.price_service import *
from src.eda import *

def get_change_results():

    df = load_prices()
    points = detect_change_points(df)
    dates = change_dates(
        df,
        points
    )
    results=[]
    for index,date in zip(
        points[:-1],
        dates
    ):
        results.append({

            "index": int(index),

            "date": date,

            "price":
            float(
                df.iloc[index]["price"]
            )

        })

    return results