from flask import Flask, jsonify
from flask_cors import CORS


from services.price_service import *
from services.change_point_service import *
from services.event_service import *

# -----------------------------------
# Initialize Flask Application
# -----------------------------------

app = Flask(__name__)

CORS(app)



# --------------------------
# Home API
# --------------------------

@app.route("/")
def home():

    return jsonify({

        "message":
        "Brent Oil Analysis API Running"

    })



# --------------------------
# Historical Price Endpoint
# --------------------------

@app.route(
    "/api/prices",
    methods=["GET"]
)

def prices():

    df = load_prices()


    return jsonify({

        "dataset":
        "Historical Brent Prices",

        "records":
        len(df),

        "data":
        df.to_dict(
            orient="records"
        )

    })

# --------------------------
# Change Point Endpoint
# --------------------------

@app.route(
    "/api/change-points",
    methods=["GET"]
)

def change_points():

    results = get_change_results()

    return jsonify({

        "method":
        "Pelt RBF",

        "results":
        results

    })



# --------------------------
# Event Correlation Endpoint
# --------------------------

@app.route(
    "/api/event-correlation",
    methods=["GET"]
)

def event_correlation():

    results = get_event_results()

    return jsonify({

        "analysis":
        "Event Price Correlation",

        "results":
        results

    })

# ===================================
# Health Check API
# ===================================

@app.route(
    "/api/health",
    methods=["GET"]
)
def health():

    return jsonify({

        "status":"API is running"

    })


# -----------------------------------
# Run Application
# -----------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
