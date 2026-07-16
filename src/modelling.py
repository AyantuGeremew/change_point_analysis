import pandas as pd
import numpy as np
import pymc as pm
import matplotlib.pyplot as plt
import pytensor.tensor as pt
import arviz as az

def plot_raw_price_series(df,date_col="date",price_col="price",figsize=(15, 6),
    title="Brent Crude Oil Price Over Time"):
    """
    Plot the raw Brent oil price series over time.

    This visualization helps identify:
    - Long-term trends
    - Sudden price shocks
    - Periods of high volatility

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing oil price data.

    date_col : str, default="Date"
        Name of the date column.

    price_col : str, default="Price"
        Name of the oil price column.

    figsize : tuple, default=(15, 6)
        Figure size.

    title : str
        Plot title.

    Returns
    -------
    None
    """

    # Validate required columns
    if date_col not in df.columns:
        raise ValueError(f"Column '{date_col}' not found.")

    if price_col not in df.columns:
        raise ValueError(f"Column '{price_col}' not found.")

    # Ensure Date column is datetime
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    # Sort chronologically
    df = df.sort_values(date_col)

    # Create figure
    plt.figure(figsize=figsize)

    plt.plot(
        df[date_col],
        df[price_col],
        color="steelblue",
        linewidth=1.5,
        label="Brent Oil Price"
    )

    # Formatting
    plt.title(title, fontsize=16, fontweight="bold")
    plt.xlabel("date", fontsize=12)
    plt.ylabel("price", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_log_returns(df,date_col="date",price_col="price",figsize=(15, 6),
    title="Daily Log Returns of Brent Crude Oil Prices"):
    """
    Compute and plot daily log returns of Brent oil prices.

    Log Return Formula:
        r_t = log(P_t) - log(P_{t-1})

    This plot helps identify:
    - Stationarity
    - Volatility clustering
    - Extreme positive and negative returns

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing Date and Price columns.

    date_col : str, default="Date"
        Name of the date column.

    price_col : str, default="Price"
        Name of the price column.

    figsize : tuple, default=(15,6)
        Figure size.

    title : str
        Plot title.

    Returns
    -------
    pandas.DataFrame
        Original dataframe with an added 'Log_Return' column.
    """

    # -----------------------------
    # Validate required columns
    # -----------------------------
    required_cols = [date_col, price_col]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

    # -----------------------------
    # Create a copy
    # -----------------------------
    data = df.copy()

    # Convert date column
    data[date_col] = pd.to_datetime(data[date_col])

    # Sort chronologically
    data = data.sort_values(date_col)

    # -----------------------------
    # Calculate log returns
    # -----------------------------
    data["Log_Return"] = np.log(data[price_col]).diff()

    # -----------------------------
    # Plot
    # -----------------------------
    plt.figure(figsize=figsize)
    plt.plot(data[date_col],data["Log_Return"],color="navy",linewidth=0.8)
    # Reference line at zero
    plt.axhline(y=0,color="red",linestyle="--",linewidth=1)
    plt.title(title, fontsize=16, fontweight="bold")
    plt.xlabel("date", fontsize=12)
    plt.ylabel("Log Return", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()

    return data

# ----------------------------------------------------
# Build the Bayesian Change Point Model 
# ----------------------------------------------------


# 1. Define Switch Point (tau)
def define_switch_point(n_observations):
    """
    Define change point tau using a discrete uniform prior.

    tau can occur at any day in the dataset.

    Parameters
    ----------
    n_observations : int
        Number of observations in time series.

    Returns
    -------
    PyMC random variable
        Change point location.
    """

    tau = pm.DiscreteUniform(
        name="tau",
        lower=100,
        upper=n_observations -100
    )

    return tau

# 2. Define Before and After Mean Parameters
def define_mean_parameters(prior_mean=50,prior_std=50):
    """
    Define mean parameters before and after
    the change point.

    Returns
    -------
    mu_before, mu_after
    """

    mu_before = pm.Normal(
        name="mu_before",
        mu=prior_mean,
        sigma=prior_std
    )


    mu_after = pm.Normal(
        name="mu_after",
        mu=prior_mean,
        sigma=prior_std
    )


    return mu_before, mu_after

# 3. Define Switch Function
def create_switch_mean(tau,mu_before,mu_after,n_observations):
    """
    Select mean parameter depending on time index.

    Before tau:
        mu_before

    After tau:
        mu_after

    """

    time_index = pt.arange(n_observations)


    switched_mean = pm.math.switch(
        time_index < tau,
        mu_before,
        mu_after
    )


    mu_t = pm.Deterministic("mu_t",switched_mean)


    return mu_t


# 4. Define Likelihood
def define_likelihood(mu_t, observed_data):
    """
    Define Normal likelihood.

    Price_t ~ Normal(mu_t, sigma)

    """

    sigma = pm.HalfNormal(name="sigma",sigma=20)


    likelihood = pm.Normal(
        name="oil_price",
        mu=mu_t,
        sigma=sigma,
        observed=observed_data
    )


    return likelihood


# 5. Build Complete Bayesian Model
def build_change_point_model(price_data):
    """
    Build complete Bayesian change point model.

    Parameters
    ----------
    price_data : array-like
        Brent oil price observations.

    Returns
    -------
    PyMC Model
    """

    n_observations = len(price_data)


    with pm.Model() as model:

        # Step 1:
        tau = define_switch_point(n_observations)

        # Step 2:
        mu_before, mu_after = define_mean_parameters()

        # Step 3:
        mu_t = create_switch_mean(tau,mu_before,mu_after,n_observations)

        # Step 4:
        define_likelihood(mu_t,price_data)


    return model


# 6. Run MCMC Sampler
def run_sampler(model,samples=1000,tune=1000,chains=2):
    """
    Run PyMC MCMC sampling.

    Parameters
    ----------
    model : PyMC model

    samples : int
        Number of posterior samples

    tune : int
        Tuning iterations

    chains : int
        Number of MCMC chains

    Returns
    -------
    Trace object
    """


    with model:

        trace = pm.sample(
            draws=samples,
            tune=tune,
            chains=chains,
            return_inferencedata=True,
            random_seed=42
        )


    return trace

# ----------------------------------------------------
# Interpret the Model Output
# ----------------------------------------------------


def check_convergence(trace,variables=None):
    """
    Check MCMC convergence using R-hat statistics
    and trace plots.

    Parameters
    ----------
    trace : arviz.InferenceData
        PyMC sampling output.

    variables : list
        Variables to inspect.

    Returns
    -------
    summary dataframe
    """

    # Generate summary statistics
    summary = az.summary(trace,var_names=variables)

    print("\nMCMC Summary")
    print(summary)

    # Check R-hat values
    print("\nConvergence Check:")

    for variable, row in summary.iterrows():

        rhat = row["r_hat"]

        if rhat <= 1.01:
            print(f"{variable}: Converged (R_hat={rhat:.3f})")
        else:
            print(f"{variable}: Needs more sampling (R_hat={rhat:.3f})")


    # Trace plots

    az.plot_trace(trace,var_names=variables)
    plt.tight_layout()
    plt.show()


    return summary



# =====================================================
# 2. Plot Posterior Distribution of Change Point
# =====================================================

def analyze_change_point(trace,dates,variable="tau"):
    """
    Analyze posterior distribution of tau.

    Parameters
    ----------
    trace : arviz.InferenceData

    dates : pandas datetime series
        Original dataset dates.

    variable : str
        Change point variable name.

    Returns
    -------
    Estimated change date
    """

    tau_samples = (trace.posterior[variable].values.flatten())

    # Plot posterior distribution

    plt.figure(figsize=(10,5))
    plt.hist(tau_samples,bins=50,density=True)
    plt.title("Posterior Distribution of Change Point (tau)")
    plt.xlabel("Day Index")
    plt.ylabel("Probability Density")
    plt.grid(True)
    plt.show()


    # Estimate most probable point

    tau_mean = int(np.mean(tau_samples))
    change_date = dates.iloc[tau_mean]
    print(f"Estimated Change Point: {change_date}")

    return change_date



# =====================================================
# 3. Plot Posterior Distributions of Means
# =====================================================

def analyze_mean_parameters(
        trace,
        before_variable="mu_before",
        after_variable="mu_after"
):
    """
    Analyze posterior distributions of before
    and after change point means.

    Returns:
    - posterior plots
    - probability statements
    """

    mu_before_samples = (
        trace.posterior[before_variable]
        .values
        .flatten()
    )


    mu_after_samples = (
        trace.posterior[after_variable]
        .values
        .flatten()
    )


    # -------------------------------
    # Plot distributions
    # -------------------------------

    plt.figure(figsize=(12,5))


    plt.hist(
        mu_before_samples,
        bins=50,
        alpha=0.6,
        label="Before Change (μ1)"
    )


    plt.hist(
        mu_after_samples,
        bins=50,
        alpha=0.6,
        label="After Change (μ2)"
    )


    plt.title(
        "Posterior Distribution of Mean Parameters"
    )

    plt.xlabel(
        "Mean Oil Price ($/barrel)"
    )

    plt.ylabel(
        "Density"
    )

    plt.legend()

    plt.grid(True)

    plt.show()

    # -------------------------------
    # Probabilistic impact analysis
    # -------------------------------

    probability_increase = np.mean(
        mu_after_samples > mu_before_samples
    )


    probability_decrease = np.mean(
        mu_after_samples < mu_before_samples
    )


    print(
        f"""
Impact Analysis

Probability price increased after change:
{probability_increase:.2%}

Probability price decreased after change:
{probability_decrease:.2%}
"""
    )


    # Mean estimates

    print(
        f"""
Estimated Mean Before Change:
{np.mean(mu_before_samples):.2f}

Estimated Mean After Change:
{np.mean(mu_after_samples):.2f}
"""
    )

    return {
        "mean_before":
            np.mean(mu_before_samples),

        "mean_after":
            np.mean(mu_after_samples),

        "probability_increase":
            probability_increase,

        "probability_decrease":
            probability_decrease
    }

def aggregate_weekly_prices(df):
    """
    Convert daily oil prices to weekly average prices.
    """

    data = df.copy()

    data["date"] = pd.to_datetime(data["date"])

    data = data.set_index("date")

    weekly = (
        data["price"]
        .resample("W")
        .mean()
        .dropna()
        .reset_index()
    )

    return weekly

def create_log_returns(df):

    data = df.copy()

    data["Log_Return"] = (
        np.log(data["price"])
        -
        np.log(data["price"].shift(1))
    )

    data = data.dropna()

    return data

def run_sampler2(model, samples=1000, tune=1000):

    with model:

        trace = pm.sample(
            draws=samples,
            tune=tune,
            chains=2,
            cores=2,
            step=[
                pm.Metropolis(),
                pm.NUTS()
            ],
            mp_ctx="spawn",
            random_seed=42,
            return_inferencedata=True
        )

    return trace