# pytrends_utils.py
"""
Utility module for Google Trends analytics:
- robust fetching + caching for pytrends
- plotting helpers (Plotly)
- decomposition and forecasting helpers (STL / seasonal_decompose / Prophet fallback)
- related queries fetch
- helpers for saving/exporting

Usage:
from pytrends_utils import fetch_interest_over_time, fetch_interest_by_region, plot_trends, safe_decompose, forecast_series
"""
from pathlib import Path
import time
import pandas as pd
import numpy as np
from pytrends.request import TrendReq
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# decomposition / forecasting libs (optional)
try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.seasonal import STL
except Exception:
    seasonal_decompose = None
    STL = None

# Attempt to import prophet (may fail on some systems)
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

# Create pytrends session
pytrends = TrendReq(hl='en-US', tz=360)

CACHE_DIR = Path('pytrends_cache')
CACHE_DIR.mkdir(exist_ok=True)

def _cache_path(name: str) -> Path:
    safe = name.replace(' ', '_').replace('/', '_')
    return CACHE_DIR / f"{safe}.csv"

def fix_pytrends_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    try:
        df = df.infer_objects(copy=False)
    except Exception:
        df = df.copy()
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = pd.to_numeric(df[col], errors='ignore')
    return df

def fetch_interest_over_time(keywords, timeframe='today 12-m', geo='', gprop='', use_cache=True):
    if isinstance(keywords, str):
        keywords = [keywords]
    key = 'iot_' + '_'.join(k.strip().replace(' ', '_') for k in keywords) + f'_{timeframe}_{geo}_{gprop}'
    p = _cache_path(key)
    if use_cache and p.exists():
        try:
            return pd.read_csv(p, index_col=0, parse_dates=True)
        except Exception:
            pass
    for attempt in range(3):
        try:
            pytrends.build_payload(keywords, cat=0, timeframe=timeframe, geo=geo, gprop=gprop)
            df = pytrends.interest_over_time()
            if df is None:
                df = pd.DataFrame()
            df = fix_pytrends_df(df)
            try:
                df.to_csv(p)
            except Exception:
                pass
            return df
        except Exception as e:
            wait = (attempt + 1) * 3
            print(f"pytrends fetch failed (attempt {attempt+1}/3): {e}. Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("Failed to fetch interest_over_time after retries")

def fetch_interest_by_region(keyword, timeframe='today 12-m', geo='', resolution='COUNTRY', inc_low_vol=True, use_cache=True):
    key = f"region_{keyword.replace(' ','_')}_{timeframe}_{geo}_{resolution}"
    p = _cache_path(key)
    if use_cache and p.exists():
        try:
            return pd.read_csv(p, index_col=0)
        except Exception:
            pass
    for attempt in range(3):
        try:
            pytrends.build_payload([keyword], cat=0, timeframe=timeframe, geo=geo)
            df = pytrends.interest_by_region(resolution=resolution, inc_low_vol=inc_low_vol, inc_geo_code=False)
            if df is None:
                df = pd.DataFrame()
            try:
                df.to_csv(p)
            except Exception:
                pass
            return df
        except Exception as e:
            wait = (attempt + 1) * 3
            print(f"pytrends region fetch failed (attempt {attempt+1}/3): {e}. Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("Failed to fetch interest_by_region after retries")

def get_related_queries(keyword, timeframe='today 12-m', geo=''):
    try:
        pytrends.build_payload([keyword], timeframe=timeframe, geo=geo)
        rq = pytrends.related_queries()
        return rq.get(keyword, {})
    except Exception as e:
        print("related_queries fetch error:", e)
        return {}

def plot_trends(df, keywords=None, title='Trends over time'):
    if df is None or df.empty:
        raise ValueError("Empty DataFrame passed to plot_trends")
    if 'isPartial' in df.columns:
        df = df.drop(columns=['isPartial'])
    if keywords is None:
        keywords = [c for c in df.columns]
    plot_df = df[keywords].reset_index()
    xcol = plot_df.columns[0]
    fig = px.line(plot_df, x=xcol, y=keywords, labels={'value':'Interest','index':'Date'}, title=title)
    fig.update_layout(hovermode='x unified')
    return fig

def plot_country_choropleth(region_df, keyword=None, top_n=200, title=None):
    """
    Robust plotting for pytrends interest_by_region outputs.
    Accepts DataFrames that may have:
      - index of region names and a column named the keyword
      - a 'geoName' column and a value column (often named the keyword or 'value')
    Returns a Plotly figure.
    """
    if region_df is None or region_df.empty:
        raise ValueError("Empty DataFrame passed to plot_country_choropleth")

    df = region_df.copy()

    # 1) If the DF has a column 'geoName', use that as region name
    if 'geoName' in df.columns:
        # find the numeric column (keyword or 'value' or last numeric)
        value_col = None
        if keyword and keyword in df.columns:
            value_col = keyword
        elif 'value' in df.columns:
            value_col = 'value'
        else:
            # pick the first numeric column
            numeric_cols = df.select_dtypes(include='number').columns.tolist()
            value_col = numeric_cols[0] if numeric_cols else None

        if value_col is None:
            raise ValueError(f"Could not find value column in region_df. Columns: {df.columns.tolist()}")

        plot_df = df.rename(columns={'geoName': 'country', value_col: 'value'})[['country','value']].copy()

    # 2) If the index holds the region names (common), reset index
    elif df.index.nlevels == 1 and df.index.name is not None:
        # find numeric column: prefer keyword
        if keyword and keyword in df.columns:
            value_col = keyword
        else:
            numeric_cols = df.select_dtypes(include='number').columns.tolist()
            value_col = numeric_cols[0] if numeric_cols else None
        if value_col is None:
            raise ValueError(f"Could not find value column in region_df. Columns: {df.columns.tolist()}")
        plot_df = df.reset_index().rename(columns={df.index.name:'country', value_col:'value'})[['country','value']].copy()

    # 3) If index holds names but index has no name
    else:
        # reset index anyway
        tmp = df.reset_index()
        # try to infer which column is the country-like one:
        # prefer a non-numeric column as country, and a numeric as value
        nonnum_cols = tmp.select_dtypes(exclude='number').columns.tolist()
        num_cols = tmp.select_dtypes(include='number').columns.tolist()

        # heuristics
        country_col = None
        value_col = None
        if keyword and keyword in tmp.columns:
            value_col = keyword
            # pick the first non-numeric column that isn't the value_col
            nonnums = [c for c in nonnum_cols if c != value_col]
            country_col = nonnums[0] if nonnums else tmp.columns[0]
        else:
            if num_cols:
                value_col = num_cols[0]
            country_col = nonnum_cols[0] if nonnum_cols else tmp.columns[0]

        if value_col is None or country_col is None:
            raise ValueError(f"Could not infer country/value columns. Columns: {tmp.columns.tolist()}")

        plot_df = tmp[[country_col, value_col]].rename(columns={country_col:'country', value_col:'value'}).copy()

    # Ensure no nulls & convert to strings for Plotly
    plot_df = plot_df.dropna(subset=['country'])
    plot_df['country'] = plot_df['country'].astype(str)
    plot_df['value'] = pd.to_numeric(plot_df['value'], errors='coerce').fillna(0)

    # Keep top_n by value
    plot_df = plot_df.sort_values('value', ascending=False).head(top_n)

    # Plotly choropleth expects valid country names - best-effort
    fig = px.choropleth(plot_df,
                        locations='country',
                        locationmode='country names',
                        color='value',
                        hover_name='country',
                        color_continuous_scale='Viridis')
    fig.update_layout(title=title or f"Search interest by country")
    return fig

# decomposition helpers
def choose_period(series):
    s = series.dropna()
    n = len(s)
    if n < 8:
        return None
    try:
        freq = pd.infer_freq(s.index)
    except Exception:
        freq = None
    if freq is not None:
        if freq.startswith('D') or freq.startswith('B') or freq.startswith('H') or freq.startswith('T'):
            period = 7
        elif freq.startswith('W'):
            period = 52 if n >= 104 else 7
        elif freq.startswith('M'):
            period = 12
        elif freq.startswith('Q'):
            period = 4
        else:
            period = min(30, max(2, n // 4))
    else:
        period = min(30, max(2, n // 4))
    while n < 2 * period and period > 2:
        period = max(2, period // 2)
    if n < 2 * period:
        return None
    return int(period)

def safe_decompose(series, model='additive', period=None, plot=True):
    s = series.dropna()
    n = len(s)
    if n == 0:
        raise ValueError('Series is empty')
    if period is None:
        period = choose_period(s)
    if period is None or n < 2 * (period or 0):
        rolling_window = max(3, n // 8)
        trend = s.rolling(window=rolling_window, center=True, min_periods=1).mean()
        ewma = s.ewm(span=rolling_window if rolling_window>1 else 2).mean()
        resid = s - trend
        if plot:
            plt.figure(figsize=(12,6))
            plt.plot(s.index, s, label='Original')
            plt.plot(trend.index, trend, label=f'RollingMean(window={rolling_window})', linewidth=2)
            plt.plot(ewma.index, ewma, label=f'EWMA(span={rolling_window})', linewidth=1)
            plt.legend()
            plt.title('Fallback diagnostics (series too short for seasonal_decompose)')
            plt.show()
        return {'trend': trend, 'seasonal': None, 'resid': resid, 'method': 'rolling'}
    if seasonal_decompose is not None:
        try:
            res = seasonal_decompose(s, model=model, period=period, extrapolate_trend='freq')
            if plot:
                res.plot()
                plt.suptitle(f'seasonal_decompose (period={period})', y=1.05)
                plt.show()
            return {'trend': res.trend, 'seasonal': res.seasonal, 'resid': res.resid, 'method': 'seasonal_decompose', 'object': res}
        except Exception as e:
            print('seasonal_decompose failed:', e)
    if STL is not None:
        try:
            stl = STL(s, period=period, robust=True)
            stl_res = stl.fit()
            if plot:
                stl_res.plot()
                plt.suptitle(f'STL decomposition (period={period})', y=1.05)
                plt.show()
            return {'trend': stl_res.trend, 'seasonal': stl_res.seasonal, 'resid': stl_res.resid, 'method': 'STL', 'object': stl_res}
        except Exception as e:
            print('STL failed:', e)
    rolling_window = max(3, n // 8)
    trend = s.rolling(window=rolling_window, center=True, min_periods=1).mean()
    resid = s - trend
    if plot:
        plt.figure(figsize=(12,6))
        plt.plot(s.index, s, label='Original')
        plt.plot(trend.index, trend, label=f'RollingMean(window={rolling_window})', linewidth=2)
        plt.legend()
        plt.title('Fallback diagnostics (decomposition failed)')
        plt.show()
    return {'trend': trend, 'seasonal': None, 'resid': resid, 'method': 'fallback'}

# forecasting helpers: Prophet primary, ARIMA/LightGBM fallback
def forecast_series(series, periods=90, freq=None, model='prophet', plot=True):
    """
    Forecast future 'periods' points for a series.
    - series: pandas Series with datetime index
    - model: 'prophet' (preferred if available) or 'arima' or 'lgbm'
    Returns a DataFrame with columns ['ds','yhat','yhat_lower','yhat_upper'] or None on failure.
    """
    s = series.dropna().reset_index()
    if len(s) < 10:
        raise ValueError("Series too short to forecast reliably")

    if freq is None:
        freq = pd.infer_freq(series.index) or 'D'

    df = s.rename(columns={s.columns[0]:'ds', s.columns[1]:'y'})

    # Prophet model
    if model == 'prophet' and PROPHET_AVAILABLE:
        m = Prophet()
        m.fit(df)
        future = m.make_future_dataframe(periods=periods, freq=freq)
        forecast = m.predict(future)
        if plot:
            fig = m.plot(forecast)
            plt.title('Prophet forecast')
            plt.show()
        return forecast[['ds','yhat','yhat_lower','yhat_upper']]

    # fallback: simple seasonal ARIMA using statsmodels (if available)
    try:
        if model == 'arima':
            import statsmodels.api as sm
            # auto_arima would be nicer but to avoid extra packages we pick (1,1,1)
            res = sm.tsa.arima.ARIMA(series, order=(1,1,1)).fit()
            pred = res.get_forecast(steps=periods)
            idx = pd.date_range(start=series.index[-1] + pd.Timedelta(1, unit=freq[0].upper()), periods=periods, freq=freq)
            out = pd.DataFrame({
                'ds': idx,
                'yhat': pred.predicted_mean,
                'yhat_lower': pred.conf_int().iloc[:,0],
                'yhat_upper': pred.conf_int().iloc[:,1]
            })
            if plot:
                plt.figure(figsize=(10,6))
                plt.plot(series.index, series.values, label='history')
                plt.plot(out['ds'], out['yhat'], label='forecast')
                plt.fill_between(out['ds'], out['yhat_lower'], out['yhat_upper'], color='gray', alpha=0.2)
                plt.legend()
                plt.show()
            return out
    except Exception as e:
        print("ARIMA forecast failed:", e)

    # last fallback: naive last value repeat
    idx = pd.date_range(start=series.index[-1] + pd.Timedelta(1, unit=freq[0].upper()), periods=periods, freq=freq)
    yhat = np.repeat(series.iloc[-1], periods)
    out = pd.DataFrame({'ds': idx, 'yhat': yhat, 'yhat_lower': yhat, 'yhat_upper': yhat})
    if plot:
        plt.figure(figsize=(10,6))
        plt.plot(series.index, series.values, label='history')
        plt.plot(out['ds'], out['yhat'], label='naive forecast')
        plt.legend()
        plt.show()
    return out

def save_to_cache(df: pd.DataFrame, name: str):
    p = _cache_path(name)
    try:
        df.to_csv(p)
    except Exception as e:
        print('Could not save to cache:', e)
