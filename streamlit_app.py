# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
from pytrends_utils import (
    fetch_interest_over_time, fetch_interest_by_region, plot_trends,
    plot_country_choropleth, get_related_queries, safe_decompose, forecast_series
)
import plotly.express as px

st.set_page_config(layout="wide", page_title="Google Trends Explorer")

st.title("Google Trends Explorer")

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    keywords_input = st.text_input("Keywords (comma separated)", value="cloud computing, ai")
    timeframe = st.selectbox("Timeframe", options=['today 12-m', 'today 5-y', 'today 3-m', 'today 1-m', 'all'], index=1)
    geo = st.text_input("Geo (empty for global, e.g., IN, US)", value="")
    gprop = st.selectbox("Property", options=["", "youtube", "images", "news", "froogle", "google"], index=0)
    use_cache = st.checkbox("Use cache", value=True)
    forecast_days = st.number_input("Forecast days", min_value=7, max_value=365, value=90, step=7)

keywords = [k.strip() for k in keywords_input.split(",") if k.strip()]

if st.button("Fetch & Analyze"):
    st.info("Fetching data — this may take a few seconds for multiple keywords. Results are cached.")
    try:
        df = fetch_interest_over_time(keywords, timeframe=timeframe, geo=geo, gprop=gprop, use_cache=use_cache)
        st.success("Fetched!")
    except Exception as e:
        st.error(f"Failed to fetch: {e}")
        st.stop()

    # MAIN LAYOUT: 2 columns
    c1, c2 = st.columns([2,1])

    with c1:
        st.subheader("Trends Over Time")
        fig = plot_trends(df, keywords=keywords, title=" / ".join(keywords))
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Moving average (first keyword)")
        k = keywords[0]
        series = df[k].dropna()
        ma_fig = px.line(x=series.index, y=series.values, labels={'x':'Date','y':'Interest'}, title=f"{k} - raw & smoothed")
        ma_fig.add_scatter(x=series.index, y=series.rolling(window=7, min_periods=1).mean(), mode='lines', name='7-day MA')
        st.plotly_chart(ma_fig, use_container_width=True)

        st.subheader("Seasonal Decomposition / Anomalies")
        try:
            dec = safe_decompose(series, plot=False)
            # display the trend/seasonal/resid as small plotly figures
            if dec['trend'] is not None:
                fig_trend = px.line(x=dec['trend'].index, y=dec['trend'].values, labels={'x':'Date','y':'Trend'}, title='Trend')
                st.plotly_chart(fig_trend, use_container_width=True)
            if dec['seasonal'] is not None:
                fig_seasonal = px.line(x=dec['seasonal'].index, y=dec['seasonal'].values, labels={'x':'Date','y':'Seasonal'}, title='Seasonal')
                st.plotly_chart(fig_seasonal, use_container_width=True)
            if dec['resid'] is not None:
                fig_resid = px.line(x=dec['resid'].index, y=dec['resid'].values, labels={'x':'Date','y':'Residuals'}, title='Residuals')
                st.plotly_chart(fig_resid, use_container_width=True)
        except Exception as e:
            st.warning(f"Decomposition failed: {e}")

        st.subheader("Forecast (first keyword)")
        try:
            forecast_df = forecast_series(series, periods=forecast_days, model='prophet', plot=False)
            if forecast_df is not None:
                # show plotly forecast
                if 'yhat' in forecast_df.columns:
                    figf = px.line(forecast_df, x='ds', y='yhat', title='Forecast')
                    st.plotly_chart(figf, use_container_width=True)
                    st.download_button("Download forecast CSV", forecast_df.to_csv(index=False), file_name="forecast.csv")
        except Exception as e:
            st.warning(f"Forecast failed or Prophet not available: {e}")

    with c2:
        st.subheader("Top Regions")
        try:
            region_df = fetch_interest_by_region(keywords[0], timeframe=timeframe, geo=geo, use_cache=use_cache)
            if not region_df.empty:
                st.dataframe(region_df.sort_values(by=keywords[0], ascending=False).head(20))
                fig_map = plot_country_choropleth(region_df, keyword=keywords[0], top_n=200)
                st.plotly_chart(fig_map, use_container_width=True)
        except Exception as e:
            st.warning(f"Region fetch failed: {e}")

        st.subheader("Related Queries")
        rq = get_related_queries(keywords[0], timeframe=timeframe, geo=geo)
        if isinstance(rq, dict):
            if 'top' in rq and rq['top'] is not None:
                st.markdown("**Top related queries**")
                st.dataframe(rq['top'].head(20))
            if 'rising' in rq and rq['rising'] is not None:
                st.markdown("**Rising queries**")
                st.dataframe(rq['rising'].head(20))

        st.subheader("Quick Insights")
        try:
            top_countries = region_df[keywords[0]].sort_values(ascending=False).head(5)
            st.write("Top countries:", top_countries.to_dict())
            # trend direction
            slope = None
            if len(series) > 1:
                slope = np.polyfit(np.arange(len(series)), series.values, 1)[0]
            if slope is not None:
                st.write("Trend slope (approx):", float(slope))
                if slope > 0:
                    st.success("Overall direction: upward")
                else:
                    st.info("Overall direction: flat/downward")
        except Exception as e:
            st.write("Could not compute quick insights:", e)

    # bottom area: export raw CSVs
    st.markdown("---")
    if st.button("Export CSVs"):
        st.download_button("Download trends CSV", df.to_csv(), file_name="trends_interest_over_time.csv")
        if 'region_df' in locals() and region_df is not None:
            st.download_button("Download regions CSV", region_df.to_csv(), file_name="trends_regions.csv")
