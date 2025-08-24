# Earthquake Nowcasting — Scientifically Honest Streamlit App
# ------------------------------------------------------------
# Features
# - Map to pick a location (click or enter lat/lon)
# - Pulls USGS catalog data (free, no API key)
# - Estimates magnitude of completeness (Mc) via MAXC (mode-based) method
# - Computes Gutenberg–Richter a, b and time-independent Poisson probabilities
#   P(M ≥ M0 in Δt) for common thresholds/time windows
# - Optional simple Gardner–Knopoff declustering (approximate)
# - Computes a toy Earthquake Potential Score (EPS) based on small-event counts since last large event
# - "Advanced Info" expander shows data, parameter estimates, and formulas used
# - Optional quick backtest (rolling hindcasts) for calibration (can be slow)
#
# Notes
# - This app does NOT predict exact times or magnitudes and makes no ±5% accuracy claims.
# - Outputs are probabilistic and depend on catalog completeness and model assumptions.
# - USGS fair use: avoid excessive automated querying; this app caches results.
#
# Requirements (install):
#   pip install streamlit folium streamlit-folium requests pandas numpy
#
# Run:
#   streamlit run earthquake-nowcasting-app.py

import math
import time
import json
import requests
import datetime as dt
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium

# ------------------------------
# Utility functions
# ------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlmb/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

@dataclass
class EQEvent:
    time: dt.datetime
    lat: float
    lon: float
    depth_km: Optional[float]
    mag: Optional[float]

# ------------------------------
# USGS Catalog Query
# ------------------------------

@st.cache_data(show_spinner=False, ttl=3600)
def fetch_usgs_catalog(lat: float, lon: float, radius_km: float, start: dt.date, end: dt.date,
                       minmag: float = 2.5, order_asc: bool = True, limit: int = 20000) -> pd.DataFrame:
    """Fetch events from USGS FDSN service. Returns DataFrame with utc time, lat, lon, depth_km, mag.
    Notes: USGS may cap responses at `limit`; we warn if count == limit.
    """
    order = "time-asc" if order_asc else "time"
    url = (
        "https://earthquake.usgs.gov/fdsnws/event/1/query"
        f"?format=geojson&starttime={start}&endtime={end}"
        f"&latitude={lat}&longitude={lon}&maxradiuskm={radius_km}"
        f"&minmagnitude={minmag}&orderby={order}&limit={limit}"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    feats = data.get("features", [])
    rows = []
    for f in feats:
        p = f.get("properties", {})
        g = f.get("geometry", {})
        coords = g.get("coordinates", [None, None, None])
        t_ms = p.get("time")
        mag = p.get("mag")
        if t_ms is None:
            continue
        try:
            t = dt.datetime.utcfromtimestamp(t_ms / 1000.0)
        except Exception:
            continue
        lat_, lon_, depth_ = None, None, None
        if isinstance(coords, list) and len(coords) >= 2:
            lon_, lat_ = coords[0], coords[1]
            if len(coords) >= 3:
                depth_ = coords[2]
        rows.append({
            "time": t,
            "lat": lat_,
            "lon": lon_,
            "depth_km": depth_,
            "mag": mag,
        })

    df = pd.DataFrame(rows)

    # Warn if we may be truncated
    try:
        meta_count = data.get("metadata", {}).get("count", None)
        if meta_count is not None and meta_count >= limit:
            st.warning(
                "USGS returned the maximum number of events for this query. "
                "Results may be truncated; consider narrowing time range, increasing min magnitude, or reducing radius."
            )
    except Exception:
        pass

    return df

# ------------------------------
# Completeness (Mc), a-b values, EPS
# ------------------------------

def estimate_mc_maxc(mags: np.ndarray, bin_width: float = 0.1, add_offset: float = 0.2) -> Optional[float]:
    """Estimate magnitude of completeness using MAXC (mode of noncumulative histogram) + small offset.
    Returns None if insufficient data.
    """
    mags = mags[~np.isnan(mags)]
    if mags.size < 50:
        return None
    m_min, m_max = np.min(mags), np.max(mags)
    if not np.isfinite(m_min) or not np.isfinite(m_max) or m_min == m_max:
        return None
    bins = np.arange(np.floor(m_min*10)/10 - bin_width, np.ceil(m_max*10)/10 + 2*bin_width, bin_width)
    hist, edges = np.histogram(mags, bins=bins)
    if hist.size == 0:
        return None
    k = int(np.argmax(hist))
    mc = (edges[k] + edges[k+1]) / 2.0 + add_offset
    return float(np.round(mc, 2))


def aki_utsu_b_value(mags: np.ndarray, mc: float, bin_width: float = 0.1) -> Optional[float]:
    """Aki–Utsu MLE for b-value: b = 1 / (ln(10) * (mean(M) - (Mc - dM/2)))."""
    mags = mags[~np.isnan(mags)]
    mags = mags[mags >= mc]
    if mags.size < 25:
        return None
    mean_m = np.mean(mags)
    denom = (mean_m - (mc - bin_width/2.0))
    if denom <= 0:
        return None
    b = 1.0 / (np.log(10.0) * denom)
    return float(b)


def a_value_from_rate(mags: np.ndarray, mc: float, b: float, times: np.ndarray) -> Optional[float]:
    """Compute Gutenberg–Richter a-value from counts above Mc and catalog duration.
    a defined by log10 N = a - b M, with N as yearly rate.
    """
    mags = mags[~np.isnan(mags)]
    sel = mags >= mc
    N = int(np.sum(sel))
    if N <= 0 or b is None:
        return None
    tspan_years = (times.max() - times.min()) / np.timedelta64(1, 'D') / 365.25
    if not np.isfinite(tspan_years) or tspan_years <= 0:
        return None
    rate_per_year = N / tspan_years
    a = np.log10(rate_per_year) + b * mc
    return float(a)


def poisson_prob(lambda_per_year: float, dt_days: float) -> float:
    """Probability of ≥1 event in Δt under Poisson: 1 - exp(-λ Δt)."""
    if lambda_per_year is None or lambda_per_year < 0:
        return float('nan')
    dt_years = dt_days / 365.25
    return float(1.0 - math.exp(-lambda_per_year * dt_years))


def rate_for_threshold(a: float, b: float, M0: float) -> float:
    """Yearly rate for M ≥ M0 from GR: λ = 10^(a - b M0)."""
    return float(10 ** (a - b * M0))


def compute_eps(df: pd.DataFrame, m_large: float, m_small: float) -> Tuple[Optional[float], Optional[dt.datetime], int, List[int]]:
    """Toy EPS: quantile of small-event count since the last large event vs historical intervals.
    Returns (eps, last_large_time, count_since, interval_counts_list)
    """
    d = df.dropna(subset=["mag", "time"]).sort_values("time")
    large = d[d["mag"] >= m_large]
    if large.empty:
        return None, None, 0, []
    last_large_time = large["time"].max()
    small_since = d[(d["mag"] >= m_small) & (d["time"] > last_large_time)]
    count_since = int(small_since.shape[0])

    # Historical intervals
    counts = []
    lt = large["time"].values
    for i in range(1, len(lt)):
        t0 = pd.to_datetime(lt[i-1])
        t1 = pd.to_datetime(lt[i])
        n_small = d[(d["time"] > t0) & (d["time"] <= t1) & (d["mag"] >= m_small)].shape[0]
        counts.append(int(n_small))

    if len(counts) == 0:
        return None, last_large_time, count_since, []

    # EPS as empirical CDF position
    eps = np.sum(np.array(counts) <= count_since) / len(counts)
    return float(eps), last_large_time, count_since, counts

# ------------------------------
# Simple Gardner–Knopoff declustering (approx)
# ------------------------------

# Very rough windows (time in days, distance in km) by magnitude band
GK_WINDOWS = [
    # (M_low, M_high, time_days, space_km)
    (2.0, 3.0,  1.0, 10.0),
    (3.0, 4.0,  3.0, 15.0),
    (4.0, 5.0, 10.0, 25.0),
    (5.0, 6.0, 30.0, 40.0),
    (6.0, 7.0, 60.0, 60.0),
    (7.0, 10.0, 120.0, 80.0),
]


def gk_window(m: float) -> Tuple[float, float]:
    for lo, hi, td, sd in GK_WINDOWS:
        if lo <= m < hi:
            return td, sd
    return 1.0, 10.0


def decluster_gk(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["time", "mag", "lat", "lon"]).sort_values("time").copy()
    keep_mask = np.ones(len(d), dtype=bool)
    events = d.to_dict("records")
    # Process sequentially: an event is considered aftershock if it falls within the window of a prior larger event
    for i in range(len(events)):
        if not keep_mask[i]:
            continue
        ei = events[i]
        mi = ei["mag"]
        if mi is None or not np.isfinite(mi):
            continue
        td, sd = gk_window(mi)
        t_end = ei["time"] + dt.timedelta(days=td)
        for j in range(i+1, len(events)):
            if not keep_mask[j]:
                continue
            ej = events[j]
            if ej["time"] > t_end:
                break
            dist = haversine_km(ei["lat"], ei["lon"], ej["lat"], ej["lon"]) if None not in (ei["lat"], ei["lon"], ej["lat"], ej["lon"]) else 1e9
            if dist <= sd:
                # Mark j as aftershock if its magnitude is smaller or equal
                if ej["mag"] is None or mi >= ej["mag"]:
                    keep_mask[j] = False
    return d.loc[keep_mask].reset_index(drop=True)

# ------------------------------
# Streamlit UI
# ------------------------------

st.set_page_config(page_title="Earthquake Nowcasting (Honest)", layout="wide")

st.title("🌍 Earthquake Nowcasting — Honest, Probabilistic")
st.caption("Uses USGS catalog, completeness estimation, and Gutenberg–Richter to compute time-independent probabilities. Optional declustering and an EPS-style progress metric are provided. This is not deterministic prediction.")

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    default_location = [34.05, -118.25]  # Los Angeles
    st.write("Pick a point on the map or enter coordinates.")
    lat_in = st.number_input("Latitude", value=float(default_location[0]), format="%.6f")
    lon_in = st.number_input("Longitude", value=float(default_location[1]), format="%.6f")

    radius_km = st.slider("Search radius (km)", 50, 500, 200, step=10)
    years = st.slider("Catalog lookback (years)", 5, 50, 30, step=5)

    minmag_query = st.selectbox("Min magnitude to query (lower gets more data, slower)", [1.0, 1.5, 2.0, 2.5, 3.0], index=3)

    completeness_mode = st.selectbox("Completeness (Mc)", ["Auto (MAXC)", "Manual"], index=0)
    mc_manual = st.number_input("Manual Mc (used if Manual selected)", value=3.0, format="%.2f")

    do_decluster = st.checkbox("Apply simple declustering (Gardner–Knopoff)", value=False)

    thresholds = st.multiselect("Magnitude thresholds M₀", [4.5, 5.0, 5.5, 6.0, 6.5, 7.0], default=[5.0, 6.0, 7.0])
    windows = st.multiselect("Time windows (days)", [7, 30, 90, 365], default=[30, 90, 365])

    do_backtest = st.checkbox("Run quick backtest (slower)", value=False)

# Map
col_map, col_out = st.columns([1.1, 1.3])

with col_map:
    st.subheader("Map")
    fmap = folium.Map(location=[lat_in, lon_in], zoom_start=5, tiles="CartoDB positron")
    folium.Marker([lat_in, lon_in], tooltip=f"Selected: {lat_in:.3f}, {lon_in:.3f}").add_to(fmap)
    map_event = st_folium(fmap, height=500, use_container_width=True)

    if map_event and map_event.get("last_clicked"):
        lat_in = float(map_event["last_clicked"]["lat"])
        lon_in = float(map_event["last_clicked"]["lng"])
        st.info(f"Using clicked location: {lat_in:.4f}, {lon_in:.4f}")

with col_out:
    st.subheader("Nowcasting Results")

    end_date = dt.datetime.now().date()
    start_date = (dt.datetime.now() - dt.timedelta(days=int(years*365.25))).date()

    with st.spinner("Fetching USGS catalog…"):
        df = fetch_usgs_catalog(lat_in, lon_in, radius_km, start_date, end_date, minmag=minmag_query)

    n_raw = df.shape[0]
    st.write(f"Catalog events fetched: **{n_raw}** (≥ M {minmag_query}, last {years} years within {radius_km} km)")

    if n_raw == 0:
        st.warning("No data; try increasing radius or decreasing min magnitude.")
        st.stop()

    df_proc = df.copy()
    if do_decluster:
        with st.spinner("Declustering (approx)…"):
            df_proc = decluster_gk(df_proc)
        st.write(f"After declustering: **{df_proc.shape[0]}** events")

    mags = df_proc["mag"].to_numpy(dtype=float)
    times = df_proc["time"].to_numpy()

    # Completeness
    if completeness_mode.startswith("Auto"):
        mc = estimate_mc_maxc(mags, bin_width=0.1, add_offset=0.2)
        mc_source = "Auto (MAXC + 0.2)"
    else:
        mc = float(mc_manual)
        mc_source = "Manual"

    if mc is None or not np.isfinite(mc):
        st.error("Could not estimate magnitude of completeness (Mc). Try Manual mode or query more data.")
        st.stop()

    # b and a
    b = aki_utsu_b_value(mags, mc, bin_width=0.1)
    if b is None:
        st.error("Insufficient data to estimate b-value above Mc. Try reducing Mc, enlarging radius, or increasing lookback.")
        st.stop()

    a = a_value_from_rate(mags, mc, b, times)
    if a is None:
        st.error("Could not compute a-value (rate); check data sufficiency.")
        st.stop()

    # Probability table
    prob_rows = []
    for M0 in sorted(thresholds):
        lam_year = rate_for_threshold(a, b, M0)
        for dt_days in sorted(windows):
            p = poisson_prob(lam_year, dt_days)
            prob_rows.append({"M≥": M0, "Window_days": dt_days, "Rate_per_year": lam_year, "Prob": p})

    prob_df = pd.DataFrame(prob_rows)
    st.dataframe(prob_df.style.format({"Rate_per_year": "{:.4f}", "Prob": "{:.3f}"}), use_container_width=True)

    # EPS (toy)
    m_large = max([m for m in thresholds if m >= 6.0] + [6.0])
    m_small = max(3.0, mc)
    eps, last_large_time, count_since, counts_hist = compute_eps(df_proc, m_large=m_large, m_small=m_small)

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated Mc", f"{mc:.2f}", mc_source)
    c2.metric("b-value (MLE)", f"{b:.2f}")
    if eps is not None:
        c3.metric("EPS (0-1)", f"{eps:.2f}")
    else:
        c3.metric("EPS (0-1)", "—")

    if last_large_time is not None:
        st.write(f"Last large event (M≥{m_large:.1f}) time: **{pd.to_datetime(last_large_time).strftime('%Y-%m-%d %H:%M UTC')}**. Small events since: **{count_since}** (≥ {m_small:.1f}).")
    else:
        st.info("No large events in catalog window; EPS not computed.")

    # Warnings / sufficiency
    issues = []
    n_above_mc = int(np.sum(mags >= mc))
    if n_above_mc < 50:
        issues.append("Few events above Mc (<50); estimates may be unstable.")
    if b < 0.6 or b > 1.6:
        issues.append("b-value is outside typical 0.6–1.6 range; check completeness or region definition.")
    if len(issues) > 0:
        st.warning("\n".join(issues))

    # Advanced Info
    with st.expander("Advanced Info — parameters, formulas, and data details"):
        st.markdown(
            f"""
            **Region:** within {radius_km} km of ({lat_in:.4f}, {lon_in:.4f})  
            **Catalog window:** {start_date} → {end_date}  
            **Queried min magnitude:** M≥{minmag_query:.1f}  
            **Declustering:** {'ON' if do_decluster else 'OFF'}  
            **Mc:** {mc:.2f} ({mc_source})  
            **b-value (Aki–Utsu MLE):** {b:.3f}  
            **a-value:** {a:.3f}  
            **Events ≥ Mc:** {n_above_mc}

            **Gutenberg–Richter model**: log₁₀ N = a − b M, where N is the **yearly rate** of events with magnitude ≥ M.  
            **Poisson probability** for ≥1 event in Δt days: *P* = 1 − exp(−λ Δt/365.25), with λ = 10^(a − b M₀).  

            **Mc (MAXC)**: Mc estimated as the center of the most populated magnitude bin (noncumulative histogram) plus a small offset (+0.2).  
            **b (Aki–Utsu, 1965)**: b = 1 / [ln(10) · (\bar{{M}} − (Mc − dM/2))].  

            **EPS (toy)**: Count of small events (≥ max(3.0, Mc)) since the last large event (≥ {m_large:.1f}); EPS is the empirical percentile of this count w.r.t. counts observed between historical large events.  

            **Caveats:**
            - Completeness varies by region/time. Low counts → high uncertainty.
            - Declustering here is approximate (Gardner–Knopoff-style windows).
            - This is a **time-independent** model; it ignores short-term triggering (aftershocks). For active sequences, consult official aftershock forecasts.
            - No guarantees of accuracy; this is for education and exploration.
            """
        )

        # Show small histogram near Mc
        try:
            import altair as alt
            mag_df = pd.DataFrame({"mag": mags})
            mag_chart = alt.Chart(mag_df).mark_bar().encode(
                x=alt.X("mag:Q", bin=alt.Bin(maxbins=60)),
                y="count()"
            ).properties(width=600, height=200, title="Magnitude histogram (queried events)")
            st.altair_chart(mag_chart, use_container_width=True)
        except Exception:
            pass

        st.write("Sample of catalog (first 20 rows):")
        st.dataframe(df_proc.head(20))

    # Optional backtest (quick)
    if do_backtest:
        st.markdown("---")
        st.subheader("Quick backtest (experimental)")
        st.caption("Rolling hindcasts using only past data at each step; monthly grid; may be noisy.")
        try:
            # Prepare monthly grid over last min(years, 10) years
            max_back_years = min(years, 10)
            start_bt = (pd.Timestamp(end_date) - pd.DateOffset(years=max_back_years)).to_pydatetime()
            grid = pd.date_range(start=start_bt, end=end_date, freq="30D")
            M0_bt = min(thresholds) if len(thresholds) else 5.0
            dt_bt = 90  # 90-day window
            records = []
            d_sorted = df_proc.sort_values("time")
            for t0 in grid[:-1]:
                t0 = pd.to_datetime(t0).to_pydatetime()
                # Training: prior 5 years
                t_train_start = t0 - dt.timedelta(days=int(5*365.25))
                train = d_sorted[(d_sorted["time"] >= t_train_start) & (d_sorted["time"] < t0)]
                if train.shape[0] < 50:
                    continue
                mags_tr = train["mag"].to_numpy(dtype=float)
                mc_tr = estimate_mc_maxc(mags_tr) or mc
                b_tr = aki_utsu_b_value(mags_tr, mc_tr) if mc_tr is not None else None
                if b_tr is None:
                    continue
                a_tr = a_value_from_rate(mags_tr, mc_tr, b_tr, train["time"].to_numpy())
                if a_tr is None:
                    continue
                lam = rate_for_threshold(a_tr, b_tr, M0_bt)
                p_pred = poisson_prob(lam, dt_bt)
                # Outcome: event in next dt_bt days?
                t1 = t0 + dt.timedelta(days=dt_bt)
                test = d_sorted[(d_sorted["time"] >= t0) & (d_sorted["time"] < t1) & (d_sorted["mag"] >= M0_bt)]
                y = 1 if not test.empty else 0
                records.append({"t": t0, "p": p_pred, "y": y})
            bt_df = pd.DataFrame(records)
            if bt_df.empty:
                st.info("Backtest produced no points (insufficient data).")
            else:
                brier = float(np.mean((bt_df["p"] - bt_df["y"])**2))
                st.write(f"Brier score (lower is better): **{brier:.3f}** for M≥{M0_bt:.1f}, Δt={dt_bt}d")
                # Reliability plot
                try:
                    import altair as alt
                    bins = np.linspace(0, 1, 6)
                    bt_df["bin"] = pd.cut(bt_df["p"], bins, include_lowest=True)
                    rel = bt_df.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "count")).reset_index()
                    rel_chart = alt.Chart(rel).mark_point(size=80).encode(
                        x=alt.X("pred:Q", title="Predicted probability"),
                        y=alt.Y("obs:Q", title="Observed frequency"),
                        size=alt.Size("n:Q", title="# cases")
                    ).properties(width=400, height=300, title="Reliability diagram")
                    diag = alt.Chart(pd.DataFrame({"x":[0,1],"y":[0,1]})).mark_line().encode(x="x", y="y")
                    st.altair_chart(rel_chart + diag, use_container_width=False)
                except Exception:
                    pass
        except Exception as e:
            st.error(f"Backtest error: {e}")

st.markdown(
    """
    ---
    **Disclaimers:**
    - This app provides **probabilistic** information based on catalog statistics; it does **not** predict specific earthquakes.
    - Data and model assumptions (completeness, declustering, GR linearity) materially affect outputs.
    - For active sequences, consult official **USGS aftershock forecasts** and local authorities.
    """
)
