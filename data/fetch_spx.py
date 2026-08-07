"""Fetch SPX options data (real or synthetic fallback).

Real data path uses the Polygon.io REST API (requires api_key).
The default path always returns synthetic data so the experiment runs
without any external credentials.
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta

from data.synthetic_surfaces import generate_daily_surfaces


# ---------------------------------------------------------------------------
# Polygon.io fetch (real data)
# ---------------------------------------------------------------------------

def fetch_spx_options(from_date, to_date, api_key=None):
    """Fetch SPX option quotes from Polygon.io.

    Parameters
    ----------
    from_date, to_date : str or date, range of trade dates.
    api_key            : Polygon.io API key.  If None the function returns an
                         empty DataFrame and the caller should fall back to
                         synthetic data.

    Returns
    -------
    pd.DataFrame with columns [date, strike, expiry, type, bid, ask, spot].
    """
    if api_key is None:
        return pd.DataFrame(
            columns=['date', 'strike', 'expiry', 'type', 'bid', 'ask', 'spot']
        )

    try:
        from polygon import RESTClient  # pip install polygon-api-client
    except ImportError:
        return pd.DataFrame(
            columns=['date', 'strike', 'expiry', 'type', 'bid', 'ask', 'spot']
        )

    client = RESTClient(api_key)
    records = []
    current = pd.Timestamp(from_date)
    end = pd.Timestamp(to_date)
    while current <= end:
        try:
            snapshot = client.get_snapshot_option_contract(
                underlying_asset='SPX',
                option_contract='',
                params={'date': current.strftime('%Y-%m-%d')},
            )
            for item in snapshot:
                records.append({
                    'date': current.date(),
                    'strike': item.details.strike_price,
                    'expiry': item.details.expiration_date,
                    'type': item.details.contract_type,
                    'bid': item.day.bid,
                    'ask': item.day.ask,
                    'spot': item.underlying_asset.price,
                })
        except Exception:
            pass
        current += timedelta(days=1)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Quote processing utilities
# ---------------------------------------------------------------------------

def compute_midquotes(df):
    """Add a 'mid' column = (bid + ask) / 2."""
    df = df.copy()
    df['mid'] = (df['bid'] + df['ask']) / 2.0
    return df


def infer_forwards_from_pcp(df):
    """Infer forward prices from put-call parity.

    For each (date, expiry) pair find the strike where call_mid ≈ put_mid
    and back out F = strike + call_mid - put_mid.

    Returns a DataFrame with columns [date, expiry, forward, discount].
    """
    records = []
    for (dt, expiry), grp in df.groupby(['date', 'expiry']):
        calls = grp[grp['type'] == 'call'].set_index('strike')['mid']
        puts = grp[grp['type'] == 'put'].set_index('strike')['mid']
        common = calls.index.intersection(puts.index)
        if len(common) == 0:
            continue
        diffs = (calls[common] - puts[common]).abs()
        K_star = diffs.idxmin()
        F = K_star + calls[K_star] - puts[K_star]
        tau = (pd.Timestamp(expiry) - pd.Timestamp(dt)).days / 365.0
        records.append({'date': dt, 'expiry': expiry, 'forward': F,
                        'tau': tau, 'discount': 1.0})
    return pd.DataFrame(records)


def convert_to_log_moneyness(df, forwards_df):
    """Add log-moneyness column k = log(K/F) to df.

    Parameters
    ----------
    df          : options DataFrame (must have 'strike', 'date', 'expiry').
    forwards_df : DataFrame from infer_forwards_from_pcp.

    Returns
    -------
    Merged DataFrame with additional column 'k'.
    """
    merged = df.merge(forwards_df[['date', 'expiry', 'forward']], on=['date', 'expiry'], how='left')
    merged['k'] = np.log(merged['strike'] / merged['forward'])
    return merged


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def load_or_synthetic(use_synthetic=True, n_days=500, seed=42):
    """Load SPX option surface panel, falling back to synthetic data.

    Parameters
    ----------
    use_synthetic : if True (default) always return synthetic data.
    n_days        : number of trading days to generate (synthetic mode).
    seed          : RNG seed.

    Returns
    -------
    dict with keys dates, surfaces, metadata (same schema as
    generate_daily_surfaces).
    """
    if not use_synthetic:
        raise NotImplementedError(
            "Real SPX fetch requires a Polygon.io API key.  "
            "Call with use_synthetic=True or pass api_key to fetch_spx_options."
        )
    return generate_daily_surfaces(n_days=n_days, seed=seed, regime='calm')
