"""QARM II - The Commodity Trader's Portfolio. Streamlit app.
Run locally from the repo root:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (ASSETS, ASSET_NAMES, N, COMMODITIES, PRESETS, EXCLUDE, SHARPE_BENCHMARK,
                        HEDGE_R2_MIN, client_benchmark)
from src.data import load
from src.estimation import extended_matrix, bonus_returns, bonus_scale, annual_bonus_change, ledoit_wolf_cc
from src.engine import implied_premia, tracking_error, risk_contributions, gaussian_es, erc, qp
from src.model import optimise, resampled, total_wealth_weights, hedgeability
from src.outside_check import pairs as house_pairs, correlations as house_correlations
from src.config import MAX_WEIGHT, CLASS_BOUNDS

BLUE, GREY, ORANGE, LIGHT = '#2a6fdb', '#9aa0a6', '#e8710a', '#e8eaed'
NAMES = [ASSET_NAMES[a] for a in ASSETS]
PALETTE = ['#1f4e9e', '#5b8def', '#a9c4f5', '#d9534f', '#f0a6a3', '#7e57c2', '#f5a623', '#c9a227', '#8d8d8d']
STRESS = {'2008 financial crisis': ('2008-06', '2009-02'), '2015-16 oil crash': ('2015-06', '2016-02'),
          'Covid crash 2020': ('2020-01', '2020-03'), '2022 inflation shock': ('2022-01', '2022-09'),
          'Calm year 2017': ('2017-01', '2017-12'), 'Calm year 2021': ('2021-01', '2021-12')}

st.set_page_config(page_title="The Commodity Trader's Portfolio", layout='wide')


# ------------------------------------------------------------------ cached computations
@st.cache_data
def data():
    return load()


@st.cache_data
def job_inputs(c):
    ret, rf, vol, reg = data()
    lr = np.log1p(ret)
    b = bonus_returns(vol[c]).reindex(ret.index)
    M, delta = extended_matrix(lr, b)
    regime = reg[c].dropna().iloc[-1]
    k = bonus_scale(vol[c], reg[c], regime)
    r2, hedge = hedgeability(M, c)
    return M, delta, regime, k, r2, hedge


@st.cache_data(show_spinner='Optimising...')
def recommend(c, h, te, use_resampling):
    M, *_, hedge = job_inputs(c)
    if use_resampling:
        mean, W = resampled(M, c, h, te, draws=100, hedge=hedge)
        return mean, np.percentile(W, 10, axis=0), np.percentile(W, 90, axis=0)
    w = optimise(M, c, h, te, hedge=hedge)
    return w, w, w


@st.cache_data
def wanted_te(c, h):
    """Tracking error the model would choose if the mandate did not cap it (no TE constraint)."""
    M, *_, hedge = job_inputs(c)
    w = optimise(M, c, h, te=None, hedge=hedge)
    return tracking_error(w, client_benchmark(c), M[:N, :N])


@st.cache_data
def r2_all():
    """Hedgeability R² for every commodity (same rule as the recommendation)."""
    return pd.Series({cc: job_inputs(cc)[4] for cc in COMMODITIES}).sort_values(ascending=False)


@st.cache_data
def house_data():
    ret, rf, vol, reg = data()
    return house_pairs(vol), house_correlations(vol)


@st.cache_data
def erc_portfolio(c):
    M, *_ = job_inputs(c)
    keep = [i for i, a in enumerate(ASSETS) if a not in EXCLUDE[c]]
    w = np.zeros(N)
    w[keep] = erc(M[np.ix_(keep, keep)])
    return w


@st.cache_data
def composition_map_engine(c, te):
    M, *_, hedge = job_inputs(c)
    grid = np.round(np.arange(0, 2.01, 0.1), 2)
    return grid, np.array([optimise(M, c, h, te, hedge=hedge) for h in grid])


@st.cache_data
def composition_map_free(c):
    """Textbook Markowitz: historical means, sample covariance, budget + long-only only."""
    ret, rf, *_ = data()
    keep = [i for i, a in enumerate(ASSETS) if a not in EXCLUDE[c]]
    ex = ret.sub(rf, axis=0).iloc[:, keep]
    S, mu = ex.cov().values * 12, ex.mean().values * 12
    out = []
    for g in np.geomspace(0.02, 2, 40):
        x = qp(S, g * mu, np.ones((1, len(mu))), np.array([1.0]), lb=np.zeros(len(mu)))
        if x is not None:
            w = np.zeros(N); w[keep] = x
            out.append((np.sqrt(x @ S @ x) * 100, w))
    out.sort(key=lambda t: t[0])
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


@st.cache_data
def backtest_file(c, preset):
    f = ROOT / 'results' / 'backtests' / f'{c}__{preset}.csv'
    return pd.read_csv(f, index_col=0, parse_dates=True) if f.exists() else None


@st.cache_data
def backtest_summary():
    return pd.read_csv(ROOT / 'results' / 'backtest_summary.csv')


def pct(x, d=1):
    return f'{x * 100:.{d}f}%'


# ------------------------------------------------------------------ sidebar: client inputs
st.sidebar.title('Client profile')
c = st.sidebar.selectbox('Commodity traded', COMMODITIES, index=0)
preset = st.sidebar.radio('Profile', list(PRESETS) + ['Custom'], index=1, horizontal=True)
if preset == 'Custom':
    W = st.sidebar.number_input('Wealth (USD)', 50_000, 50_000_000, 1_000_000, step=50_000)
    B = st.sidebar.number_input('Average annual bonus (USD)', 0, 20_000_000, 700_000, step=50_000)
else:
    W, B = PRESETS[preset]
    st.sidebar.write(f'Wealth **USD {W:,.0f}** · average bonus **USD {B:,.0f}**')
te = st.sidebar.slider('Tracking-error budget vs benchmark', 1.0, 5.0, 3.0, 0.5, format='%.1f%%') / 100
use_rs = st.sidebar.checkbox('Michaud resampling (LN3)', value=True,
                             help='100 simulated histories; the recommendation is the average portfolio.')
st.sidebar.caption('Data: monthly ETF returns and daily commodity futures, June 2007 to October 2026 '
                   '(Yahoo Finance). Salary is assumed riskless and left out.')

# ------------------------------------------------------------------ core computations
ret, rf, vol, reg = data()
M, delta, regime, k, r2, hedge = job_inputs(c)
S = M[:N, :N]
exp_bonus = B * k
h = exp_bonus / W
wF, wB = total_wealth_weights(W, exp_bonus)
bench = client_benchmark(c)
pi, gamma = implied_premia(S, bench, SHARPE_BENCHMARK)
x, lo10, hi90 = recommend(c, round(h, 3), te, use_rs)
w_erc = erc_portfolio(c)
mu_ext = np.r_[pi, 0.0]


def tw_stats(port):
    y = np.r_[wF * port, wB]
    sig = np.sqrt(y @ M @ y)
    es, _ = gaussian_es(y, M, mu_ext)
    _, _, rcs = risk_contributions(y, M)
    return sig, es, rcs


sig_b, es_b, rc_b = tw_stats(bench)
sig_x, es_x, rc_x = tw_stats(x)
sig_e, es_e, rc_e = tw_stats(w_erc)

st.title("The Commodity Trader's Portfolio")
st.markdown('> *Your job pays you when markets crash. You don\'t need to pay for that insurance twice.*')
st.markdown(f"**{c} trader** · wealth USD {W:,.0f} · expected bonus next year USD {exp_bonus:,.0f} "
            f"· current volatility regime: **{regime}**")

tabs = st.tabs(['1 · Profile', '2 · Your job, your risk', '3 · Recommended portfolio',
                '4 · What we tried', '5 · Evidence'])

# ------------------------------------------------------------------ tab 1: profile
with tabs[0]:
    a, b_, c_, d_ = st.columns(4)
    a.metric('Total wealth (portfolio + bonus)', f'USD {W + exp_bonus:,.0f}')
    b_.metric('Bonus share of total wealth', pct(wB, 0))
    c_.metric(f'{c} volatility regime', regime.capitalize())
    d_.metric('Expected bonus vs average', f'{(k - 1) * 100:+.0f}%')
    st.markdown(
        f"Your bonus is assumed proportional to the average realised volatility of **{c}** over the year. "
        f"Volatility is currently **{regime}** (above or below its past median), so next year's expected "
        f"bonus is **{(k - 1) * 100:+.0f}%** versus your average.")
    v = vol[c].dropna().loc['2005':]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v.index, y=v * 100, name='Monthly realised volatility', line=dict(color=LIGHT)))
    fig.add_trace(go.Scatter(x=v.index, y=v.rolling(12).mean() * 100, name='12-month average (drives the bonus)',
                             line=dict(color=BLUE, width=2.5)))
    fig.add_trace(go.Scatter(x=v.index, y=v.expanding(36).median() * 100, name='Past median (regime threshold)',
                             line=dict(color=GREY, dash='dash')))
    fig.update_layout(height=400, yaxis_title='Annualised volatility, %', margin=dict(t=50, b=10),
                      legend=dict(orientation='h', y=-0.12), title=f'{c} futures volatility')
    st.plotly_chart(fig, width='stretch')

    q1, q2 = st.columns(2)
    with q1:
        st.markdown('**Your question**')
        st.markdown("*\"My bank gives me the same balanced portfolio as everyone else. Is that right for someone "
                    "whose income depends on commodity markets?\"*")
        st.markdown('**Our answer in one line:** a trader earns most when markets move a lot, which is in crises. '
                    'Your job already insures you against crashes, so you need less crash insurance (Treasuries) '
                    'in your portfolio, and can hold more growth assets without more total risk.')
    with q2:
        st.markdown('**Your constraints**')
        excl0 = ', '.join(ASSET_NAMES[a] for a in EXCLUDE[c])
        bounds = ' · '.join(f'{k_} {lo * 100:.0f}–{hi * 100:.0f}%' for k_, (lo, hi) in CLASS_BOUNDS.items())
        st.markdown(f"- **Compliance:** nothing that contains the commodity you trade (excluded: {excl0}).\n"
                    f"- **Long-only**, at most {MAX_WEIGHT * 100:.0f}% per asset.\n"
                    f"- **Asset classes:** {bounds}.\n"
                    f"- **Mandate:** tracking error at most {te * 100:.1f}% versus the bank's standard portfolio.")

# ------------------------------------------------------------------ tab 2: job risk
with tabs[1]:
    yb = annual_bonus_change(vol[c]).loc[2008:2025]
    spy = ((1 + ret['SPY']).groupby(ret.index.year).prod() - 1).loc[2008:2025] * 100
    corr = yb.corr(spy)
    if hedge and corr < 0:
        st.subheader(f'Your bonus pays in crises: correlation with US equities {corr:.2f} (calendar years)')
    elif hedge:
        st.subheader(f'Your bonus moves with markets: correlation with US equities {corr:.2f} (calendar years)')
    else:
        st.subheader(f'Your bonus barely follows markets: correlation with US equities {corr:.2f} (calendar years)')
    fig = go.Figure()
    fig.add_bar(x=yb.index, y=yb.values, name=f'Bonus proxy ({c} volatility), % change', marker_color=BLUE)
    fig.add_bar(x=spy.index, y=spy.values, name='US equities (SPY), % return', marker_color=GREY)
    for y_ in spy.index[spy < 0]:
        fig.add_vrect(x0=y_ - .5, x1=y_ + .5, fillcolor=LIGHT, opacity=.5, line_width=0, layer='below')
    fig.update_layout(barmode='group', height=380, margin=dict(t=10, b=10), legend=dict(orientation='h', y=1.12),
                      yaxis_title='%', xaxis=dict(dtick=1))
    st.plotly_chart(fig, width='stretch')
    st.caption('Shaded: years in which US equities fell.')

    st.metric('Hedgeability: share of your bonus explained by the investable assets (R²)', pct(r2, 0),
              help=f'R² = σ_B′ Σ⁻¹ σ_B / σ_B², the regression of your bonus on the assets you may hold. '
                   f'Below {HEDGE_R2_MIN:.0%} the model does not try to hedge your job.')
    if hedge:
        st.success(f'Markets explain {pct(r2, 0)} of your bonus: there is something to hedge, and the model uses it.')
    else:
        st.warning(f'Markets explain only {pct(r2, 0)} of your bonus (threshold {HEDGE_R2_MIN:.0%}). It is driven '
                   f'mostly by {c}-specific factors (weather, storage, supply), so the estimated links with the '
                   f'assets are mostly noise. **The model does not try to hedge your job: the recommendation stays '
                   f'on the standard portfolio.**')

    with st.expander('Is the bonus assumption realistic? Check with real trading-house profits', expanded=False):
        hp, hc = house_data()
        e1, e2 = st.columns([3, 2])
        with e1:
            fh = go.Figure()
            for name_, colr in [('Trafigura net profit', BLUE), ('Glencore marketing EBIT', ORANGE)]:
                d_ = hp[hp.house == name_]
                lab = d_['year'].where(d_['year'].isin([2015, 2016, 2020, 2022, 2023])).astype('Int64').astype(str).replace('<NA>', '')
                fh.add_trace(go.Scatter(x=d_['vol'], y=d_['profit'], mode='markers+text', name=name_,
                                        text=lab, textposition='top center',
                                        marker=dict(size=10, color=colr)))
            fh.update_layout(height=380, margin=dict(t=10, b=10), legend=dict(orientation='h', y=1.12),
                             xaxis_title='Energy & metals volatility, % (year average)', yaxis_title='USD bn a year')
            st.plotly_chart(fh, width='stretch')
        with e2:
            st.table(hc[['profits', 'volatility', 'r (logs)', 'p-value']].rename(
                columns={'profits': 'Profits', 'volatility': 'vs volatility of', 'r (logs)': 'r', 'p-value': 'p'})
                .set_index('Profits').style.format({'r': '{:.2f}', 'p': '{:.2f}'}))
            st.markdown('Bonus pools follow profits. Profits rise with turbulence across **energy and metals** '
                        '(r ≈ 0.6; record years 2020 and 2022; Vitol doubled average staff pay in 2022), but only '
                        'weakly with **oil volatility alone**: the 2015–16 oil crash was volatile while profits '
                        'stayed flat. The direction of the assumption holds; its exact strength is uncertain.')
        st.caption('Sources: Trafigura annual reports (FY to September); Glencore preliminary results (Marketing '
                   'Adjusted EBIT); Vitol: Bloomberg, July 2023. Data in data/external/trading_houses.csv.')

    col1, col2 = st.columns(2)
    with col1:
        cb = M[:N, N] / np.sqrt(np.diag(S) * M[N, N])
        f2 = go.Figure(go.Bar(x=cb, y=NAMES, orientation='h',
                              marker_color=[BLUE if v < 0 else GREY for v in cb]))
        f2.update_layout(title='Correlation with your bonus (12-month changes)',
                         height=380, margin=dict(t=40, b=10), xaxis_range=[-1, 1], yaxis=dict(autorange='reversed'))
        st.plotly_chart(f2, width='stretch')
        st.caption('Negative = the asset falls when your bonus rises: it diversifies your job risk.')
    with col2:
        f3 = go.Figure(go.Bar(x=rc_b * 100, y=NAMES + ['Your bonus'], orientation='h',
                              marker_color=[GREY] * N + [ORANGE]))
        f3.update_layout(title='Risk contributions, standard portfolio (LN5), %',
                         height=380, margin=dict(t=40, b=10), yaxis=dict(autorange='reversed'))
        st.plotly_chart(f3, width='stretch')
        st.caption(f'Your bonus accounts for {rc_b[-1] * 100:.0f}% of the risk of your total wealth.')

# ------------------------------------------------------------------ tab 3: recommendation
with tabs[2]:
    te_x = tracking_error(x, bench, S)
    ir = (x - bench) @ pi / te_x if te_x > 1e-6 else 0.0
    st.subheader('Recommended portfolio vs the bank\'s standard portfolio')
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Expected excess return (implied, LN4)', pct(x @ pi, 2), f'{(x - bench) @ pi * 100:+.2f} pp')
    m2.metric('Portfolio volatility', pct(np.sqrt(x @ S @ x)), f'{(np.sqrt(x @ S @ x) - np.sqrt(bench @ S @ bench)) * 100:+.1f} pp', delta_color='off')
    m3.metric('Total-wealth volatility (1 year)', pct(sig_x), f'{(sig_x - sig_b) * 100:+.1f} pp', delta_color='inverse')
    m4.metric('TE / information ratio (LN2)', f'{te_x * 100:.1f}% / {ir:.2f}')

    fig = go.Figure()
    fig.add_bar(x=NAMES, y=bench * 100, name='Standard portfolio (benchmark)', marker_color=GREY)
    err = dict(type='data', symmetric=False, array=(hi90 - x) * 100, arrayminus=(x - lo10) * 100,
               color='#555') if use_rs else None
    fig.add_bar(x=NAMES, y=x * 100, name='Recommended', marker_color=BLUE, error_y=err)
    fig.add_bar(x=NAMES, y=w_erc * 100, name='ERC (LN5, for comparison)', marker_color=LIGHT)
    fig.update_layout(barmode='group', height=420, yaxis_title='Weight, %', margin=dict(t=10, b=10),
                      legend=dict(orientation='h', y=1.12))
    st.plotly_chart(fig, width='stretch')
    if use_rs:
        st.caption('Error bars: 10th to 90th percentile of the weights across the Michaud resampling draws.')
    if hedge:
        te_w = wanted_te(c, round(h, 3))
        if te_w > te + 1e-4:
            st.info(f'Without the mandate, the model would deviate by **{te_w * 100:.1f}%** of tracking error. '
                    f'The bank caps it at **{te * 100:.1f}%**, so the cap binds: other profiles whose wanted deviation '
                    f'is also above the cap get the same weights. The profile then changes the total risk shown on '
                    f'the right, not the portfolio.')
        else:
            st.caption(f'Wanted tracking error {te_w * 100:.1f}%, below the {te * 100:.1f}% cap: the profile drives the weights.')
    else:
        st.caption('Bonus treated as unhedgeable (R² below threshold): recommendation = standard portfolio.')

    col1, col2 = st.columns([3, 2])
    with col1:
        tbl = pd.DataFrame({'Benchmark %': bench * 100, 'Recommended %': x * 100,
                            'Active %': (x - bench) * 100, 'ERC %': w_erc * 100,
                            'Implied premium %': pi * 100}, index=NAMES)
        st.dataframe(tbl.style.format('{:.1f}'), width='stretch')
        excl = ', '.join(ASSET_NAMES[a] for a in EXCLUDE[c])
        st.caption(f'Compliance exclusion for a {c} trader: {excl} (contains the commodity he trades).')
    with col2:
        risk = pd.DataFrame({
            'Benchmark': [sig_b * 100, es_b * 100, rc_b[-1] * 100],
            'Recommended': [sig_x * 100, es_x * 100, rc_x[-1] * 100],
            'ERC': [sig_e * 100, es_e * 100, rc_e[-1] * 100]},
            index=['Total-wealth volatility %', 'Total-wealth Gaussian ES 95% (LN6) %', 'Bonus share of total risk %'])
        st.dataframe(risk.style.format('{:.1f}'), width='stretch')
        st.caption('Total wealth = portfolio + expected bonus, one-year horizon.')

    st.subheader('Two guardrails')
    g1, g2 = st.columns(2)
    with g1:
        r2s = r2_all()
        fr = go.Figure(go.Bar(x=r2s.values * 100, y=r2s.index, orientation='h',
                              marker_color=[(BLUE if v >= HEDGE_R2_MIN else ORANGE) if k_ != c else '#1b1b1b'
                                            for k_, v in r2s.items()]))
        fr.add_vline(x=HEDGE_R2_MIN * 100, line_dash='dash', line_color='#333',
                     annotation_text=f'threshold {HEDGE_R2_MIN:.0%}', annotation_position='bottom right')
        fr.update_layout(title='1 · Hedgeability R² by commodity (yours in black)', height=420,
                         margin=dict(t=40, b=10), xaxis_title='Share of the bonus explained by markets, %',
                         yaxis=dict(autorange='reversed'))
        st.plotly_chart(fr, width='stretch')
        st.caption('Blue: hedged. Orange: markets explain too little of the bonus, so the recommendation stays on '
                   'the standard portfolio: when the job risk cannot be hedged with markets, we do less.')
    with g2:
        rows_te = []
        for p_, (W_, B_) in PRESETS.items():
            h_ = B_ * k / W_
            tw = wanted_te(c, round(h_, 3)) if hedge else 0.0
            rows_te.append({'Profile': p_, 'Bonus / wealth': f'{h_:.2f}',
                            'Wanted TE %': f'{tw * 100:.1f}', 'Cap %': f'{te * 100:.1f}',
                            'Cap binds?': 'yes' if tw > te + 1e-4 else 'no'})
        st.markdown(f'**2 · The bank\'s tracking-error cap ({te * 100:.1f}%)**')
        st.dataframe(pd.DataFrame(rows_te).set_index('Profile'), width='stretch')
        st.caption('Wanted TE = how far the model would move without the mandate. Profiles whose wanted TE is '
                   'above the cap all stop at the cap and get the same weights; the profile then changes total '
                   'risk, not the portfolio. Try Coffee or Wheat with the Senior profile: the cap no longer binds.')

    with st.expander('How the recommendation is computed (course methods only)'):
        st.markdown(
            "1. **Covariances** (LN3): Ledoit-Wolf shrinkage towards constant correlation, plus a bonus row "
            "estimated on 12-month changes (the bonus is paid yearly).\n"
            "2. **Expected returns** (LN4): implied premia of the benchmark, Sharpe 0.30.\n"
            "3. **Optimisation** (LN3): the gamma-problem on 10 assets (9 asset classes + the bonus), the bonus "
            "weight fixed by an equality constraint.\n"
            "4. **Constraints** (LN2, LN3): long-only, max 40% per asset, asset-class bounds, exclusions, "
            "tracking error vs benchmark.\n"
            "5. **Robustness** (LN3): Michaud resampling.")
        st.latex(r"\min_{z=(x,h)} \tfrac12 z^\top M z - z^\top R \;\Longleftrightarrow\; "
                 r"\min_x \tfrac12 x^\top\Sigma x - x^\top(\gamma\tilde\pi - h\,\sigma_B)")
        st.markdown(f'Here h = expected bonus / wealth = **{h:.2f}**, Ledoit-Wolf intensity = **{delta:.2f}**, '
                    f'hedgeability R² = **{r2:.2f}** (rule: hedge only if R² ≥ {HEDGE_R2_MIN:.2f}).')
        st.markdown('6. **Check** (labs): the same problem solved with `scipy.optimize.minimize` (SLSQP), as in the '
                    'course labs, gives the same weights; see `tests/test_scipy_crosscheck.py`.')

# ------------------------------------------------------------------ tab 4: why not plain Markowitz
with tabs[3]:
    st.subheader('What we tried, what failed, and what we checked')
    tried = pd.DataFrame([
        ['"Hedge the bonus": minimise total risk', 'Total risk unchanged (±0.1 pp)',
         'Premise was backwards: the bonus already pays in crises'],
        ['Regime views in Black-Litterman (LN4)', 'Sharpe 0.67 vs 0.72, 14% monthly turnover',
         'Regime views are noise (LN3 stability)'],
        ['Free Markowitz on 9 assets (LN1)', 'Same corner portfolio for every client',
         'Instability (LN3): fixed by the TE budget and resampling (charts below)'],
        ['Equal risk contribution (LN5)', 'Worse than the benchmark',
         'Fills up with safe bonds, the crash insurance the job already provides'],
        ['Check: same problem with scipy, as in the labs', 'Same weights within 0.1 pp',
         'The engine is the course optimisation, solved with cvxpy'],
    ], columns=['Attempt', 'What happened', 'What we learned'])
    st.table(tried.set_index('Attempt'))

    st.subheader('Textbook Markowitz jumps between corners; the course engine stays diversified')
    col1, col2 = st.columns(2)
    vols, Wf = composition_map_free(c)
    f1 = go.Figure()
    for i in range(N):
        if Wf[:, i].max() > 1e-4:
            f1.add_trace(go.Scatter(x=vols, y=Wf[:, i] * 100, stackgroup='one', name=NAMES[i], line=dict(color=PALETTE[i])))
    f1.update_layout(title='Free Markowitz: historical means, sample covariance',
                     xaxis_title='Portfolio volatility, %', yaxis_title='Weight, %', height=440,
                     margin=dict(t=40, b=10), showlegend=False)
    col1.plotly_chart(f1, width='stretch')
    col1.caption('Composition map (LN3): a few assets take everything, and the mix flips as risk changes.')
    grid, We = composition_map_engine(c, te)
    f2 = go.Figure()
    for i in range(N):
        if We[:, i].max() > 1e-4:
            f2.add_trace(go.Scatter(x=grid * 100, y=We[:, i] * 100, stackgroup='one', name=NAMES[i], line=dict(color=PALETTE[i])))
    f2.add_vline(x=h * 100, line_dash='dash', line_color='#333', annotation_text='this client')
    f2.update_layout(title=f'Course engine for a {c} trader (TE {te * 100:.1f}%)',
                     xaxis_title='Expected bonus / wealth, %', yaxis_title='Weight, %', height=440,
                     margin=dict(t=40, b=10), legend=dict(font=dict(size=10)))
    col2.plotly_chart(f2, width='stretch')
    col2.caption('Starts at the benchmark (no bonus) and moves gradually as the bonus grows.')

# ------------------------------------------------------------------ tab 5: evidence
with tabs[4]:
    ratio = B / W
    bt_preset = preset if preset != 'Custom' else min(PRESETS, key=lambda p: abs(PRESETS[p][1] / PRESETS[p][0] - ratio))
    bt = backtest_file(c, bt_preset)
    st.subheader(f'Out-of-sample backtest, {c} trader, {bt_preset} profile (TE 3%)')
    if preset == 'Custom':
        st.caption(f'Custom profile: showing the closest precomputed preset ({bt_preset}).')
    if bt is not None:
        summ = backtest_summary()
        s = summ[(summ.commodity == c) & (summ.preset == bt_preset)].set_index('metric')[['benchmark', 'model']]
        col1, col2 = st.columns([3, 2])
        with col1:
            cum = (1 + bt[['benchmark', 'model']]).cumprod()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cum.index, y=cum['benchmark'], name='Benchmark', line=dict(color=GREY)))
            fig.add_trace(go.Scatter(x=cum.index, y=cum['model'], name='Model', line=dict(color=BLUE, width=2.5)))
            fig.update_layout(height=380, yaxis_title='Growth of 1 USD', margin=dict(t=10, b=10),
                              legend=dict(orientation='h', y=1.1))
            st.plotly_chart(fig, width='stretch')
        with col2:
            st.dataframe(s.astype(float).rename(columns={'benchmark': 'Benchmark', 'model': 'Model'}).style.format('{:.2f}', na_rep='-'),
                         width='stretch')
        st.caption('Walk-forward: every month the model is re-estimated with data available at that date only; '
                   '10 bp cost per unit of turnover. Total risk = volatility of 12-month changes of portfolio + bonus.')
        wts = bt.filter(like='w_')
        fig = go.Figure()
        for i in range(N):
            if wts.iloc[:, i].max() > 1e-4:
                fig.add_trace(go.Scatter(x=wts.index, y=wts.iloc[:, i] * 100, stackgroup='one', name=NAMES[i], line=dict(color=PALETTE[i])))
        fig.update_layout(height=320, title='Model weights over time', yaxis_title='%', margin=dict(t=40, b=10))
        st.plotly_chart(fig, width='stretch')

    st.subheader('All 39 cases: 13 commodities × 3 profiles')
    summ_all = backtest_summary()
    pv = summ_all.pivot_table(index=['commodity', 'preset'], columns='metric', values=['benchmark', 'model'])
    wins = int((pv[('model', 'Total return / total risk')] > pv[('benchmark', 'Total return / total risk')]).sum())
    dret = pv[('model', 'Return (%/yr)')] - pv[('benchmark', 'Return (%/yr)')]
    tstat = pv[('model', 't-stat vs benchmark')].groupby(level=0).first()
    s1, s2, s3 = st.columns(3)
    s1.metric('Cases with more return per unit of total risk', f'{wins} / {len(pv)}')
    s2.metric('Extra portfolio return, average', f'{dret.mean():+.1f} pp a year',
              f'range {dret.min():+.1f} to {dret.max():+.1f}', delta_color='off')
    s3.metric('Commodities with t ≥ 2', f'{int((tstat >= 1.995).sum())} / {len(tstat)}')
    st.caption('One bet repeated, not independent proofs: every case holds more growth assets during a bull '
               'market. It is robustness, not alpha.')

    st.subheader('Stress tests on today\'s portfolios (portfolio + bonus)')
    b_m = bonus_returns(vol[c]).reindex(ret.index)
    rows = []
    for name, (s0, s1) in STRESS.items():
        r = ret.loc[s0:s1]
        bch = np.exp(b_m.loc[s0:s1].sum()) - 1
        rp_b, rp_x = (1 + r @ bench).prod() - 1, (1 + r @ x).prod() - 1
        rows.append({'Episode': name, 'Benchmark portfolio %': rp_b * 100, 'Recommended portfolio %': rp_x * 100,
                     'Bonus proxy %': bch * 100,
                     'Total wealth, benchmark %': (wF * rp_b + wB * bch) * 100,
                     'Total wealth, recommended %': (wF * rp_x + wB * bch) * 100})
    stress = pd.DataFrame(rows).set_index('Episode')
    st.dataframe(stress.style.format('{:+.1f}'), width='stretch')
    st.caption('Historical asset returns and bonus-proxy changes over each window, applied to today\'s weights. '
               'Crises: the bonus jumps, and the recommended portfolio, which holds less crash insurance, can do '
               'slightly worse than the benchmark. Calm years: the bonus falls, and the extra growth assets '
               'cushion total wealth. The model does not try to win in crises - the job already does.')

    st.info('**Honest reading.** The extra return comes from holding more growth assets during a strong equity '
            'market; a fixed, more aggressive portfolio would have done as well. What the model adds is the '
            'client-specific answer: when markets explain enough of the bonus (oil, gold, silver...), the extra '
            'risk is absorbed by the bonus and total risk barely moves; when they do not (natural gas, cocoa), '
            'the model does not hedge noise and stays on the benchmark.')
    st.subheader('Our recommendation')
    st.success('**Treat the bonus as part of your wealth.** For an oil trader, that means moving about 21 points '
               'out of Treasuries and investment-grade credit into growth assets, within the bank\'s 3% '
               'tracking-error mandate, while total risk stays the same or falls. For a trader whose bonus markets '
               'cannot explain (natural gas, cocoa), keep the standard portfolio.')
    with st.expander('Limitations'):
        st.markdown(
            "- The bonus is assumed proportional to the commodity's volatility (elasticity 1).\n"
            "- The backtest starts in 2012 (five years of history needed): 2008 is covered by the stress test only.\n"
            "- Salary is assumed riskless: losing the job in a commodity downturn is not modelled.\n"
            "- One commodity per client.\n"
            f"- Hedgeability rule: below R² = {HEDGE_R2_MIN:.0%} the bonus is not hedged. The threshold is a "
            "judgement call; the R² is shown so the client can see how close he is.\n"
            "- The mandate's 3% tracking-error cap often binds, so different profiles can get the same weights.")
