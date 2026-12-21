import json, sys
import numpy as np
import pandas as pd

SRC = sys.argv[1]
OUT = sys.argv[2]
x = pd.read_excel(SRC, sheet_name=None)
roster = x['Roster']
g = x['GPS'].copy(); w = x['Wellness'].copy(); o = x['Oura'].copy()
fd = x['VALD ForceDecks'].copy(); nb = x['VALD NordBord'].copy()

M = {'Total distance (m)': 'dist', 'HSR >19.8 km/h (m)': 'hsr', 'Sprint >25.2 km/h (m)': 'spr',
     'Accels+decels >3 m/s2': 'acc', 'sRPE (AU)': 'srpe'}
g = g.rename(columns=M)
days = pd.date_range('2027-03-06', '2027-04-02')
players = list(roster['Player ID'])
LAST = days[-1]

# ---------- data-quality checks ----------
dq = []
# P04 Oura frozen values
for p, d in o.groupby('Player ID'):
    d = d.sort_values('Date')
    run = (d['HRV rMSSD (ms)'].diff() == 0) & (d['Resting HR (bpm)'].diff() == 0) & (d['Readiness score'].diff() == 0)
    if run.sum() >= 3:
        dd = d[run | run.shift(-1, fill_value=False)]
        dq.append({'p': p, 'src': 'Oura', 'issue': f"HRV, resting HR and readiness identical for {len(dd)} nights ({dd.Date.min():%b %d} to {dd.Date.max():%b %d}): HRV {dd['HRV rMSSD (ms)'].iloc[0]} ms, readiness {int(dd['Readiness score'].iloc[0])}. Looks like a stuck sync, not physiology.", 'action': 'Excluded those Oura values from z-scores. Wellness still shows a real drop, so check in with the player and the ring.'})
miss = o[o['HRV rMSSD (ms)'].isna()]
for p, d in miss.groupby('Player ID'):
    dq.append({'p': p, 'src': 'Oura', 'issue': f"No ring data for {len(d)} nights ({d.Date.min():%b %d} to {d.Date.max():%b %d}).", 'action': 'Real gap, left blank. Rolling baselines skip missing nights.'})
# soreness location saying post-match when there was no match
wl = w[w['Soreness location'].fillna('').str.contains('post-match')]
for _, r in wl.iterrows():
    dq.append({'p': r['Player ID'], 'src': 'Wellness', 'issue': f"{r.Date:%b %d} ({r['Day type']}): score {r['Total (5-25)']}/25 with 'Calves (post-match)', but the last match was Mar 20. Back to normal the next day.", 'action': 'Probably a carried-over or mistyped entry. Confirm with the player rather than act on it.'})
# P11 not tested
dq.append({'p': 'P11', 'src': 'VALD', 'issue': 'Not tested Mar 17 or Mar 24 (injured). Mar 31 is the first test since injury.', 'action': 'Compared against his own pre-injury tests (Mar 3 and 10).'})
dq.append({'p': 'P20', 'src': 'GPS / VALD', 'issue': 'Academy player promoted Mar 25: part-sessions before, no VALD before Mar 24.', 'action': 'Short history, so his ratios and z-scores are less reliable. Read with care.'})

# ---------- daily load and rolling sums ----------
metrics = ['dist', 'hsr', 'spr', 'acc', 'srpe']
daily = g.groupby(['Player ID', 'Date'])[metrics].sum()
idx = pd.MultiIndex.from_product([players, days], names=['Player ID', 'Date'])
daily = daily.reindex(idx, fill_value=0).reset_index()
roll = {}
for p, d in daily.groupby('Player ID'):
    d = d.set_index('Date')[metrics]
    a7 = d.rolling(7, min_periods=1).sum()
    c28 = d.rolling(28, min_periods=1).sum() / 4
    roll[p] = {'a7': a7, 'c28': c28, 'd': d}

# squad 7-day z-scores on the last day (outfield players with full squad history)
out_ids = [p for p in players if roster.set_index('Player ID').loc[p, 'Position'] != 'GK']
a7_last = pd.DataFrame({p: roll[p]['a7'].loc[LAST] for p in players}).T
c28_last = pd.DataFrame({p: roll[p]['c28'].loc[LAST] for p in players}).T
acwr = (a7_last / c28_last.replace(0, np.nan)).round(2)
ref = a7_last.loc[[p for p in out_ids if p not in ('P11', 'P20')]]
zsq = ((a7_last - ref.mean()) / ref.std()).round(2)

# ---------- session-level outliers (Tukey IQR within session context) ----------
g['ctx'] = g.Date.dt.strftime('%b %d') + ' ' + g['Day type'].where(~g['Day type'].str.startswith('Training (no'), 'no-match week') + ' | ' + g['Session']
outl = []
for m in ['hsr', 'spr', 'acc', 'dist']:
    for ctx, d in g.groupby('ctx'):
        if len(d) < 8:
            continue
        q1, q3 = d[m].quantile([.25, .75]); iqr = q3 - q1
        hi = q3 + 1.5 * iqr
        for _, r in d[d[m] > hi].iterrows():
            outl.append({'date': f"{r.Date:%b %d}", 'p': r['Player ID'], 'ctx': ctx, 'metric': m, 'value': int(r[m]),
                         'fence': round(float(hi)), 'median': round(float(d[m].median())), 'note': r.Notes if isinstance(r.Notes, str) else ''})
outl = sorted(outl, key=lambda r: -r['value'] / max(r['median'], 1))

# ---------- within-player z-scores for wellness / Oura ----------
o2 = o.copy()
bad = o2['Player ID'].eq('P04') & o2.Date.between('2027-03-29', '2027-04-02')
o2.loc[bad, ['HRV rMSSD (ms)', 'Resting HR (bpm)', 'Readiness score']] = np.nan
o2['lnHRV'] = np.log(o2['HRV rMSSD (ms)'])
wo = w.merge(o2, on=['Date', 'Player ID'], how='left')
zcols = {'Total (5-25)': 'well', 'lnHRV': 'hrv', 'Resting HR (bpm)': 'rhr', 'Sleep duration (h)': 'sleep'}
zser = {}
for p, d in wo.groupby('Player ID'):
    d = d.sort_values('Date').set_index('Date')
    res = {}
    for c, k in zcols.items():
        s = d[c].astype(float)
        mu = s.shift(1).rolling(21, min_periods=7).mean()
        sd = s.shift(1).rolling(21, min_periods=7).std()
        res[k] = ((s - mu) / sd).round(2)
        res[k + '_raw'] = s
    zser[p] = pd.DataFrame(res)

# ---------- VALD ----------
fd = fd.sort_values('Date'); nb = nb.sort_values('Date')
vald = {}
for p in players:
    f = fd[fd['Player ID'] == p].dropna(subset=['CMJ height (cm)'])
    n = nb[nb['Player ID'] == p].dropna(subset=['Right peak force (N)'])
    if len(f) == 0:
        continue
    base = f.iloc[:-1]['CMJ height (cm)'].mean() if len(f) > 1 else np.nan
    last = f.iloc[-1]['CMJ height (cm)']
    nbase_r = n.iloc[:-1]['Right peak force (N)'].mean(); nbase_l = n.iloc[:-1]['Left peak force (N)'].mean()
    nl = n.iloc[-1]
    vald[p] = {'cmj': float(last), 'cmj_base': round(float(base), 1) if base == base else None,
               'cmj_pct': round(float((last / base - 1) * 100), 1) if base == base else None,
               'asym': float(nl['Asymmetry (%)']), 'nb_r': float(nl['Right peak force (N)']), 'nb_l': float(nl['Left peak force (N)']),
               'nb_r_pct': round(float((nl['Right peak force (N)'] / nbase_r - 1) * 100), 1) if nbase_r == nbase_r else None,
               'nb_l_pct': round(float((nl['Left peak force (N)'] / nbase_l - 1) * 100), 1) if nbase_l == nbase_l else None,
               'cmj_series': [[f"{r.Date:%b %d}", r['CMJ height (cm)']] for _, r in fd[fd['Player ID'] == p].iterrows() if r['CMJ height (cm)'] == r['CMJ height (cm)']],
               'nbr_series': [[f"{r.Date:%b %d}", r['Right peak force (N)']] for _, r in nb[nb['Player ID'] == p].iterrows() if r['Right peak force (N)'] == r['Right peak force (N)']],
               'nbl_series': [[f"{r.Date:%b %d}", r['Left peak force (N)']] for _, r in nb[nb['Player ID'] == p].iterrows() if r['Left peak force (N)'] == r['Left peak force (N)']],
               'asym_series': [[f"{r.Date:%b %d}", r['Asymmetry (%)']] for _, r in nb[nb['Player ID'] == p].iterrows() if r['Asymmetry (%)'] == r['Asymmetry (%)']]}

# ---------- flags per player ----------
def lvl(v, amber, red, sign=1):
    if v is None or v != v:
        return 0
    v = v * sign
    return 2 if v >= red else (1 if v >= amber else 0)

rows = []
for p in players:
    rr = roster.set_index('Player ID').loc[p]
    z = zser[p]
    last3 = z.loc['2027-03-31':'2027-04-02']
    zw = float(last3.well.mean()); zh = float(last3.hrv.mean()); zr = float(last3.rhr.mean())
    v = vald.get(p, {})
    ac = acwr.loc[p]
    f = {
        'load': max(lvl(ac.hsr, 1.3, 1.5), lvl(ac.spr, 1.3, 1.5), lvl(zsq.loc[p].spr, 1.5, 2.0), lvl(zsq.loc[p].hsr, 1.5, 2.0)),
        'well': lvl(zw, 1.0, 1.5, -1),
        'auto': max(lvl(zh, 1.0, 1.5, -1), lvl(zr, 1.0, 1.5)),
        'nm': lvl(v.get('cmj_pct'), 5, 8, -1),
        'ham': max(lvl(v.get('asym'), 10, 15), lvl(v.get('nb_r_pct'), 8, 12, -1), lvl(v.get('nb_l_pct'), 8, 12, -1)),
    }
    if p in ('P11', 'P20'):
        f['load'] = min(f['load'], 1) if p == 'P20' else f['load']
    score = sum(f.values())
    reds = sum(1 for k in f.values() if k == 2)
    status = 'Manage' if reds >= 2 or score >= 4 else ('Monitor' if score >= 2 or reds == 1 else 'Available')
    if p == 'P11':
        status = 'Return to play'
    if p == 'P20':
        status = 'Monitor'
    sore = w[(w['Player ID'] == p) & (w.Date >= '2027-03-30')]['Soreness location'].dropna()
    rows.append({
        'p': p, 'pos': rr.Position, 'role': rr['Squad role'], 'age': int(rr.Age), 'status': status, 'score': score, 'flags': f,
        'acwr': {k: (None if ac[k] != ac[k] else float(ac[k])) for k in metrics},
        'a7': {k: int(a7_last.loc[p, k]) for k in metrics},
        'c28': {k: round(float(c28_last.loc[p, k])) for k in metrics},
        'zsq': {k: (None if zsq.loc[p, k] != zsq.loc[p, k] else float(zsq.loc[p, k])) for k in metrics},
        'zwell': round(zw, 2), 'zhrv': None if zh != zh else round(zh, 2), 'zrhr': None if zr != zr else round(zr, 2),
        'well_last': int(z.well_raw.iloc[-1]), 'sore': sore.iloc[-1] if len(sore) else '',
        'vald': {k: v[k] for k in v if not k.endswith('series')},
    })

# reasons (written from the numbers above)
R = {r['p']: r for r in rows}
def fmt(v, d=1):
    return f"{v:+.{d}f}"
reasons = {
 'P07': f"Extra running blocks on top of team sessions (7-day HSR {R['P07']['a7']['hsr']:,} m, squad z {fmt(R['P07']['zsq']['hsr'])}; ratio {R['P07']['acwr']['hsr']:.2f}). Wellness fell from 20-21 to 12 with quad soreness; HRV down 5 nights in a row, resting HR up from 55 to 63; CMJ {fmt(R['P07']['vald']['cmj_pct'])}% vs his baseline. Classic overreach.",
 'P14': f"Extra max-velocity sprint reps (7-day sprint {R['P14']['a7']['spr']:,} m, squad z {fmt(R['P14']['zsq']['spr'])}, ratio {R['P14']['acwr']['spr']:.2f}). Right hamstring 'tight' for 3 days; NordBord right side {R['P14']['vald']['nb_r']:.0f} N ({fmt(R['P14']['vald']['nb_r_pct'])}% vs his baseline), asymmetry {R['P14']['vald']['asym']:.1f}%. High hamstring risk.",
 'P11': f"Grade 2 right biceps femoris strain Mar 13. Completed MD-2 and MD-1 but NordBord asymmetry {R['P11']['vald']['asym']:.0f}% (right {R['P11']['vald']['nb_r']:.0f} N vs 391-410 N pre-injury) and CMJ {fmt(R['P11']['vald']['cmj_pct'])}%. Not ready for 90 minutes; staged return below.",
 'P04': f"Wellness dropped from about 20 to 12-13 from Mar 28 and has stayed there, with about 5 h sleep a night. Oura HRV is frozen (sync fault) so we can't confirm physiologically. Looks like something off the pitch: conversation first, then decide.",
 'P20': f"17-year-old promoted Mar 25: went from 45-min part-sessions to full sessions. 7-day sRPE ratio {R['P20']['acwr']['srpe']:.2f}, HSR ratio {R['P20']['acwr']['hsr']:.2f}. Spike from a low base; cap his exposure rather than add top-ups.",
 'P09': "One very low wellness score (11/25) on Mar 31 tagged 'calves (post-match)' with no match that week. Bounced back to 22 next day and HRV is normal. Probably a data entry error; confirm.",
}
for r in rows:
    r['why'] = reasons.get(r['p'], '')

# timeseries for charts
ts = {}
for p in players:
    a7 = roll[p]['a7']; c28 = roll[p]['c28']; d = roll[p]['d']; z = zser[p]
    ts[p] = {
        'a7': {k: [int(v) for v in a7[k]] for k in metrics},
        'c28': {k: [round(float(v)) for v in c28[k]] for k in metrics},
        'day': {k: [int(v) for v in d[k]] for k in metrics},
        'zwell': [None if v != v else float(v) for v in z.well.reindex(days)],
        'zhrv': [None if v != v else float(v) for v in z.hrv.reindex(days)],
        'zrhr': [None if v != v else float(v) for v in z.rhr.reindex(days)],
        'well': [None if v != v else int(v) for v in z.well_raw.reindex(days)],
        'hrv': [None if v != v else round(float(np.exp(v)), 1) for v in z.hrv_raw.reindex(days)],
        'rhr': [None if v != v else float(v) for v in z.rhr_raw.reindex(days)],
        'cmj': vald.get(p, {}).get('cmj_series', []), 'asym': vald.get(p, {}).get('asym_series', []), 'nbr': vald.get(p, {}).get('nbr_series', []), 'nbl': vald.get(p, {}).get('nbl_series', []),
    }
# squad median of 7-day sums by day (outfield, excl P11/P20)
med = {k: [int(np.median([roll[p]['a7'][k].iloc[i] for p in ref.index])) for i in range(len(days))] for k in metrics}


# ---------- extra data for the multi-tab view ----------
g['kind'] = np.where(g.Session.eq('Match'), 'match', 'train')
inj = g['Player ID'].eq('P11') & (g.Date > '2027-03-13')
g.loc[inj, 'kind'] = 'rtp'
g['dur'] = g['Duration (min)']
kind_rank = {'match': 3, 'rtp': 2, 'train': 1}
dk = g.assign(r=g.kind.map(kind_rank)).sort_values('r').groupby(['Player ID', 'Date']).kind.last()
durd = g.groupby(['Player ID', 'Date']).dur.sum()
vmax = g.groupby(['Player ID', 'Date'])['Max speed (km/h)'].max()
pmx = g.groupby(['Player ID', 'Date'])['% of max speed'].max()
dtype = w.set_index(['Player ID', 'Date'])['Day type']
oz = o.copy()
oz.loc[bad, ['HRV rMSSD (ms)', 'Resting HR (bpm)', 'Readiness score']] = np.nan
wcols = {'Total (5-25)': 'wtot', 'Sleep (1-5)': 'wsleep', 'Fatigue (1-5)': 'wfat', 'Soreness (1-5)': 'wsore', 'Stress (1-5)': 'wstress', 'Mood (1-5)': 'wmood'}
ocols = {'Sleep duration (h)': 'osleep', 'Sleep score': 'oscore', 'HRV rMSSD (ms)': 'hrv', 'Resting HR (bpm)': 'rhr', 'Readiness score': 'oready'}
wo2 = w.merge(oz, on=['Date', 'Player ID'], how='left').rename(columns={**wcols, **ocols})
WZ = {}
for p, d in wo2.groupby('Player ID'):
    d = d.sort_values('Date').set_index('Date').reindex(days)
    res = {}
    for k in list(wcols.values()) + list(ocols.values()):
        s = d[k].astype(float)
        base = np.log(s) if k == 'hrv' else s
        mu = base.shift(1).rolling(21, min_periods=5).mean(); sd = base.shift(1).rolling(21, min_periods=5).std()
        z = (base - mu) / sd.replace(0, np.nan)
        if k == 'rhr':
            z = -z
        z = z.clip(-4, 4)
        res[k] = [None if v != v else (round(float(v), 2) if k not in ('wtot','wsleep','wfat','wsore','wstress','wmood','oscore','oready','rhr') else float(v)) for v in s]
        res[k + '_z'] = [None if v != v else round(float(v), 2) for v in z]
    res['sore_loc'] = [v if isinstance(v, str) else '' for v in d['Soreness location']]
    res['onote'] = [v if isinstance(v, str) else '' for v in d['Notes']]
    WZ[p] = res
for p in [x for x in players if x not in WZ]:
    WZ[p] = {}
X = {}
for p in players:
    dd = roll[p]['d']
    acwr_t = {}
    for k in metrics:
        a7 = roll[p]['a7'][k]; c = roll[p]['c28'][k]
        r = (a7 / c.replace(0, np.nan))
        acwr_t[k] = [None if (i < 20 or v != v) else round(float(v), 2) for i, v in enumerate(r)]
    X[p] = {
        'kind': [dk.get((p, d), '') for d in days],
        'dtype': [dtype.get((p, d), '') for d in days],
        'dur': [int(durd.get((p, d), 0)) for d in days],
        'vmax': [None if (p, d) not in vmax.index else float(vmax[(p, d)]) for d in days],
        'pmax': [None if (p, d) not in pmx.index else round(float(pmx[(p, d)]) * 100, 1) for d in days],
        'acwr': acwr_t,
        'sessions': [{'date': f"{r.Date:%b %d}", 'dt': r['Day type'], 'ses': r.Session, 'kind': r.kind, 'dur': int(r.dur), 'dist': int(r.dist), 'hsr': int(r.hsr), 'spr': int(r.spr), 'acc': int(r.acc), 'vmax': float(r['Max speed (km/h)']), 'pmax': float(r['% of max speed']), 'srpe': int(r.srpe), 'note': r.Notes if isinstance(r.Notes, str) else ''} for _, r in g[g['Player ID'] == p].sort_values('Date').iterrows()],
    }

# ---------- per-day parts by kind (for stacked bars) ----------
g['kind2'] = np.where(g.Session.str.startswith('Post-match top-up'), 'comp', g['kind'])
parts = {}
for p in players:
    gp = g[g['Player ID'] == p]
    parts[p] = {}
    for k in metrics:
        piv = gp.pivot_table(index='Date', columns='kind2', values=k, aggfunc='sum').reindex(days)
        parts[p][k] = [{c: int(r[c]) for c in piv.columns if r[c] == r[c] and r[c] > 0} for _, r in piv.iterrows()]
    X[p]['parts'] = parts[p]
    rk = {'match': 4, 'rtp': 3, 'comp': 2, 'train': 1}
    k2 = gp.assign(r=gp.kind2.map(rk)).sort_values('r').groupby('Date').kind2.last()
    X[p]['kind'] = [k2.get(d, '') for d in days]

# ---------- April projection ----------
PM = ['hsr', 'srpe', 'dist', 'spr']
sched = [  # date, day type, match key, travel, note
 ('2027-04-03','MD','SEA',True,'Away at Seattle, bus/short flight'),('2027-04-04','MD+1',None,True,'Return from Seattle'),
 ('2027-04-05','MD-2',None,False,''),('2027-04-06','MD-1',None,True,'Fly to Minnesota, 3.5 h, Central time'),
 ('2027-04-07','MD','MIN',False,'Away at Minnesota'),('2027-04-08','MD+1',None,True,'Return from Minnesota'),
 ('2027-04-09','MD-2',None,False,''),('2027-04-10','MD-1',None,True,'Fly to San Diego'),
 ('2027-04-11','MD','SD',False,'Away at San Diego, kickoff TBD'),('2027-04-12','MD+1',None,True,'Return from San Diego'),
 ('2027-04-13','MD-4',None,False,'Coach wants a high-intensity block'),('2027-04-14','MD-3',None,False,'Coach wants a high-intensity block'),
 ('2027-04-15','MD-2',None,False,''),('2027-04-16','MD-1',None,False,''),
 ('2027-04-17','MD','VAN',False,'Home vs Vancouver'),('2027-04-18','MD+1',None,False,''),
 ('2027-04-19','MD-2',None,False,''),('2027-04-20','MD-1',None,False,''),
 ('2027-04-21','MD','COL',False,'Home vs Colorado'),('2027-04-22','MD+1',None,False,''),
 ('2027-04-23','MD-1',None,True,'Fly to Salt Lake City, 1.5 h'),('2027-04-24','MD','RSL',False,'Away at Real Salt Lake, altitude about 4,500 ft')]
MK = ['SEA','MIN','SD','VAN','COL','RSL']
PLAN_MIN = {  # each match sums to 990 (11 x 90); subs replace starters' minutes
 'P01':[90,90,90,90,90,90],'P02':[0]*6,'P03':[90,90,0,90,90,90],'P05':[90,90,90,90,0,90],'P16':[0,0,90,0,90,0],'P21':[0]*6,
 'P04':[60,90,0,90,90,75],'P06':[90,0,90,90,60,90],'P17':[30,0,90,0,0,15],'P18':[0,90,0,0,30,0],
 'P07':[30,60,0,90,30,60],'P08':[90,90,30,90,90,30],'P09':[90,90,90,90,0,90],'P15':[60,30,90,0,90,0],'P20':[0]*6,
 'P10':[90,90,60,90,60,90],'P11':[0,0,20,45,60,75],'P14':[0,0,30,45,30,75],'P19':[90,90,70,0,60,15],
 'P12':[90,60,90,90,30,90],'P13':[0,30,60,0,60,15],'P22':[0,0,0,0,30,0]}
starters = [p for p in players if roster.set_index('Player ID').loc[p,'Squad role'] .startswith('Starter') and 'injured' not in roster.set_index('Player ID').loc[p,'Squad role']]
COACH_MIN = {p: ([90]*6 if p in starters else [0]*6) for p in players}
for st_, sub_ in [('P07','P15'),('P10','P19'),('P12','P13')]:  # usual late subs
    COACH_MIN[st_] = [70]*6; COACH_MIN[sub_] = [20]*6
COACH_MIN['P11'] = PLAN_MIN['P11']
# coach's request: P07 and P14 start every game; P11 takes the P10/P19 winger slot as he returns
COACH_MIN['P19'] = [max(0, 20 - m) for m in PLAN_MIN['P11']]
COACH_MIN['P10'] = [90 - m - q for m, q in zip(PLAN_MIN['P11'], COACH_MIN['P19'])]
for M in (PLAN_MIN, COACH_MIN):
    for j in range(6):
        assert sum(M[p][j] for p in M) == 990, (j, sum(M[p][j] for p in M))
# per-player day-type means (full training sessions)
pos = roster.set_index('Player ID').Position
# typical = each player's own median session; leave out player-requested extra work and P11's post-injury sessions
gt = g[~g.Notes.fillna('').str.contains('extra', case=False) & ~((g['Player ID'] == 'P11') & (g.Date >= '2027-03-13'))]
tr = gt[(gt.Session == 'Training') & (gt['dur'] >= 50) & gt['Day type'].isin(['MD-4','MD-3','MD-2','MD-1'])]
rc = gt[gt.Session.isin(['Recovery']) | ((gt.Session == 'Training') & (gt['Day type'] == 'MD+1'))]
mt = g[g.Session == 'Match']
tu = g[g.Session.str.startswith('Post-match top-up')]
def pmean(df, p, k, by=None):
    d = df[df['Player ID'] == p]
    if len(d): return float(d[k].median())
    d = df[df['Player ID'].map(pos) == pos[p]]
    return float(d[k].median()) if len(d) else float(df[k].median())
proj = {'days': [], 'scen': {}}
RATES = {}
for dt, dty, mk, trv, note in sched:
    d = pd.Timestamp(dt)
    proj['days'].append({'date': f"{d:%b %d}", 'dow': f"{d:%a}", 'dt': dty, 'm': mk, 'travel': trv, 'note': note, 'alt': mk == 'RSL'})
for scen, MINS in [('plan', PLAN_MIN), ('coach', COACH_MIN)]:
    out = {}
    for p in players:
        mins = MINS[p]
        rec = {'min': mins, 'load': {}, 'acwr': {}, 'a7': {}}
        for k in PM:
            per_min = (mt[mt['Player ID'] == p][k].sum() / mt[mt['Player ID'] == p].dur.sum()) if len(mt[mt['Player ID'] == p]) else (mt[mt['Player ID'].map(pos) == pos[p]][k].sum() / mt[mt['Player ID'].map(pos) == pos[p]].dur.sum())
            dtm = {t: pmean(tr[tr['Day type'] == t], p, k) for t in ['MD-4','MD-3','MD-2','MD-1']}
            dtm['MD+1'] = pmean(rc, p, k)
            topup = pmean(tu, p, k)
            RATES.setdefault(p, {})[k] = {'pm': round(float(per_min), 3), 'dt': {t: round(v, 1) for t, v in dtm.items()}, 'tu': round(topup, 1)}
            hist = list(roll[p]['d'][k].values.astype(float))
            daily = []
            sd_min = mins[2]
            for (dt, dty, mk, trv, note) in sched:
                if mk:
                    m = mins[MK.index(mk)]
                    v = per_min * m + (topup * max(0, 1 - m / 60) if p != 'P11' else 0)
                    if p == 'P11' and m == 0: v = dtm['MD-1'] * 0.8
                else:
                    v = dtm[dty]
                    if dty in ('MD-4','MD-3') and scen == 'plan' and sd_min >= 60: v *= 0.6
                daily.append(v)
            full = hist + daily
            a7 = [sum(full[max(0,i-6):i+1]) for i in range(len(full))]
            c28 = [sum(full[max(0,i-27):i+1]) / len(full[max(0,i-27):i+1]) * 7 for i in range(len(full))]
            n0 = len(hist)
            rec['load'][k] = [round(v) for v in daily]
            rec['a7'][k] = [round(a7[i]) for i in range(n0, len(full))]
            rec['acwr'][k] = [round(a7[i] / c28[i], 2) if c28[i] else None for i in range(n0, len(full))]
        out[p] = rec
    proj['scen'][scen] = out
proj['rates'] = RATES
proj['mins'] = {'plan': PLAN_MIN, 'coach': COACH_MIN}

data = {'days': [f"{d:%b %d}" for d in days], 'dow': [f"{d:%a}" for d in days], 'players': rows, 'ts': ts, 'med': med,
        'outliers': outl, 'dq': dq, 'squad_ref': list(ref.index), 'x': X, 'wz': WZ, 'proj': proj}
json.dump(data, open(OUT, 'w'), default=lambda v: None if v != v else float(v))

pd.set_option('display.width', 250)
df = pd.DataFrame([{'p': r['p'], 'st': r['status'], 'sc': r['score'], **r['flags'], 'acHSR': r['acwr']['hsr'], 'acSPR': r['acwr']['spr'], 'acRPE': r['acwr']['srpe'],
                    'zHSR': r['zsq']['hsr'], 'zSPR': r['zsq']['spr'], 'zw': r['zwell'], 'zh': r['zhrv'], 'zr': r['zrhr'], 'cmj%': r['vald'].get('cmj_pct'), 'asym': r['vald'].get('asym'), 'nbR%': r['vald'].get('nb_r_pct')} for r in rows])
print(df.to_string())
print(pd.DataFrame(outl).to_string())
for d in dq: print(d)
