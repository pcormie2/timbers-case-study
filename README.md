# April load and risk dashboard

Performance scientist case study: a one-page dashboard flagging which players in a 22-player squad need their load or availability managed across a six-match April. All players and data are fictional.

Open the dashboard: https://pcormie2.github.io/timbers-case-study/

## Methods
- **Rolling sums:** daily GPS totals (distance, HSR, sprint, accels/decels, sRPE), 7-day rolling sum (acute) and 28-day rolling sum / 4 (chronic weekly), with their ratio.
- **Z-scores:** within-player (wellness, ln HRV, resting HR vs each player's previous 21 days) and squad (7-day GPS sums vs outfield teammates).
- **Outliers:** Tukey fences (Q3 + 1.5 × IQR) within each session on each day.
- **Tests:** CMJ and NordBord change vs each player's earlier tests.

`analysis/analyze.py` builds `data.json` from the case study workbook: `python analysis/analyze.py <dataset.xlsx> data.json`.
