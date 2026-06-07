# Testing Asset Pricing Models: CAPM vs. Fama-French Three-Factor

A Python framework that tests two of the most widely used asset pricing models, the
**Capital Asset Pricing Model (CAPM)** and the **Fama-French Three-Factor Model (FF3F)**,
on the **25 Portfolios Formed on Size and Book-to-Market** from the
[Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

The program downloads and aligns the data, runs time-series regressions for every portfolio,
and then evaluates the models with two classic tests coded by hand: the **Gibbons-Ross-Shanken
(GRS) F-test** and the **Fama-MacBeth two-pass cross-sectional regression** with
**Shanken-corrected** standard errors. Results are exported to a multi-sheet Excel workbook
and a set of diagnostic figures.

*Course project for FIN 684 (Investment Theory / Advanced Corporate Finance), McCombs School of
Business, UT Austin. Team: Nathan Arimilli, Joseph Bailey, Shahmir Javed.*

---

## The question

Does market risk alone explain the cross-section of stock returns (CAPM), or do you also need
size and value factors (FF3F)? And even with all three factors, do portfolios still earn
abnormal returns (alphas) that the model cannot explain? If they do, that points to either
missing risk factors or market inefficiencies.

## Approach

The demo configuration mirrors the original Fama-French (1996) study: the **equal-weighted**
25 size/book-to-market portfolios over **January 1963 to December 1993** (372 monthly observations).

1. **Data** – download the 25 portfolios and the factor series (Mkt-RF, SMB, HML, RF), align
   them on a common monthly index, and convert portfolio returns to excess returns.
2. **Time-series regressions** – for each of the 25 portfolios, estimate alpha, betas, R², and
   t-statistics under both CAPM and FF3F; store residual and factor covariance matrices.
3. **GRS F-test** – jointly test whether all 25 alphas equal zero (a clean model should not
   leave systematic alphas).
4. **Fama-MacBeth** – estimate the price of risk (lambda) for each factor via monthly
   cross-sectional regressions, including an intercept (zero-beta rate), then apply the
   Shanken correction for the fact that the betas are themselves estimated.

## Key results (equal-weighted, 1963-1993)

| Metric | CAPM | FF3F |
|---|---|---|
| Average R² across 25 portfolios | 0.77 | 0.93 |
| GRS F-statistic | 2.68 | 1.99 |
| GRS p-value | < 0.001 | ≈ 0.004 |
| GRS conclusion | Reject α = 0 | Reject α = 0 |

**Fama-MacBeth factor prices (λ, % per month, with Shanken-corrected t-stats):**

| Factor | CAPM λ (t) | FF3F λ (t) |
|---|---|---|
| Intercept (zero-beta) | +1.56 (3.88) | +1.13 (3.32) |
| Market (Mkt-RF) | −0.72 (−1.57) | −0.62 (−1.53) |
| Size (SMB) | — | +0.19 (1.21) |
| Value (HML) | — | **+0.55 (3.96)** |

**What it means.** Adding size and value lifts average R² from 0.77 to 0.93, so the
three-factor model explains far more of the variation in returns. But the GRS test rejects
the null for *both* models, so significant alphas remain even under FF3F. In the cross-section,
only the **value (HML)** premium is reliably priced over this period (t ≈ 4); the market and
size premia are not statistically significant, and the Shanken correction barely moves the
t-statistics. The largest abnormal returns sit in the small-cap corners: **Small-High** earns
the biggest positive FF3F alpha (+0.33%/month) and **Small-Low** the most negative (−0.28%/month).
Consistent with the size and value effects, **Small-High** also has the highest annualized
Sharpe ratio (0.75) of any portfolio.

## Repository structure

```
code/      testing_asset_pricing_models.py   interactive program (full pipeline)
           reproduce.py                       non-interactive: regenerates the demo outputs
           Testing_..._New.ipynb              notebook version (Colab-friendly)
data/raw/  cached Ken French CSVs (downloaded on first run, used for offline reproducibility)
output/    asset_pricing_results_*.xlsx       12-sheet results workbook
           capm_plots_*.pdf, ff3f_plots_*.pdf, alpha_analysis_*.pdf
report/    Project3_Memo.pdf                  written analysis
           Testing Asset Pricing Models.pptx  presentation
           FIN684_Project3_Assignment.pdf     original assignment prompt
README.md
```

## Reproduce the results

Requires Python 3 with `requests pandas numpy statsmodels scipy matplotlib openpyxl seaborn`.

```bash
pip install requests pandas numpy statsmodels scipy matplotlib openpyxl seaborn
cd code
python reproduce.py        # regenerates the Excel workbook + 3 figures in ../output
```

`reproduce.py` runs the exact demo configuration (equal-weighted, 1963-1993). The raw Ken French
data is cached under `data/raw/` on the first run, so repeat runs reproduce the same numbers
without re-downloading.

To explore other periods, weightings, or a single model interactively:

```bash
python testing_asset_pricing_models.py     # prompts for date range, weighting, and model
```

## Data

All data comes from the public Ken French Data Library (25 Portfolios Formed on Size and
Book-to-Market, and the Fama-French research factors). No private or personal data is used.

## Honest caveats

- **In-sample only.** Every test is run in-sample over the chosen window; there is no
  out-of-sample validation, so the results describe fit, not forecasting performance.
- **Period-specific.** The headline numbers are for 1963-1993. The framework accepts any
  window from July 1926 onward, and the conclusions (especially factor significance) shift
  with the period chosen.
- **Limited factor set.** Only the three Fama-French factors are tested. The surviving alphas
  hint at omitted dimensions such as profitability, investment, or momentum.
- **No frictions.** Transaction costs, taxes, and short-sale constraints are ignored, so the
  long/short alpha spreads are not directly tradeable.
- **Live data revisions.** Ken French periodically revises historical data, so values can move
  at the third decimal versus an earlier download. The cached files in `data/raw/` pin the
  numbers reported here.
