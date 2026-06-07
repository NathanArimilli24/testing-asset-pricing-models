# Testing Asset Pricing Models: CAPM vs. the Fama-French Three-Factor Model

**Nathan Arimilli, Joseph Bailey, Shahmir Javed**

## 1. Motivation

Asset pricing models are how we connect risk to expected return, and testing them tells us how well that theory holds up against real market data. The Capital Asset Pricing Model (CAPM) and the Fama-French Three-Factor Model (FF3F) are two of the most widely used frameworks for that job. CAPM treats exposure to the broad market as the single source of priced risk. Fama and French argued that this is not enough and added a size factor (SMB, small minus big) and a value factor (HML, high minus low book-to-market). Putting both models through the same tests lets us see whether those extra factors actually earn their keep, and whether any return is left over that neither model can explain.

That leftover return is the alpha, and it is the heart of the exercise. If portfolios consistently earn returns above what a model predicts, the model is either missing a real source of risk or the market is not fully efficient. The factor risk premia answer the complementary question: how much are investors actually paid for bearing market, size, or value risk? Together, alpha tests and estimated premia show whether a model is a fair benchmark for judging performance, which is exactly the decision an analyst or portfolio manager has to make before trusting a model to guide capital.

## 2. Procedures

We pulled the 25 portfolios formed on size and book-to-market and the matching Fama-French factors (Mkt-RF, SMB, HML, and the risk-free rate) from the Ken French Data Library. The library runs monthly from July 1926 through August 2025, but our demo analysis uses the **372 months from January 1963 to December 1993**, the equal-weighted portfolios, to line up with the window in Fama and French's original work. We converted each portfolio's return to an excess return by subtracting the risk-free rate, aligned every series on a common monthly index, and kept returns in monthly percentage points throughout.

We then estimated two time-series regressions for each of the 25 portfolios. CAPM regresses the portfolio's excess return on the market excess return; FF3F adds the SMB and HML factors. Each regression gives an alpha, factor betas, an R-squared, and t-statistics. The alpha is the average return the factors do not explain, the betas measure how strongly the portfolio moves with each factor, and the R-squared shows how much of the return variation the model captures.

With the regressions in hand, we ran two tests of model validity. The first is the **Gibbons-Ross-Shanken (GRS) F-test**, coded by hand from the residual and factor covariance matrices. It asks whether all 25 alphas are jointly zero, which is what should happen if the model fully explains expected returns. A significant statistic means at least one portfolio earns an abnormal return the model misses.

The second is the **Fama-MacBeth two-pass procedure**. The first pass takes the betas from the time-series regressions. The second pass runs a cross-sectional regression every month, regressing that month's portfolio excess returns on those betas, and the time-series average of the monthly slopes estimates each factor's price of risk. Averaging across months smooths out estimation noise and gives a more stable read on the risk-return trade-off. Because the betas in the second pass are themselves estimates, we applied the **Shanken correction** to the standard errors. Without it the t-statistics are biased upward and overstate how significant the premia are; with it, the inference about which factors are truly priced is more reliable.

## 3. Interpretation

### Summary statistics

Average monthly excess returns were positive but spread out widely across the grid. The pattern is the classic one: holding size fixed, returns rise as book-to-market increases, and holding value fixed, smaller firms tend to out-earn larger ones. The small, high book-to-market corner (Small-High) posted the highest average excess return at **1.41% per month** and the highest annualized Sharpe ratio at **0.75**, while the weakest portfolios sat near **0.16 to 0.35%** per month. That much dispersion in risk-adjusted performance is the first hint that a single market factor will struggle to explain the cross-section.

### Time-series findings

The factors clearly help. Average R-squared rises from **0.77 under CAPM to 0.93 under FF3F**, so size and value soak up a large share of the return variation CAPM leaves on the table. The alphas tell the same story: **13 of the 25 CAPM alphas are statistically significant (|t| > 2), versus only 4 of 25 under FF3F**, and the average absolute alpha falls from **0.33% to 0.10% per month**. Even so, the GRS test rejects both models. The CAPM statistic of **F = 2.68 (df 25, 344; p < 0.001)** decisively rejects the joint hypothesis that all alphas are zero, and although FF3F is closer to passing at **F = 1.99 (p ≈ 0.004)**, it is rejected too. Some portfolios keep earning abnormal returns even after controlling for market, size, and value. The alpha exhibit makes this concrete: Small-High carries the largest positive FF3F alpha at **+0.33% per month** and Small-Low the most negative at **-0.28%**, so the leftover mispricing is concentrated in the small-cap extremes.

The betas behave exactly as the factor story predicts. Market betas are tight, ranging from about **0.84 to 1.16**, so every portfolio is roughly fully exposed to the market. The SMB loading falls monotonically with firm size, from about **1.45 for the smallest portfolios to -0.05 for the largest**, and the HML loading rises monotonically with book-to-market, from about **-0.34 for the lowest to 0.73 for the highest**. The fact that adding these two factors both lifts R-squared and shrinks the alphas shows they are capturing genuine cross-sectional structure that CAPM misses, even if a little structure still escapes.

### Cross-sectional findings

The Fama-MacBeth results pin down which factors are actually priced. Under CAPM, the estimated market premium is **negative (-0.72% per month) and statistically insignificant (t = -1.57)**, while the intercept is positive and strongly significant (**1.56%, t = 3.88**). In words, differences in market beta do not line up with differences in average return across these portfolios, which is a direct cross-sectional rejection of CAPM. Under FF3F, the market premium stays weak, the size premium is positive but insignificant (**0.19%, t = 1.21**), and the value premium is positive and strongly significant (**0.55% per month, t = 3.96**). Value was a priced risk over this period; size, at least on its own, was not consistently rewarded. The Shanken correction barely moved the t-statistics, so the conclusions are not an artifact of ignoring estimation error in the betas.

### Conclusion

The Fama-French model is a clear step up from CAPM. It explains far more of the return variation, cuts the number of significant alphas from thirteen to four, and delivers a value premium that is both economically and statistically meaningful. But it does not finish the job: the GRS test still rejects it, and the surviving alphas in the small-cap corners suggest there are priced dimensions, such as profitability, investment, or momentum, that three factors do not capture. For an investor, the practical takeaway is that tilting toward size and value sharpens both the explanation and the risk assessment of a portfolio, yet some genuine pricing anomalies remain. We would also stress that every test here is in-sample over a single 1963-1993 window, so the results describe how well the models fit history, not how they would perform out of sample or in a different period.

## Exhibits

**Exhibit 1. CAPM diagnostics.** Security characteristic line for a representative portfolio (left) and the cross-sectional security market line (right).

**Exhibit 2. Fama-French three-factor diagnostics.** Security characteristic lines and security market lines for the market, size, and value factors.

**Exhibit 3. Portfolio alphas under FF3F.** Alphas across all 25 portfolios, sorted to show the long (positive) and short (negative) extremes.
