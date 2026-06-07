"""
Reproduce the project's headline results non-interactively.

Regenerates the Excel workbook and the three figures for the demo
configuration used in the written report: the equal-weighted 25 Size /
Book-to-Market portfolios over January 1963 - December 1993 (the original
Fama-French 1996 sample period), testing both the CAPM and the FF3F model.

Raw Ken French data is downloaded once and cached under data/raw/, so
later runs reproduce the same results offline. All artifacts are written
to the output/ folder.

Usage:
    python reproduce.py
"""

import matplotlib
matplotlib.use("Agg")  # headless backend; no interactive display needed

from testing_asset_pricing_models import run_analysis

if __name__ == "__main__":
    run_analysis(start=196301, end=199312, weighting="equal", model_choice="BOTH")
