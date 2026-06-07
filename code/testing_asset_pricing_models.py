"""
Testing Asset Pricing Models
Replicates Fama-French (1996) multifactor asset pricing tests 
Joseph Bailey, Shahmir Javed, Nathan Arimilli 
"""

import re
import warnings
import requests
import zipfile
from io import BytesIO, StringIO
from datetime import datetime
import os
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

# Set working directory to script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

# Generated artifacts (plots, Excel) are written to the project's output/ folder,
# and raw Ken French data is cached under data/raw/ so runs are reproducible offline.
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output"))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data", "raw"))
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

class DataRetriever:
    """
    Downloads and parses Fama-French portfolio and factor data from Ken French's Data Library.
    
    The class handles:
    - Downloading ZIP files from the data library
    - Parsing CSV files with flexible formatting
    - Converting returns to proper format (percentage points)
    - Date filtering and alignment
    """
    
    PORTFOLIOS_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_CSV.zip"
    FACTORS_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"

    def __init__(self, start=None, end=None, weighting='equal', cache_dir=None):
        """
        Initialize data retriever with date range and portfolio weighting scheme.

        Args:
            start: Start date in YYYYMM format
            end: End date in YYYYMM format
            weighting: 'equal' for equal-weighted or 'value' for value-weighted portfolios
            cache_dir: Optional folder for caching the raw downloaded CSVs. When set,
                       files are loaded from disk if present (offline) and saved after
                       the first download, so analyses reproduce without re-downloading.
        """
        try:
            self.start_date = pd.to_datetime(str(start), format='%Y%m', errors='coerce') if start else None
            self.end_date = pd.to_datetime(str(end), format='%Y%m', errors='coerce') if end else None

            if self.start_date is None or self.end_date is None:
                raise ValueError("Invalid date format provided")

            self.weighting = weighting.lower()
            if self.weighting not in ['value', 'equal']:
                raise ValueError("Weighting must be 'value' or 'equal'")

            self.cache_dir = cache_dir

        except Exception as e:
            raise ValueError(f"Error initializing DataRetriever: {str(e)}")

    def _get_content(self, url, cache_name):
        """Return CSV text for a Ken French dataset, using the local cache when available."""
        if self.cache_dir:
            cached = os.path.join(self.cache_dir, cache_name)
            if os.path.exists(cached):
                with open(cached, encoding='utf-8', errors='ignore') as fh:
                    print(f"Loaded cached data: {cache_name}")
                    return fh.read(), cache_name

        content, chosen = self._download_zip_text(url)

        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(os.path.join(self.cache_dir, cache_name), 'w', encoding='utf-8') as fh:
                fh.write(content)

        return content, chosen

    def _download_zip_text(self, url, timeout=30):
        """Download and extract text content from a ZIP file."""
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Failed to download data from {url}: {str(e)}")
        
        try:
            z = zipfile.ZipFile(BytesIO(r.content))
            candidates = [n for n in z.namelist() if n.lower().endswith(('.csv', '.txt'))]
            if not candidates:
                candidates = z.namelist()
            
            # Prefer CSV files and shorter names
            candidates = sorted(candidates, key=lambda n: (0 if 'csv' in n.lower() else 1, len(n)))
            chosen = candidates[0]
            
            with z.open(chosen) as f:
                content = f.read().decode('utf-8', errors='ignore')
            return content, chosen
        except Exception as e:
            raise ValueError(f"Failed to extract content from zip file: {str(e)}")

    def _parse_french_portfolios(self, content):
        """
        Parse Ken French's 25 portfolio CSV file.
        
        Returns DataFrame with:
        - Index: Monthly dates
        - Columns: 25 portfolios named as 'Size-Value' (e.g., 'Small-Low', 'Big-High')
        - Values: Monthly returns in percentage points
        """
        lines = content.splitlines()
        date_re = re.compile(r'^\s*(\d{6})\b')
        start_idx = None

        # Find the section based on weighting scheme
        if self.weighting == 'equal':
            search_pattern = 'average equal weighted returns'
        else:
            search_pattern = 'average value weighted returns'
        
        for i, line in enumerate(lines):
            line_clean = line.lower().replace(' ', '').replace('-', '').replace('_', '')
            search_clean = search_pattern.replace(' ', '').replace('-', '').replace('_', '')
            
            if search_clean in line_clean:
                for j in range(i+1, min(i+30, len(lines))):
                    if date_re.match(lines[j].strip()):
                        start_idx = j
                        break
                if start_idx is not None:
                    break
        
        if start_idx is None:
            raise ValueError(f"Could not find '{search_pattern}' section in portfolio file")

        # Collect data lines until hitting a marker or empty line
        collect = []
        for line in lines[start_idx:]:
            line_clean = line.strip().lower()
            if not line_clean:
                break
            if any(marker in line_clean for marker in ['copyright', 'annual factors', '---']):
                break
            collect.append(line)

        if not collect:
            raise ValueError("No data lines found in section")

        data_str = "\n".join(collect)

        # Try multiple separators to parse the data
        for sep in [',', r'\s+', ';']:
            try:
                df = pd.read_csv(StringIO(data_str), sep=sep, engine='python')
                
                if df.shape[1] >= 2:
                    first_col = df.columns[0]
                    sample = df[first_col].astype(str).str.strip().head(5)
                    
                    if sample.str.match(r'^\d{6}$').any():
                        df.columns = df.columns.astype(str).str.strip()
                        df[first_col] = pd.to_datetime(df[first_col].astype(str), format='%Y%m', errors='coerce')
                        df = df.dropna(subset=[first_col])
                        df = df.set_index(first_col)
                        
                        # Convert to numeric, removing any percent signs
                        for c in df.columns:
                            df[c] = pd.to_numeric(df[c].astype(str).str.replace('%', ''), errors='coerce')
                            
                        # Rename columns to descriptive Size-Value names
                        # Ken French portfolios are sorted: all Small portfolios first (Low to High BE/ME),
                        # then 2, 3, 4, and Big portfolios in the same order
                        if df.shape[1] == 25:
                            size_labels = ['Small', '2', '3', '4', 'Big']
                            value_labels = ['Low', '2', '3', '4', 'High']
                            new_names = []
                            for size in size_labels:
                                for value in value_labels:
                                    new_names.append(f"{size}-{value}")
                            df.columns = new_names
                        return df
            except Exception:
                continue

        raise ValueError("Failed to parse data with any separator")

    def _parse_french_factors(self, content):
        """
        Parse Ken French's factor returns CSV file.
        
        Returns DataFrame with:
        - Index: Monthly dates
        - Columns: Mkt-RF, SMB, HML, RF
        - Values: Factor returns in percentage points
        """
        lines = content.splitlines()
        date_re = re.compile(r'^\s*(\d{6})\b')
        start_idx = None
        header_idx = None

        # Find header line with factor names
        for i, line in enumerate(lines):
            line_upper = line.upper().replace(' ', '').replace('-', '').replace('_', '')
            if ('MKTRF' in line_upper or 'MARKETRF' in line_upper) and 'SMB' in line_upper and 'HML' in line_upper:
                header_idx = i
                for j in range(i+1, min(i+10, len(lines))):
                    if date_re.match(lines[j].strip()):
                        start_idx = j
                        break
                if start_idx is not None:
                    break
        
        if start_idx is None:
            # Fallback: look for any line starting with a date
            for i, line in enumerate(lines):
                line_stripped = line.strip()
                if date_re.match(line_stripped):
                    start_idx = i
                    if i > 0:
                        header_idx = i - 1
                    break
        
        if start_idx is None:
            raise ValueError("Could not find monthly data section in factors file")

        collect = []
        for line in lines[start_idx:]:
            line_clean = line.strip().lower()
            if not line_clean:
                break
            if any(marker in line_clean for marker in ['annual factors', 'copyright', '---']):
                break
            collect.append(line)

        if not collect:
            raise ValueError("No data lines found in factors section")

        if header_idx is not None:
            header_line = lines[header_idx]
            data_str = header_line + "\n" + "\n".join(collect)
        else:
            data_str = "\n".join(collect)

        # Try multiple separators
        for sep in [',', r'\s+', ';']:
            try:
                df = pd.read_csv(StringIO(data_str), sep=sep, engine='python')
                
                if df.shape[1] >= 4:
                    first_col = df.columns[0]
                    sample = df[first_col].astype(str).str.strip().head(5)
                    
                    if sample.str.match(r'^\d{6}$').any():
                        df.columns = df.columns.astype(str).str.strip()
                        df[first_col] = pd.to_datetime(df[first_col].astype(str), format='%Y%m', errors='coerce')
                        df = df.dropna(subset=[first_col])
                        df = df.set_index(first_col)
                        
                        for c in df.columns:
                            df[c] = pd.to_numeric(df[c].astype(str).str.replace('%', ''), errors='coerce')
                        
                        # Standardize column names
                        col_map = {}
                        for col in df.columns:
                            col_clean = col.upper().replace(' ', '').replace('-', '').replace('_', '')
                            if 'MKTRF' in col_clean or 'MARKETRF' in col_clean or 'MKT' in col_clean:
                                col_map[col] = 'Mkt-RF'
                            elif col_clean == 'SMB':
                                col_map[col] = 'SMB'
                            elif col_clean == 'HML':
                                col_map[col] = 'HML'
                            elif col_clean == 'RF':
                                col_map[col] = 'RF'
                        
                        if col_map:
                            df = df.rename(columns=col_map)
                        
                        return df
            except Exception:
                continue
        
        raise ValueError("Failed to parse factors data with any separator")

    def download_25_portfolios(self):
        """Download and parse 25 size-value portfolios from Ken French's library."""
        print(f"Downloading 25 portfolios ({self.weighting}-weighted)...")
        
        try:
            content, name = self._get_content(self.PORTFOLIOS_URL, '25_Portfolios_5x5.csv')
            df = self._parse_french_portfolios(content)
            
            if df is None:
                raise ValueError("Failed to parse portfolios")
            
            # Note: Returns are kept in percentage points (not divided by 100)
            # This matches academic convention in Fama-French papers
            
            # Filter by date range
            if self.start_date is not None:
                df = df[df.index >= self.start_date]
            if self.end_date is not None:
                df = df[df.index <= self.end_date]
            
            if df.empty:
                raise ValueError("No data available for the specified date range")
            
            print(f"Successfully loaded {len(df)} months of portfolio data")
            return df.sort_index()
            
        except Exception as e:
            print(f"Error downloading portfolios: {e}")
            return None

    def download_factors(self):
        """Download and parse factor returns from Ken French's library."""
        print("Downloading factors...")
        
        try:
            content, name = self._get_content(self.FACTORS_URL, 'F-F_Research_Data_Factors.csv')
            df = self._parse_french_factors(content)
            
            if df is None:
                raise ValueError("Failed to parse factors")
            
            df.columns = [c.strip() for c in df.columns]
            
            # Verify all required factors are present
            req = ['Mkt-RF', 'SMB', 'HML', 'RF']
            avail = [c for c in req if c in df.columns]
            
            if len(avail) < 4:
                missing = set(req) - set(avail)
                print(f"Available columns: {df.columns.tolist()}")
                raise ValueError(f"Missing required factors: {missing}")
            
            df = df[avail]
            
            # Filter by date range
            if self.start_date is not None:
                df = df[df.index >= self.start_date]
            if self.end_date is not None:
                df = df[df.index <= self.end_date]
            
            if df.empty:
                raise ValueError("No factor data available for the specified date range")
            
            print(f"Successfully loaded {len(df)} months of factor data")
            return df.sort_index()
            
        except Exception as e:
            print(f"Error downloading factors: {e}")
            return None

    def align_data(self, portfolios, factors):
        """Align portfolio and factor data to common time periods."""
        try:
            if portfolios is None or factors is None:
                missing = []
                if portfolios is None: missing.append('portfolios')
                if factors is None: missing.append('factors')
                raise ValueError(f"Cannot align, missing: {missing}")
            
            common = portfolios.index.intersection(factors.index)
            
            if len(common) == 0:
                raise ValueError("No overlapping dates between portfolios and factors")
            
            p = portfolios.loc[common].sort_index()
            f = factors.loc[common].sort_index()
            
            print(f"Aligned: {len(common)} months, {common[0].strftime('%Y-%m')} -> {common[-1].strftime('%Y-%m')}\n")
            
            return p, f
            
        except Exception as e:
            raise ValueError(f"Error aligning data: {str(e)}")


class DateUtils:
    """Utility for flexible date parsing from various formats."""
    
    @staticmethod
    def parse_flexible_month(date):
        """
        Parse date string to YYYYMM format.
        Handles formats: YYYY-MM, YYYYMM, MM-YYYY, Month-YYYY, YYYY
        """
        if date is None:
            return None
        date = str(date).strip()
        date = date.replace('/', '-').replace('\\', '-').replace(' ', '-')

        for fmt in ("%Y-%m", "%Y-%m-%d", "%Y%m", "%m-%Y", "%b-%Y", "%B-%Y", "%Y"):
            try:
                dt = datetime.strptime(date, fmt)
                if fmt == "%Y":
                    dt = datetime(dt.year, 1, 1)
                return f"{dt.year}{dt.month:02d}"
            except Exception:
                continue

        try:
            dt = pd.to_datetime(date, dayfirst=False, errors='coerce')
            if pd.isna(dt):
                raise ValueError(f"Unable to parse date input '{date}'")
            return f"{dt.year}{dt.month:02d}"
        except Exception as e:
            raise ValueError(f"Unable to parse date input '{date}': {str(e)}")


class Preprocessor:
    """
    Preprocesses portfolio and factor data.
    Primary task: Calculate excess returns by subtracting risk-free rate from portfolio returns.
    """
    
    def __init__(self, portfolios, factors):
        try:
            self.portfolios = portfolios.copy()
            self.factors = factors.copy()
            
            if 'RF' not in self.factors.columns:
                raise ValueError("RF column missing in factors data")
            
            # Calculate excess returns: R_i - R_f
            self.excess = self.portfolios.sub(self.factors['RF'], axis=0)
            
        except Exception as e:
            raise ValueError(f"Error in preprocessing: {str(e)}")

    def portfolio_summary(self):
        """Calculate summary statistics for portfolios."""
        try:
            mean = self.excess.mean()
            std = self.excess.std(ddof=1)
            sharpe = mean / std * np.sqrt(12)  # Annualized Sharpe ratio
            T = self.excess.shape[0]
            
            df = pd.DataFrame({
                'Mean (monthly)': mean,
                'Std (monthly)': std,
                'Sharpe (ann)': sharpe,
                'T': T
            })
            return df
        except Exception as e:
            raise ValueError(f"Error computing portfolio summary: {str(e)}")

    def get_excess(self):
        """Return excess returns DataFrame."""
        return self.excess


class AssetPricingModel:
    """
    Runs time-series regressions for asset pricing models.
    
    Implements:
    - CAPM: R_i - R_f = alpha + beta*(R_m - R_f) + epsilon
    - Fama-French 3-Factor: R_i - R_f = alpha + beta_m*(R_m - R_f) + beta_s*SMB + beta_h*HML + epsilon
    
    Uses OLS regression from statsmodels with classical standard errors.
    """
    
    def __init__(self, excess_returns, factors):
        try:
            self.excess = excess_returns.copy()
            self.factors = factors.copy()
            self.ts_results = {}
            self.residuals = {}
            self.predicted = {}
        except Exception as e:
            raise ValueError(f"Error initializing AssetPricingModel: {str(e)}")

    def run(self, model='CAPM'):
        """
        Run time-series regressions for all portfolios.
        
        Args:
            model: 'CAPM' or 'FF3F'
            
        Returns:
            Dictionary of regression results for each portfolio
        """
        try:
            if model not in ('CAPM', 'FF3F'):
                raise ValueError("model must be 'CAPM' or 'FF3F'")
            
            if model == 'CAPM':
                X = self.factors[['Mkt-RF']].copy()
            else:
                X = self.factors[['Mkt-RF','SMB','HML']].copy()

            # Add constant (intercept) to independent variables
            X = sm.add_constant(X)
            results = {}
            resid_df = pd.DataFrame(index=self.excess.index, columns=self.excess.columns, dtype=float)
            pred_df = pd.DataFrame(index=self.excess.index, columns=self.excess.columns, dtype=float)

            # Run regression for each portfolio
            for col in self.excess.columns:
                try:
                    y = self.excess[col]
                    df = pd.concat([y, X], axis=1).dropna()
                    
                    if df.shape[0] < 6:
                        results[col] = None
                        continue
                    
                    y_clean = df.iloc[:,0]
                    X_clean = df.iloc[:,1:]
                    
                    # OLS regression with default standard errors
                    # No cov_type specified = default OLS standard errors (matches Fama-French 1996)
                    # Shanken (1992) correction is applied in Fama-MacBeth, not here, to replicate historical tests
                    model_ = sm.OLS(y_clean, X_clean).fit()
                    results[col] = model_
                    
                    pred_df[col] = model_.fittedvalues.reindex(self.excess.index)
                    resid_df[col] = model_.resid.reindex(self.excess.index)
                    
                except Exception as e:
                    print(f"Warning: Regression failed for portfolio {col}: {e}")
                    results[col] = None

            self.ts_results[model] = results
            self.residuals[model] = resid_df
            self.predicted[model] = pred_df
            
            return results
            
        except Exception as e:
            raise ValueError(f"Error running {model} model: {str(e)}")

    def summarize(self, model='CAPM'):
        """Extract key statistics from regression results."""
        try:
            if model not in self.ts_results:
                raise ValueError(f"Run the model first with .run('{model}')")
            
            res = self.ts_results[model]
            # Friendly factor labels for the per-factor beta columns
            factor_label = {'Mkt-RF': 'Mkt', 'SMB': 'SMB', 'HML': 'HML'}
            factor_order = ['Mkt-RF', 'SMB', 'HML']
            rows = []

            for port, fit in res.items():
                row = {'Portfolio': port}
                if fit is None:
                    row.update({'Alpha': np.nan, 't(Alpha)': np.nan, 'R2': np.nan,
                                'Sharpe': np.nan, 'Betas': np.nan})
                    rows.append(row)
                    continue

                alpha = fit.params.get('const', fit.params.iloc[0])
                row['Alpha'] = alpha
                row['t(Alpha)'] = fit.tvalues.get('const', np.nan)
                row['R2'] = fit.rsquared

                betas = {k: v for k, v in fit.params.items() if k != 'const'}
                # Each factor's loading and t-statistic in its own labeled column
                for f in factor_order:
                    if f in betas:
                        row[f'Beta_{factor_label[f]}'] = betas[f]
                        row[f't_Beta_{factor_label[f]}'] = fit.tvalues.get(f, np.nan)

                resid_std = fit.resid.std()
                row['Sharpe'] = (alpha / resid_std) * np.sqrt(12) if resid_std != 0 else np.nan
                # Keep the raw beta dict too; the plotting helpers read it by factor name
                row['Betas'] = betas
                rows.append(row)

            # Fixed, readable column order (only factors present in this model appear)
            cols = ['Portfolio', 'Alpha', 't(Alpha)', 'R2']
            for f in factor_order:
                cols += [f'Beta_{factor_label[f]}', f't_Beta_{factor_label[f]}']
            cols += ['Sharpe', 'Betas']

            df = pd.DataFrame(rows)
            df = df[[c for c in cols if c in df.columns]].set_index('Portfolio')
            return df
            
        except Exception as e:
            raise ValueError(f"Error creating summary for {model}: {str(e)}")


def grs_test(alpha_vec, Sigma_e, f_bar, Sigma_f, T, N, K, alpha_level=0.05):
    """
    Gibbons-Ross-Shanken (1989) test for joint significance of alphas.
    
    Tests H0: all alphas = 0 (model explains returns perfectly)
    Uses F-statistic that accounts for factor covariance and residual covariance.
    
    Args:
        alpha_vec: Vector of alphas from time-series regressions
        Sigma_e: Residual covariance matrix (N x N)
        f_bar: Mean factor returns (K x 1)
        Sigma_f: Factor covariance matrix (K x K)
        T: Number of time periods
        N: Number of portfolios
        K: Number of factors
        alpha_level: Significance level for test
        
    Returns:
        Dictionary with F-statistic, degrees of freedom, p-value, and conclusion
    """
    try:
        alpha = np.asarray(alpha_vec).reshape(-1,1)
        f_bar = np.asarray(f_bar).reshape(-1,1)
        
        Sigma_e_inv = np.linalg.inv(Sigma_e)
        Sigma_f_inv = np.linalg.inv(Sigma_f)

        numerator = float(alpha.T @ Sigma_e_inv @ alpha)
        denominator = 1.0 + float(f_bar.T @ Sigma_f_inv @ f_bar)
        grs = (T / N) * ((T - N - K) / (T - K - 1)) * (numerator / denominator)

        df1 = N
        df2 = int(T - N - K)
        p_value = 1 - stats.f.cdf(grs, df1, df2)

        conclusion = (f'Reject H0 (at least one alpha != 0) at {alpha_level}' if p_value < alpha_level 
                     else f'Fail to reject H0 (all alphas = 0) at {alpha_level}')
        
        return {
            'F_stat': float(grs),
            'df1': df1,
            'df2': df2,
            'p_value': float(p_value),
            'conclusion': conclusion
        }
    except Exception as e:
        raise ValueError(f"Error computing GRS test: {str(e)}")


class FamaMacBeth:
    """
    Fama-MacBeth (1973) two-pass cross-sectional regression procedure.
    
    Pass 1 (time-series): Estimate betas for each asset
    Pass 2 (cross-sectional): For each period t, regress returns on betas to get risk premiums (lambdas)
    Final step: Average lambdas across time and compute standard errors with Shanken (1992) correction
    """
    
    def __init__(self, excess_returns, factor_series, first_pass_betas):
        try:
            self.excess = excess_returns.copy()
            self.factors = factor_series.copy()
            self.betas = first_pass_betas.copy()
            self.T, self.N = self.excess.shape
        except Exception as e:
            raise ValueError(f"Error initializing FamaMacBeth: {str(e)}")

    def run(self, add_constant=False):
        """
        Execute Fama-MacBeth cross-sectional regressions.
        
        Args:
            add_constant: If True, include intercept in cross-sectional regressions
                         (tests zero-beta rate). Fama-French (1996) uses True.
                         
        Returns:
            Dictionary with:
            - lambdas_ts: Time series of monthly risk premiums
            - summary: Mean lambdas, standard errors (naive and Shanken-corrected), t-statistics
        """
        try:
            Beta = self.betas.copy()
            K = Beta.shape[1]
            lambdas = []

            # Run cross-sectional regression for each time period
            for t in range(self.T):
                try:
                    rt = self.excess.iloc[t, :].values  # Returns for all portfolios at time t
                    X = Beta.values  # Beta matrix (N x K)
                    
                    if add_constant:
                        X_cs = np.column_stack([np.ones(self.N), X])
                    else:
                        X_cs = X
                    
                    # Solve for lambdas: min ||r_t - X*lambda||^2
                    coef, _, _, _ = np.linalg.lstsq(X_cs, rt, rcond=None)
                    lambdas.append(coef)
                except Exception:
                    lambdas.append(np.full(X_cs.shape[1], np.nan))

            lambdas = np.vstack(lambdas)
            colnames = (['const'] if add_constant else []) + list(Beta.columns)
            lambdas_df = pd.DataFrame(lambdas, index=self.excess.index, columns=colnames)

            # Calculate mean lambdas and naive standard errors
            mean_lambda = lambdas_df.mean(axis=0)
            se_naive = lambdas_df.std(ddof=1, axis=0) / np.sqrt(self.T)
            t_naive = mean_lambda / se_naive

            # Shanken (1992) correction for errors-in-variables bias
            # Adjusts standard errors to account for beta estimation error
            F = self.factors.loc[self.excess.index]
            Sigma_f = np.cov(F.T, ddof=1)
            lam_vec = mean_lambda.values.reshape(-1,1)
            
            # Exclude intercept from Shanken correction (only factors have estimation error)
            if add_constant:
                lam_factor = lam_vec[1:]
            else:
                lam_factor = lam_vec

            try:
                Sigma_f_inv = np.linalg.inv(Sigma_f)
                factor_term = float(lam_factor.T @ Sigma_f_inv @ lam_factor)
                # Key correction: divide by T (accounts for beta estimation uncertainty)
                shanken_multiplier = np.sqrt(1.0 + factor_term / self.T)
                se_shanken = se_naive * shanken_multiplier
            except Exception:
                se_shanken = se_naive

            t_shanken = mean_lambda / se_shanken

            summary = pd.DataFrame({
                'mean_lambda': mean_lambda,
                'se_naive': se_naive,
                't_naive': t_naive,
                'se_shanken': se_shanken,
                't_shanken': t_shanken
            })

            return {
                'lambdas_ts': lambdas_df,
                'summary': summary
            }
        except Exception as e:
            raise ValueError(f"Error in Fama-MacBeth procedure: {str(e)}")


def create_capm_plots(ts_summary_capm, excess, factor_series, weighting, start_date, end_date):
    """
    Create CAPM visualization with Security Characteristic Line and Security Market Line.
    
    SCL: Shows time-series relationship between portfolio and market returns
    SML: Shows cross-sectional relationship between betas and average returns
    """
    try:
        WALL_STREET_BLUE = '#003d5b'
        ACCENT_GOLD = '#d4af37'
        
        plot_path = os.path.join(OUTPUT_DIR, f"capm_plots_{weighting}_{start_date.strftime('%Y%m')}_{end_date.strftime('%Y%m')}.pdf")
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        
        portfolio_names = excess.columns.tolist()
        port_name = portfolio_names[12] if len(portfolio_names) >= 13 else portfolio_names[0]
        
        # LEFT PLOT: Security Characteristic Line (SCL)
        port_returns = excess[port_name].values
        mkt_returns = factor_series['Mkt-RF'].values
        
        betas_dict = ts_summary_capm.loc[port_name, 'Betas']
        beta = betas_dict.get('Mkt-RF') if isinstance(betas_dict, dict) else np.nan
        alpha = ts_summary_capm.loc[port_name, 'Alpha']
        
        axes[0].scatter(mkt_returns, port_returns, alpha=0.4, s=20, color=WALL_STREET_BLUE, edgecolors='none')
        
        if not np.isnan(beta):
            x_line = np.array([mkt_returns.min(), mkt_returns.max()])
            y_line = alpha + beta * x_line
            axes[0].plot(x_line, y_line, color=ACCENT_GOLD, linewidth=3, 
                   label=f'Beta (Market Factor) = {beta:.3f}')
        
        axes[0].set_xlabel('Market Excess Return (%)', fontsize=13, fontweight='bold')
        axes[0].set_ylabel('Portfolio Excess Return (%)', fontsize=13, fontweight='bold')
        axes[0].set_title(f'Security Characteristic Line: {port_name}', fontsize=14, fontweight='bold')
        axes[0].legend(loc='best', fontsize=12, frameon=True, shadow=True)
        axes[0].grid(True, alpha=0.3, linestyle='--')
        
        # RIGHT PLOT: Security Market Line (SML)
        mean_returns = excess.mean()
        betas = ts_summary_capm['Betas'].apply(lambda x: x.get('Mkt-RF', np.nan) if isinstance(x, dict) else np.nan)
        
        valid_mask = ~(mean_returns.isna() | betas.isna())
        mean_returns_clean = mean_returns[valid_mask]
        betas_clean = betas[valid_mask]
        
        if len(mean_returns_clean) > 2:
            axes[1].scatter(betas_clean, mean_returns_clean, alpha=0.7, s=180, 
                      edgecolors=WALL_STREET_BLUE, linewidth=2, facecolors=WALL_STREET_BLUE)
            
            # Empirical SML from data
            z = np.polyfit(betas_clean, mean_returns_clean, 1)
            p = np.poly1d(z)
            x_line = np.linspace(betas_clean.min(), betas_clean.max(), 100)
            axes[1].plot(x_line, p(x_line), color=ACCENT_GOLD, linewidth=4, 
                   label=f'Market Risk Premium = {z[0]:.3f}% per month')
            
            # Theoretical SML (should pass through average market return)
            mkt_premium = factor_series['Mkt-RF'].mean()
            x_theory = np.array([0, betas_clean.max() * 1.1])
            y_theory = mkt_premium * x_theory
            axes[1].plot(x_theory, y_theory, color='#8B0000', linestyle=':', linewidth=3, alpha=0.8,
                   label=f'Theoretical SML (lambda = {mkt_premium:.3f}%)')
            
            axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
            axes[1].axvline(x=1, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
            
            axes[1].set_xlabel('Beta (Systematic Risk)', fontsize=13, fontweight='bold')
            axes[1].set_ylabel('Average Excess Return (% per month)', fontsize=13, fontweight='bold')
            axes[1].set_title('Security Market Line (Cross-Sectional)', fontsize=14, fontweight='bold')
            axes[1].legend(loc='best', fontsize=11, frameon=True, shadow=True)
            axes[1].grid(True, alpha=0.3, linestyle='--')
        
        # Add date range to title
        date_str = f"{start_date.strftime('%Y-%m')} to {end_date.strftime('%Y-%m')}"
        plt.suptitle(f'CAPM Analysis\n{date_str}', fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(plot_path, format='pdf', bbox_inches='tight')
        print(f"CAPM plots saved to {plot_path}")
        
        plt.show(block=False)
        
        return plot_path
        
    except Exception as e:
        print(f"Error creating CAPM plots: {e}")
        return None


def create_ff3f_plots(ts_summary_ff3f, excess, factor_series, weighting, start_date, end_date):
    """
    Create Fama-French 3-Factor visualization.
    
    Top row: Security Characteristic Lines for each factor (Market, Size, Value)
    Bottom row: Security Market Lines showing cross-sectional beta-return relationships
    """
    try:
        WALL_STREET_BLUE = '#003d5b'
        ACCENT_GOLD = '#d4af37'
        FACTOR_GREEN = '#2d5016'
        FACTOR_PURPLE = '#4b0082'
        
        plot_path = os.path.join(OUTPUT_DIR, f"ff3f_plots_{weighting}_{start_date.strftime('%Y%m')}_{end_date.strftime('%Y%m')}.pdf")
        
        fig = plt.figure(figsize=(20, 12))
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        portfolio_names = excess.columns.tolist()
        port_name = portfolio_names[12] if len(portfolio_names) >= 13 else portfolio_names[0]
        
        port_returns = excess[port_name].values
        
        betas_dict = ts_summary_ff3f.loc[port_name, 'Betas']
        alpha = ts_summary_ff3f.loc[port_name, 'Alpha']
        
        if isinstance(betas_dict, dict):
            beta_mkt = betas_dict.get('Mkt-RF', np.nan)
            beta_smb = betas_dict.get('SMB', np.nan)
            beta_hml = betas_dict.get('HML', np.nan)
        else:
            beta_mkt = beta_smb = beta_hml = np.nan
        
        # TOP ROW: Security Characteristic Lines
        
        # Market Factor SCL
        ax0 = fig.add_subplot(gs[0, 0])
        mkt_returns = factor_series['Mkt-RF'].values
        ax0.scatter(mkt_returns, port_returns, alpha=0.4, s=20, color=WALL_STREET_BLUE, edgecolors='none')
        if not np.isnan(beta_mkt):
            x_line = np.array([mkt_returns.min(), mkt_returns.max()])
            y_line = alpha + beta_mkt * x_line
            ax0.plot(x_line, y_line, color=ACCENT_GOLD, linewidth=3, 
                   label=f'Beta (Market) = {beta_mkt:.3f}')
        ax0.set_xlabel('Market Excess Return (%)', fontsize=11, fontweight='bold')
        ax0.set_ylabel('Portfolio Excess Return (%)', fontsize=11, fontweight='bold')
        ax0.set_title(f'SCL: Market Factor ({port_name})', fontsize=12, fontweight='bold')
        ax0.legend(fontsize=10, frameon=True, shadow=True)
        ax0.grid(True, alpha=0.3, linestyle='--')
        
        # Size Factor SCL
        ax1 = fig.add_subplot(gs[0, 1])
        smb_returns = factor_series['SMB'].values
        ax1.scatter(smb_returns, port_returns, alpha=0.4, s=20, color=FACTOR_GREEN, edgecolors='none')
        if not np.isnan(beta_smb):
            x_line = np.array([smb_returns.min(), smb_returns.max()])
            y_line = alpha + beta_smb * x_line
            ax1.plot(x_line, y_line, color=ACCENT_GOLD, linewidth=3, 
                   label=f'Beta (Size) = {beta_smb:.3f}')
        ax1.set_xlabel('SMB Return (%)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Portfolio Excess Return (%)', fontsize=11, fontweight='bold')
        ax1.set_title(f'SCL: Size Factor ({port_name})', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=10, frameon=True, shadow=True)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Value Factor SCL
        ax2 = fig.add_subplot(gs[0, 2])
        hml_returns = factor_series['HML'].values
        ax2.scatter(hml_returns, port_returns, alpha=0.4, s=20, color=FACTOR_PURPLE, edgecolors='none')
        if not np.isnan(beta_hml):
            x_line = np.array([hml_returns.min(), hml_returns.max()])
            y_line = alpha + beta_hml * x_line
            ax2.plot(x_line, y_line, color=ACCENT_GOLD, linewidth=3, 
                   label=f'Beta (Value) = {beta_hml:.3f}')
        ax2.set_xlabel('HML Return (%)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Portfolio Excess Return (%)', fontsize=11, fontweight='bold')
        ax2.set_title(f'SCL: Value Factor ({port_name})', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=10, frameon=True, shadow=True)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        # BOTTOM ROW: Security Market Lines
        mean_returns = excess.mean()
        
        # Extract betas for all portfolios
        betas_mkt = ts_summary_ff3f['Betas'].apply(lambda x: x.get('Mkt-RF', np.nan) if isinstance(x, dict) else np.nan)
        betas_smb = ts_summary_ff3f['Betas'].apply(lambda x: x.get('SMB', np.nan) if isinstance(x, dict) else np.nan)
        betas_hml = ts_summary_ff3f['Betas'].apply(lambda x: x.get('HML', np.nan) if isinstance(x, dict) else np.nan)
        
        # Market Beta SML
        ax3 = fig.add_subplot(gs[1, 0])
        valid_mask_mkt = ~(mean_returns.isna() | betas_mkt.isna())
        mean_returns_mkt = mean_returns[valid_mask_mkt]
        betas_mkt_clean = betas_mkt[valid_mask_mkt]
        
        if len(mean_returns_mkt) > 2:
            ax3.scatter(betas_mkt_clean, mean_returns_mkt, alpha=0.7, s=130, 
                      edgecolors=WALL_STREET_BLUE, linewidth=2, facecolors=WALL_STREET_BLUE)
            
            z = np.polyfit(betas_mkt_clean, mean_returns_mkt, 1)
            p = np.poly1d(z)
            x_line = np.linspace(betas_mkt_clean.min(), betas_mkt_clean.max(), 100)
            ax3.plot(x_line, p(x_line), color=ACCENT_GOLD, linewidth=3, 
                   label=f'Risk Premium = {z[0]:.3f}%')
            
            ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
            ax3.set_xlabel('Market Beta', fontsize=11, fontweight='bold')
            ax3.set_ylabel('Avg Excess Return (% per month)', fontsize=11, fontweight='bold')
            ax3.set_title('SML: Market Factor (RMRF)', fontsize=12, fontweight='bold')
            ax3.legend(fontsize=10, frameon=True, shadow=True)
            ax3.grid(True, alpha=0.3, linestyle='--')
        
        # SMB Beta SML
        ax4 = fig.add_subplot(gs[1, 1])
        valid_mask_smb = ~(mean_returns.isna() | betas_smb.isna())
        mean_returns_smb = mean_returns[valid_mask_smb]
        betas_smb_clean = betas_smb[valid_mask_smb]
        
        if len(mean_returns_smb) > 2:
            ax4.scatter(betas_smb_clean, mean_returns_smb, alpha=0.7, s=130, 
                      edgecolors=FACTOR_GREEN, linewidth=2, facecolors=FACTOR_GREEN)
            
            z = np.polyfit(betas_smb_clean, mean_returns_smb, 1)
            p = np.poly1d(z)
            x_line = np.linspace(betas_smb_clean.min(), betas_smb_clean.max(), 100)
            ax4.plot(x_line, p(x_line), color=ACCENT_GOLD, linewidth=3, 
                   label=f'Risk Premium = {z[0]:.3f}%')
            
            ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
            ax4.set_xlabel('SMB Beta', fontsize=11, fontweight='bold')
            ax4.set_ylabel('Avg Excess Return (% per month)', fontsize=11, fontweight='bold')
            ax4.set_title('SML: Size Factor (SMB)', fontsize=12, fontweight='bold')
            ax4.legend(fontsize=10, frameon=True, shadow=True)
            ax4.grid(True, alpha=0.3, linestyle='--')
        
        # HML Beta SML
        ax5 = fig.add_subplot(gs[1, 2])
        valid_mask_hml = ~(mean_returns.isna() | betas_hml.isna())
        mean_returns_hml = mean_returns[valid_mask_hml]
        betas_hml_clean = betas_hml[valid_mask_hml]
        
        if len(mean_returns_hml) > 2:
            ax5.scatter(betas_hml_clean, mean_returns_hml, alpha=0.7, s=130, 
                      edgecolors=FACTOR_PURPLE, linewidth=2, facecolors=FACTOR_PURPLE)
            
            z = np.polyfit(betas_hml_clean, mean_returns_hml, 1)
            p = np.poly1d(z)
            x_line = np.linspace(betas_hml_clean.min(), betas_hml_clean.max(), 100)
            ax5.plot(x_line, p(x_line), color=ACCENT_GOLD, linewidth=3, 
                   label=f'Risk Premium = {z[0]:.3f}%')
            
            ax5.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
            ax5.set_xlabel('HML Beta', fontsize=11, fontweight='bold')
            ax5.set_ylabel('Avg Excess Return (% per month)', fontsize=11, fontweight='bold')
            ax5.set_title('SML: Value Factor (HML)', fontsize=12, fontweight='bold')
            ax5.legend(fontsize=10, frameon=True, shadow=True)
            ax5.grid(True, alpha=0.3, linestyle='--')
        
        # Add date range to title
        date_str = f"{start_date.strftime('%Y-%m')} to {end_date.strftime('%Y-%m')}"
        plt.suptitle(f'Fama-French 3-Factor Model Analysis\n{date_str}',
                    fontsize=18, fontweight='bold', y=0.98)
        fig.savefig(plot_path, format='pdf', bbox_inches='tight')
        print(f"FF3F plots saved to {plot_path}")

        plt.show(block=False)

        return plot_path
        
    except Exception as e:
        print(f"Error creating FF3F plots: {e}")
        return None

def create_alpha_correlation_heatmap(excess, ts_summary_ff3f, weighting, start_date, end_date):
    """
    Create alpha bar chart showing trading opportunities.
    
    Shows portfolio alphas sorted by magnitude to identify long (green) and short (red) candidates.
    Date range is displayed in the title for reference.
    """
    try:
        # Alphas are already in percentage points (monthly)
        alphas = ts_summary_ff3f['Alpha']
        
        # Create figure with single plot
        fig, ax = plt.subplots(1, 1, figsize=(16, 10))
        
        # Alpha bar chart sorted by magnitude
        alphas_sorted = alphas.sort_values()
        colors = ['#d62728' if x < 0 else '#2ca02c' for x in alphas_sorted]
        
        alphas_sorted.plot(kind='barh', color=colors, ax=ax, edgecolor='black', linewidth=0.5)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
        ax.set_xlabel('Alpha (% per month)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Portfolio', fontsize=13, fontweight='bold')
        ax.set_title('Portfolio Alphas: Long (Green) vs Short (Red)',
                     fontsize=15, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Annotate best long and short opportunities
        top_alpha = alphas_sorted.iloc[-1]
        bottom_alpha = alphas_sorted.iloc[0]
        
        ax.text(0.98, 0.98, f"Best Long:\n{alphas_sorted.index[-1]}\nAlpha = {top_alpha:.3f}%",
                 transform=ax.transAxes, fontsize=12, fontweight='bold',
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7, 
                          edgecolor='darkgreen', linewidth=2))
        
        ax.text(0.98, 0.02, f"Best Short:\n{alphas_sorted.index[0]}\nAlpha = {bottom_alpha:.3f}%",
                 transform=ax.transAxes, fontsize=12, fontweight='bold',
                 verticalalignment='bottom', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7, 
                          edgecolor='darkred', linewidth=2))
        
        # Add date range in title
        date_str = f"{start_date.strftime('%Y-%m')} to {end_date.strftime('%Y-%m')}"
        plt.suptitle(f'Portfolio Alpha Analysis\n{date_str}',
                    fontsize=18, fontweight='bold', y=0.98)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        
        plot_path = os.path.join(OUTPUT_DIR,
            f"alpha_analysis_{weighting}_{start_date.strftime('%Y%m')}_{end_date.strftime('%Y%m')}.pdf")
        
        fig.savefig(plot_path, format='pdf', bbox_inches='tight')
        print(f"Alpha analysis plot saved to {plot_path}")
        
        plt.show(block=False)
        return plot_path
        
    except Exception as e:
        print(f"Error creating alpha analysis plot: {e}")
        return None

def export_to_excel(path, inputs_info, portfolio_summary, ts_summary_capm, ts_summary_ff3f,
                    residuals_capm, residuals_ff3f, factor_cov, residual_cov_capm,
                    residual_cov_ff3f, grs_results_capm, grs_results_ff3f,
                    fm_capm, fm_ff3f, factor_series, factors):
    """
    Export all results to Excel workbook with multiple sheets.
    
    Sheets include:
    - Main_Summary: Run configuration and key metrics
    - Portfolio_Summary: Descriptive statistics for each portfolio
    - TS_CAPM_Summary / TS_FF3F_Summary: Time-series regression results
    - ResidualCov: Covariance matrices of residuals
    - FactorCov: Covariance matrix of factors
    - GRS_Results: Test statistics for model fit
    - FM_Outputs: Fama-MacBeth risk premiums and time series
    """
    try:
        excel_path = os.path.join(OUTPUT_DIR, path)
        
        with pd.ExcelWriter(excel_path, engine='openpyxl') as w:
            # Main configuration and summary statistics
            main = pd.DataFrame.from_dict(inputs_info, orient='index', columns=['Value'])
            main.to_excel(w, sheet_name='Main_Summary')

            portfolio_summary.to_excel(w, sheet_name='Portfolio_Summary')

            # Drop the raw beta dict (used only by the plots); the workbook keeps the
            # readable per-factor Beta_* and t_Beta_* columns instead.
            ts_summary_capm.drop(columns=['Betas'], errors='ignore').to_excel(w, sheet_name='TS_CAPM_Summary')
            ts_summary_ff3f.drop(columns=['Betas'], errors='ignore').to_excel(w, sheet_name='TS_FF3F_Summary')

            pd.DataFrame(residual_cov_capm, index=portfolio_summary.index,
                        columns=portfolio_summary.index).to_excel(w, sheet_name='ResidualCov_CAPM')
            pd.DataFrame(residual_cov_ff3f, index=portfolio_summary.index,
                        columns=portfolio_summary.index).to_excel(w, sheet_name='ResidualCov_FF3F')

            factor_cov_df = pd.DataFrame(factor_cov,
                                index=factor_series.columns,
                                columns=factor_series.columns)
            factor_cov_df.to_excel(w, sheet_name='FactorCov')

            # GRS test results for both models
            grs_combined = pd.DataFrame({
                'Metric': ['F_stat', 'df1', 'df2', 'p_value', 'conclusion'],
                'CAPM': [grs_results_capm.get('F_stat', np.nan),
                        grs_results_capm.get('df1', np.nan),
                        grs_results_capm.get('df2', np.nan),
                        grs_results_capm.get('p_value', np.nan),
                        grs_results_capm.get('conclusion', '')],
                'FF3F': [grs_results_ff3f.get('F_stat', np.nan),
                        grs_results_ff3f.get('df1', np.nan),
                        grs_results_ff3f.get('df2', np.nan),
                        grs_results_ff3f.get('p_value', np.nan),
                        grs_results_ff3f.get('conclusion', '')]
            })
            grs_combined.to_excel(w, sheet_name='GRS_Results', index=False)

            # GRS Calculation Components - CAPM
            grs_comp_capm = pd.DataFrame(index=portfolio_summary.index)
            grs_comp_capm['Alpha'] = ts_summary_capm['Alpha']
            grs_comp_capm['t(Alpha)'] = ts_summary_capm['t(Alpha)']
            grs_comp_capm.to_excel(w, sheet_name='GRS_Components_CAPM')

            # Add residual covariance matrix for CAPM on same sheet, below
            pd.DataFrame(residual_cov_capm, 
                        index=portfolio_summary.index,
                        columns=portfolio_summary.index).to_excel(w, sheet_name='GRS_Components_CAPM', 
                                                                    startrow=len(grs_comp_capm)+3)

            # GRS Calculation Components - FF3F
            grs_comp_ff3f = pd.DataFrame(index=portfolio_summary.index)
            grs_comp_ff3f['Alpha'] = ts_summary_ff3f['Alpha']
            grs_comp_ff3f['t(Alpha)'] = ts_summary_ff3f['t(Alpha)']
            grs_comp_ff3f.to_excel(w, sheet_name='GRS_Components_FF3F')

            # Add residual covariance matrix for FF3F on same sheet, below
            pd.DataFrame(residual_cov_ff3f, 
                        index=portfolio_summary.index,
                        columns=portfolio_summary.index).to_excel(w, sheet_name='GRS_Components_FF3F', 
                                                                    startrow=len(grs_comp_ff3f)+3)

            # Factor statistics (used in GRS denominator)
            factor_stats = pd.DataFrame({
                'Mean': factors[factor_series.columns].mean(),
                'Std': factors[factor_series.columns].std()
            })
            factor_stats.to_excel(w, sheet_name='GRS_Factor_Stats')

            # Fama-MacBeth summary and time series
            fm_capm_summary = fm_capm['summary'].copy()
            fm_ff3f_summary = fm_ff3f['summary'].copy()
            fm_capm_summary.columns = pd.MultiIndex.from_product([['CAPM'], fm_capm_summary.columns])
            fm_ff3f_summary.columns = pd.MultiIndex.from_product([['FF3F'], fm_ff3f_summary.columns])
            fm_combined_summary = pd.concat([fm_capm_summary, fm_ff3f_summary], axis=1)

            fm_capm_lambdas = fm_capm['lambdas_ts'].copy()
            fm_ff3f_lambdas = fm_ff3f['lambdas_ts'].copy()
            fm_capm_lambdas.columns = pd.MultiIndex.from_product([['CAPM'], fm_capm_lambdas.columns])
            fm_ff3f_lambdas.columns = pd.MultiIndex.from_product([['FF3F'], fm_ff3f_lambdas.columns])
            fm_combined_lambdas = pd.concat([fm_capm_lambdas, fm_ff3f_lambdas], axis=1)

            fm_combined_summary.to_excel(w, sheet_name='FM_Outputs', startrow=0)
            fm_combined_lambdas.to_excel(w, sheet_name='FM_Outputs', startrow=fm_combined_summary.shape[0]+3)

        print(f"Exported results to {excel_path}")
        
    except Exception as e:
        raise ValueError(f"Error exporting to Excel: {str(e)}")


def main():
    """Main execution function with user input and analysis pipeline."""
    print("=== Asset Pricing Model Testing Framework ===\n")

    # Date input validation
    while True:
        try:
            start_input = input("Enter start date (e.g., 2010-01, 201001, Jan-2010) [July 1926 or later]: ").strip()
            if not start_input:
                print("Error: Start date cannot be empty. Please try again.\n")
                continue
                
            start = int(DateUtils.parse_flexible_month(start_input))
            
            if start < 192607:
                print("Error: Start date must be July 1926 or later. Please try again.\n")
                continue
            if start > 202508:
                print("Error: Start date must be August 2025 or earlier. Please try again.\n")
                continue
            
            break
            
        except ValueError as e:
            print(f"Error: {e}. Please try again.\n")
        except Exception as e:
            print(f"Unexpected error: {e}. Please try again.\n")

    while True:
        try:
            end_input = input("Enter end date (e.g., 2020-12, 202012) [August 2025 or earlier]: ").strip()
            if not end_input:
                print("Error: End date cannot be empty. Please try again.\n")
                continue
                
            end = int(DateUtils.parse_flexible_month(end_input))
            
            if end < 192607:
                print("Error: End date must be July 1926 or later. Please try again.\n")
                continue
            if end > 202508:
                print("Error: End date must be August 2025 or earlier. Please try again.\n")
                continue
            if start > end:
                print("Error: Start date cannot be after end date. Please try again.\n")
                continue
            if start == end:
                print("Error: Start date and end date cannot be the same. Need at least 2 months of data. Please try again.\n")
                continue
            
            break
            
        except ValueError as e:
            print(f"Error: {e}. Please try again.\n")
        except Exception as e:
            print(f"Unexpected error: {e}. Please try again.\n")

    # Weighting scheme selection
    while True:
        weighting_input = input("Portfolio weighting (Value / Equal) [default: Equal]: ").strip()
        if not weighting_input:
            weighting = 'equal'
            break
        
        weighting_input = weighting_input.lower()
        if weighting_input in ['value', 'v', 'val', 'vw']:
            weighting = 'value'
            break
        elif weighting_input in ['equal', 'e', 'eq', 'ew']:
            weighting = 'equal'
            break
        else:
            print("Error: Please enter 'Value' or 'Equal'. Try again.\n")

    # Model selection
    while True:
        model_choice = input("Model choice (CAPM / FF3F / Both) [default: Both]: ").strip().upper()
        if not model_choice:
            model_choice = 'BOTH'
            break
        
        if model_choice in ('CAPM', 'FF3F', 'BOTH'):
            break
        else:
            print("Error: Please enter 'CAPM', 'FF3F', or 'Both'. Try again.\n")

    run_analysis(start, end, weighting, model_choice)


def run_analysis(start, end, weighting, model_choice):
    """Run the full asset-pricing pipeline for a given configuration.

    Non-interactive entry point used by reproduce.py. Interactive input
    collection is handled separately by main().
    """
    print(f"\n{'='*60}")
    print(f"Configuration:")
    print(f"  Date Range: {start} to {end}")
    print(f"  Weighting: {weighting.capitalize()}")
    print(f"  Model: {model_choice}")
    print(f"{'='*60}\n")

    # Data retrieval
    try:
        retriever = DataRetriever(start, end, weighting, cache_dir=DATA_DIR)
        portfolios = retriever.download_25_portfolios()
        factors = retriever.download_factors()

        if portfolios is None or factors is None:
            print("Failed to download datasets. Exiting.")
            return

        portfolios, factors = retriever.align_data(portfolios, factors)

    except Exception as e:
        print(f"Error during data retrieval: {e}")
        return

    # Preprocessing
    try:
        pre = Preprocessor(portfolios, factors)
        portfolio_summary = pre.portfolio_summary()
        excess = pre.get_excess()
        print("Preprocessing complete\n")
        
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        return

    # Factor series preparation
    try:
        factor_cols = [c for c in ['Mkt-RF','SMB','HML'] if c in factors.columns]
        factor_series = factors[factor_cols]
        print("Factor series prepared\n")
        
    except Exception as e:
        print(f"Error preparing factors: {e}")
        return

    # Time-series regressions
    try:
        print("Running time-series regressions...")
        apm = AssetPricingModel(excess, factor_series)
        
        ts_capm = apm.run(model='CAPM')
        print("CAPM regressions complete")
        
        ts_ff3f = apm.run(model='FF3F')
        print("FF3F regressions complete\n")

        ts_summary_capm = apm.summarize('CAPM')
        ts_summary_ff3f = apm.summarize('FF3F')
        
    except Exception as e:
        print(f"Error during time-series regressions: {e}")
        return

    # Covariance matrices
    try:
        print("Computing covariance matrices...")
        resid_capm = apm.residuals['CAPM'].dropna(how='all')
        resid_ff3f = apm.residuals['FF3F'].dropna(how='all')
        
        Sigma_e_capm = np.cov(resid_capm.dropna(axis=1).values.T, ddof=1)
        Sigma_e_ff3f = np.cov(resid_ff3f.dropna(axis=1).values.T, ddof=1)
        
        F = factor_series.loc[excess.index].dropna()
        Sigma_f = np.cov(F.values.T, ddof=1)
        fbar = F.mean(axis=0).values
        
        T = excess.shape[0]
        N = excess.shape[1]
        K = F.shape[1]
        print("Covariance matrices computed\n")
        
    except Exception as e:
        print(f"Error computing covariance matrices: {e}")
        return

    # GRS tests
    try:
        print("Running GRS tests...")
        
        def extract_alpha_vec(ts_results):
            """Extract vector of alphas from regression results."""
            return np.array([float(fit.params.get('const', np.nan)) if fit is not None else np.nan
                           for fit in ts_results.values()])

        alpha_capm = extract_alpha_vec(ts_capm)
        alpha_ff3f = extract_alpha_vec(ts_ff3f)

        if not np.isnan(alpha_capm).all():
            grs_capm = grs_test(alpha_capm, Sigma_e_capm, fbar, Sigma_f, T, N, K)
            print(f"CAPM GRS: F={grs_capm['F_stat']:.4f}, p={grs_capm['p_value']:.4f}")
        else:
            grs_capm = {'F_stat': np.nan, 'df1': np.nan, 'df2': np.nan, 'p_value': np.nan, 'conclusion': 'N/A'}
            print("CAPM GRS test skipped (insufficient data)")
        
        if not np.isnan(alpha_ff3f).all():
            grs_ff3f = grs_test(alpha_ff3f, Sigma_e_ff3f, fbar, Sigma_f, T, N, K)
            print(f"FF3F GRS: F={grs_ff3f['F_stat']:.4f}, p={grs_ff3f['p_value']:.4f}\n")
        else:
            grs_ff3f = {'F_stat': np.nan, 'df1': np.nan, 'df2': np.nan, 'p_value': np.nan, 'conclusion': 'N/A'}
            print("FF3F GRS test skipped (insufficient data)\n")
        
    except Exception as e:
        print(f"Error during GRS tests: {e}")
        grs_capm = {'F_stat': np.nan, 'df1': np.nan, 'df2': np.nan, 'p_value': np.nan, 'conclusion': 'Error'}
        grs_ff3f = {'F_stat': np.nan, 'df1': np.nan, 'df2': np.nan, 'p_value': np.nan, 'conclusion': 'Error'}

    # Extract betas for Fama-MacBeth
    try:
        print("Extracting betas for Fama-MacBeth...")
        
        def extract_betas(ts_results, factors_list):
            """Extract beta coefficients from time-series regressions."""
            rows, names = [], []
            for p, fit in ts_results.items():
                names.append(p)
                rows.append([fit.params.get(f, np.nan) if fit is not None else np.nan 
                           for f in factors_list])
            return pd.DataFrame(rows, index=names, columns=factors_list)

        betas_capm = extract_betas(ts_capm, ['Mkt-RF'])
        betas_ff3f = extract_betas(ts_ff3f, factor_cols)
        print("Betas extracted\n")
        
    except Exception as e:
        print(f"Error extracting betas: {e}")
        return

    # Fama-MacBeth cross-sectional regressions
    try:
        print("Running Fama-MacBeth procedures...")
        
        # Note: add_constant=True matches Fama-French (1996) specification
        # This includes an intercept (zero-beta rate) in cross-sectional regressions
        fm_capm = FamaMacBeth(excess, factor_series, betas_capm).run(add_constant=True)
        print("CAPM Fama-MacBeth complete")
        
        fm_ff3f = FamaMacBeth(excess, factor_series, betas_ff3f).run(add_constant=True)
        print("FF3F Fama-MacBeth complete\n")
        
    except Exception as e:
        print(f"Error during Fama-MacBeth procedures: {e}")
        return

    # Visualization
    try:
        print("Creating visualizations...")
        
        if model_choice in ('CAPM', 'BOTH'):
            capm_path = create_capm_plots(
                ts_summary_capm,
                excess,
                factor_series,
                weighting,
                retriever.start_date,
                retriever.end_date
            )
        
        if model_choice in ('FF3F', 'BOTH'):
            ff3f_path = create_ff3f_plots(
                ts_summary_ff3f,
                excess,
                factor_series,
                weighting,
                retriever.start_date,
                retriever.end_date
            )
            
    except Exception as e:
        print(f"Warning: Visualization creation failed: {e}")

    # Alpha-correlation analysis
    try:
        print("Creating alpha-correlation analysis...")
        alpha_corr_path = create_alpha_correlation_heatmap(
            excess,
            ts_summary_ff3f,
            weighting,
            retriever.start_date,
            retriever.end_date
        )
    except Exception as e:
        print(f"Warning: Alpha-correlation plot failed: {e}")

    # Excel export
    try:
        print("\nExporting results to Excel...")
        
        inputs_info = {
            'Start Date': str(retriever.start_date.date()),
            'End Date': str(retriever.end_date.date()),
            'Weighting': weighting.capitalize(),
            'Model Choice': model_choice,
            'Number of Portfolios': N,
            'Time Periods': T,
            'Average R² (CAPM)': ts_summary_capm['R2'].mean(),
            'Average R² (FF3F)': ts_summary_ff3f['R2'].mean()
        }

        out_path = f"asset_pricing_results_{weighting}_{retriever.start_date.strftime('%Y%m')}_{retriever.end_date.strftime('%Y%m')}.xlsx"
        
        export_to_excel(
            out_path,
            inputs_info,
            portfolio_summary,
            ts_summary_capm,
            ts_summary_ff3f,
            resid_capm,
            resid_ff3f,
            Sigma_f,
            Sigma_e_capm,
            Sigma_e_ff3f,
            grs_capm,
            grs_ff3f,
            fm_capm,
            fm_ff3f,
            factor_series,
            factors
        )
        
    except Exception as e:
        print(f"Error exporting results: {e}")
        return

    # Summary output
    print("\n" + "="*60)
    print("Processing complete!")
    print(f"Results saved to: {os.path.join(os.getcwd(), out_path)}")
    if model_choice in ('CAPM', 'BOTH') and 'capm_path' in locals() and capm_path:
        print(f"CAPM plots saved to: {capm_path}")
    if model_choice in ('FF3F', 'BOTH') and 'ff3f_path' in locals() and ff3f_path:
        print(f"FF3F plots saved to: {ff3f_path}")
    if 'alpha_corr_path' in locals() and alpha_corr_path:
        print(f"Alpha-correlation plot: {alpha_corr_path}")
    print("="*60)
    print("\nPlots are displayed. Close them manually when done.")
    plt.show()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        print("Please check your inputs and try again.")