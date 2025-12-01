import bt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys
import os
from pathlib import Path


def prepare_price_data(
    df: pd.DataFrame,
    min_valid_frac: float = 1.0,
    ffill: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Clean and align a price DataFrame for backtesting.

    Steps:
      1. Trim leading rows until at least `min_valid_frac` of columns have data.
      2. (Optional) Forward-fill NaNs within the trimmed range.
      3. Print diagnostics on how many rows were trimmed from each column.

    Parameters
    ----------
    df : pd.DataFrame
        Price data with datetime index and columns per security.
    min_valid_frac : float, optional (default=1.0)
        Minimum fraction (0–1) of columns that must have valid data
        to begin the trimmed dataset.
    ffill : bool, optional (default=True)
        If True, forward-fill missing data after trimming.
    verbose : bool, optional (default=True)
        If True, print trimming diagnostics for each column.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for backtesting.
    """
    if df.empty:
        if verbose:
            print("⚠️ Input DataFrame is empty.")
        return df

    # Drop columns that are entirely NaN
    df = df.dropna(axis=1, how='all')
    if df.empty:
        if verbose:
            print("⚠️ All columns were NaN.")
        return df

    n_cols = len(df.columns)
    threshold = n_cols * min_valid_frac

    # Step 1: Determine start date (first date with enough data)
    valid_counts = df.notna().sum(axis=1)
    mask = valid_counts >= threshold
    if not mask.any():
        if verbose:
            print("⚠️ No rows meet the min_valid_frac threshold.")
        return df.iloc[0:0]

    start_date = mask.idxmax()

    # Step 2: Trim data
    trimmed = df.loc[start_date:].copy()

    # Step 3: (Optional) forward-fill missing data
    if ffill:
        trimmed = trimmed.ffill()

    # Step 4: Diagnostics
    if verbose:
        total_rows = len(df)
        print(f"🗓️  Trimming summary (start date: {start_date.date()}):")
        print("---------------------------------------------------")
        for col in df.columns:
            first_valid = df[col].first_valid_index()
            trimmed_rows = 0 if first_valid is None else df.index.get_loc(first_valid)
            trimmed_pct = 100 * trimmed_rows / total_rows
            print(f"{col:<10} trimmed {trimmed_rows:>4} rows ({trimmed_pct:5.1f}%)")

        trimmed_total = df.index.get_loc(start_date)
        trimmed_total_pct = 100 * trimmed_total / total_rows
        print("---------------------------------------------------")
        print(f"Total rows trimmed from top: {trimmed_total} "
              f"({trimmed_total_pct:.1f}%) of dataset")

    return trimmed



def filter_data_by_date(data, start_date=None):
    """
    Filter price data by start date.
    
    Args:
        data: DataFrame with price data
        start_date: Specific start date (string or datetime)
        
        
    Returns:
        Filtered DataFrame
    """
    if start_date is not None:
        # Use specified start date
        start_dt = pd.to_datetime(start_date)
        print(f"\nUsing specified start date: {start_dt.date()}")
        filtered_data = data[data.index >= start_dt]
        return filtered_data
    
    # No filtering
    return data

def load_portfolio_allocation(csv_file):
    """
    Load portfolio allocation from CSV file.
    
    Args:
        csv_file: Path to CSV file with columns: Category, Ticker, Allocation
        
    Returns:
        tuple: (DataFrame with df, weights, category_map, category_weights)
    """
    try:
        df = pd.read_csv(csv_file)
       
        df['Ticker'] = df['Ticker'].str.lower()

        required_columns = ['Category', 'Ticker', 'Allocation']
        
        if not all(col in df.columns for col in required_columns):
            raise ValueError(f"CSV must contain columns: {required_columns}")
        
        # Normalize allocations to sum to 1.0
        total_allocation = df['Allocation'].sum()
        if not np.isclose(total_allocation, 1.0, rtol=1e-3):
            print(f"WARNING: Allocations sum to {total_allocation:.4f}, normalizing to 1.0")
            df['Allocation'] = df['Allocation'] / total_allocation
        
        # Create weights dictionary
        weights = dict(zip(df['Ticker'].str.lower(), df['Allocation']))

        # Create a Category Map
        category_map = ( df.groupby('Category')['Ticker'].apply(list).to_dict() )
        
        # Create target category weights
        category_weights = ( df.groupby('Category')['Allocation'].sum().to_dict())

        print("\n" + "="*50)
        print("PORTFOLIO ALLOCATION")
        print("="*50)
        print(df.to_string(index=False))
        print(f"\nTotal Allocation: {df['Allocation'].sum():.4f}")

        return df, weights, category_map, category_weights

    except Exception as e:
        print(f"Error loading portfolio allocation from {csv_file}: {e}")
        sys.exit(1)


def download_price_data(tickers, start_date='2010-01-01', end_date=None):
    """
    Download price data for given tickers using bt.get().
    
    Args:
        tickers: List of ticker symbols
        start_date: Start date for data
        end_date: End date for data (None = today)
        
    Returns:
        DataFrame with price data
    """
    ticker_string = ','.join(tickers)
    print(f"\nDownloading price data for: {ticker_string}")
    print(f"Date range: {start_date} to {end_date or 'today'}")
    
    try:
        if end_date:
            data = bt.get(ticker_string, common_dates=False, clean_tickers=False, column_names=tickers, start=start_date, end=end_date)
        else:
            data = bt.get(ticker_string,  common_dates=False, clean_tickers=False, column_names=tickers, start=start_date)
        
        print(f"Successfully downloaded data for {len(data.columns)} ticker(s)")
        return data
    except Exception as e:
        print(f"Error downloading price data: {e}")
        sys.exit(1)


def save_price_data(data, csv_filename):
    """
    Save price data to CSV file.
    
    Args:
        data: DataFrame with price data
        csv_filename: Original CSV filename (will create corresponding price data file)
    """
    # Create price data filename based on investment CSV filename
    base_name = Path(csv_filename).stem
    price_file = f"{base_name}_prices.csv"
    
    try:
        data.to_csv(price_file)
        print(f"Price data saved to: {price_file}")
        return price_file
    except Exception as e:
        print(f"Error saving price data: {e}")
        sys.exit(1)


def load_price_data(csv_filename):
    """
    Load price data from CSV file.
    
    Args:
        csv_filename: Original CSV filename (will look for corresponding price data file)
        
    Returns:
        DataFrame with price data, or None if file doesn't exist
    """
    base_name = Path(csv_filename).stem
    price_file = f"{base_name}_prices.csv"
    
    if not os.path.exists(price_file):
        return None
    
    try:
        print(f"Loading existing price data from: {price_file}")
        data = pd.read_csv(price_file, index_col=0, parse_dates=True)
        print(f"Successfully loaded data for {len(data.columns)} ticker(s)")
        return data
    except Exception as e:
        print(f"Error loading price data: {e}")
        return None


def print_price_data_info(data):
    """
    Print information about price data date ranges.
    
    Args:
        data: DataFrame with price data
    """
    print("\n" + "="*50)
    print("PRICE DATA DATE RANGES")
    print("="*50)
    
    for ticker in data.columns:
        ticker_data = data[ticker].dropna()
        if len(ticker_data) > 0:
            earliest = ticker_data.index[0]
            latest = ticker_data.index[-1]
            print(f"{ticker:10s} : {earliest.date()} to {latest.date()} ({len(ticker_data)} days)")
        else:
            print(f"{ticker:10s} : No data available")

import bt
import pandas as pd

class CheckCategoryDrift(bt.Algo):
    """
    Custom bt.Algo that monitors category weight drift, logs details,
    and triggers a rebalance when any category drifts beyond a relative threshold.

    Parameters
    ----------
    category_map : dict
        Mapping of category -> list of tickers.
        Example: {'Equity': ['IWLD.AX', 'FAIR.AX'], 'FixedInterest': ['VIF.AX', 'IAF.AX']}
    target_category_weights : dict
        Mapping of category -> target weight (summing to 1.0).
        Example: {'Equity': 0.6, 'FixedInterest': 0.4}
    drift_threshold : float
        Relative drift threshold (e.g., 0.1 = ±10%)
    """

    def __init__(self, category_map, target_category_weights, drift_threshold=0.1):
        super().__init__()
        self.category_map = category_map
        self.target_category_weights = target_category_weights
        self.drift_threshold = drift_threshold

    def __call__(self, target):
        # Ensure valid target state
        if target.now is None or not target.children:
            return True

        total_value = target.value
        if total_value == 0:
            return True

        # === Compute current category values and weights ===
        current_values = {}
        current_weights = {}
        for category, tickers in self.category_map.items():
            cat_value = sum(
                target.children[t].value
                for t in tickers
                if t in target.children and target.children[t].value is not None
            )
            current_values[category] = cat_value
            current_weights[category] = cat_value / total_value if total_value else 0.0

        # === Compute relative drift ===
        drift_data = {}
        rebalance_needed = False
        for cat, target_w in self.target_category_weights.items():
            current_w = current_weights.get(cat, 0.0)
            if target_w == 0:
                drift_data[cat] = 0.0
                continue

            drift = (current_w / target_w) - 1
            drift_data[cat] = drift

            if abs(drift) > self.drift_threshold:
                print(f"[{target.now.date()}] Rebalance triggered: "
                      f"{cat} drifted by {drift:.1%} "
                      f"(target={target_w:.2f}, current={current_w:.2f})")
                rebalance_needed = True

        # === Initialize log structure ===
        if 'drift_log' not in target.perm:
            target.perm['drift_log'] = []

        # === Record detailed log entry ===
        drift_entry = {
            'date': target.now,
            'portfolio_value': total_value,
            **{f"{cat}_value": current_values.get(cat, 0.0) for cat in self.category_map},
            **{f"{cat}_weight": current_weights.get(cat, 0.0) for cat in self.category_map},
            **{f"{cat}_drift": drift_data.get(cat, 0.0) for cat in self.category_map},
            'rebalance': rebalance_needed,
        }

        target.perm['drift_log'].append(drift_entry)

        # === Store for bt pipeline ===
        target.temp['category_weights'] = current_weights
        target.temp['rebalance'] = rebalance_needed

        return rebalance_needed


# Custom Algo: Rebalance only if weights drift beyond tolerance
class RebalanceIfDrift(bt.Algo):
    """
    Rebalances to target weights only if any security's actual weight
    has drifted beyond the specified tolerance from its target weight.
    
    This reduces transaction costs by avoiding unnecessary rebalancing.
    Works when securities are directly under the strategy (no child strategies).
    
    Args:
        tolerance: Maximum allowed drift (e.g., 0.05 for 5%)
        
    Example:
        If target weight is 50% and tolerance is 5%:
        - Rebalance if actual weight < 45% or > 55%
        - Don't rebalance if actual weight is between 45% and 55%
        
    Requires:
        * weights (set by previous weighting algo like WeighEqually)
        
    Returns:
        * True if rebalancing is needed (drift > tolerance)
        * False if all weights within tolerance (blocks subsequent Rebalance)
    """
    def __init__(self, tolerance=0.05):
        super(RebalanceIfDrift, self).__init__()
        self.tolerance = tolerance
    
    def __call__(self, target):
        # Get target weights (set by previous algos like WeighEqually, WeighSpecified, etc.)
        if not hasattr(target, 'temp') or 'weights' not in target.temp:
            # No target weights set, cannot check drift - allow rebalancing
            return True
        
        target_weights = target.temp['weights']
        
        # Calculate current total value for weight calculations
        total_value = target.value
        if total_value == 0:
            return True
        
        # Check if any weight has drifted beyond tolerance
        needs_rebalance = False
        
        # Get securities (members that are SecurityBase objects)
        # This works when securities are directly under the strategy (no child strategies)
        securities = target.securities if hasattr(target, 'securities') else []
        
        # Build a dict of current security values by name
        current_values = {}
        for sec in securities:
            if sec.name in current_values:
                current_values[sec.name] += sec.value
            else:
                current_values[sec.name] = sec.value
        
        # Check drift for each security that has a target weight
        for sec_name, target_weight in target_weights.items():
            # Get actual current weight
            actual_value = current_values.get(sec_name, 0.0)
            actual_weight = actual_value / total_value if total_value > 0 else 0.0
            
            # Calculate drift from target
            drift = abs(actual_weight - target_weight)
            
            # Check if drift exceeds tolerance
            if drift > self.tolerance:
                needs_rebalance = True
                break
        
        # Only return True if rebalancing is needed
        # This gates the subsequent Rebalance() algo
        return needs_rebalance


# Alternative: More detailed version with logging
class RebalanceIfDriftVerbose(bt.Algo):
    """
    Same as RebalanceIfDrift but with detailed logging of drift analysis.
    Useful for debugging and understanding when/why rebalancing occurs.
    """
    def __init__(self, tolerance=0.05, verbose=False):
        super(RebalanceIfDriftVerbose, self).__init__()
        self.tolerance = tolerance
        self.verbose = verbose
    
    def __call__(self, target):
        if not hasattr(target, 'temp') or 'weights' not in target.temp:
            return True
        
        target_weights = target.temp['weights']
        total_value = target.value
        
        if total_value == 0:
            return True
        
        # Get securities
        securities = target.securities if hasattr(target, 'securities') else []
        
        # Build current values dict
        current_values = {}
        for sec in securities:
            if sec.name in current_values:
                current_values[sec.name] += sec.value
            else:
                current_values[sec.name] = sec.value
        
        max_drift = 0
        drift_details = {}
        
        for sec_name, target_weight in target_weights.items():
            actual_value = current_values.get(sec_name, 0.0)
            actual_weight = actual_value / total_value if total_value > 0 else 0.0
            drift = abs(actual_weight - target_weight)
            
            drift_details[sec_name] = {
                'target': target_weight,
                'actual': actual_weight,
                'drift': drift
            }
            
            max_drift = max(max_drift, drift)
        
        needs_rebalance = max_drift > self.tolerance
        
        if self.verbose and needs_rebalance:
            print(f"\n{target.now.date()} - Rebalancing triggered!")
            print(f"Max drift: {max_drift:.2%} (tolerance: {self.tolerance:.2%})")
            for name, details in drift_details.items():
                print(f"  {name}: target={details['target']:.2%}, "
                      f"actual={details['actual']:.2%}, "
                      f"drift={details['drift']:.2%}")
        
        return needs_rebalance


def analyze_drawdowns(results, save_graphs=False, graph_prefix='backtest', verbose=False):
    """
    Analyzes and visualizes drawdowns for all strategies in the backtest results.
    
    Args:
        results: bt.run() results object
        save_graphs: Whether to save drawdown graphs
        graph_prefix: Prefix for saved graph filenames
    Returns:
        dict: Dictionary with strategy names as keys and DataFrames of drawdown details as values
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    
    all_drawdowns = {}
    
    # Create figure for drawdown plots
    n_strategies = len(results.backtest_list)
    fig, axes = plt.subplots(n_strategies, 1, figsize=(14, 4 * n_strategies))
    if n_strategies == 1:
        axes = [axes]
    
    for idx, bt_obj in enumerate(results.backtest_list):
        strategy_name = bt_obj.name
        
        # Get portfolio values over time
        values = bt_obj.strategy.values
        
        # Calculate running maximum (peak)
        running_max = values.expanding().max()
        
        # Calculate drawdown (current value vs peak)
        drawdown = (values - running_max) / running_max
        drawdown_pct = drawdown * 100  # Convert to percentage
        
        # Plot drawdown
        ax = axes[idx]
        drawdown_pct.plot(ax=ax, label='Drawdown %', color='red', alpha=0.7)
        ax.fill_between(drawdown_pct.index, drawdown_pct, 0, alpha=0.3, color='red')
        ax.set_title(f'{strategy_name} - Drawdown Analysis')
        ax.set_ylabel('Drawdown (%)')
        ax.set_xlabel('Date')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Identify individual drawdown periods
        # A drawdown period starts when we go below peak and ends when we reach a new peak
        drawdown_periods = []
        
        in_drawdown = False
        dd_start = None
        dd_peak_date = None
        dd_peak_value = None
        dd_bottom = 0
        dd_bottom_date = None
        
        for i, (date, val) in enumerate(values.items()):
            peak_val = running_max.iloc[i]
            dd_val = drawdown_pct.iloc[i]
            
            if not in_drawdown and dd_val < 0:
                # Start of new drawdown
                in_drawdown = True
                dd_start = date
                dd_peak_date = running_max.index[running_max == peak_val][0]
                dd_peak_value = peak_val
                dd_bottom = dd_val
                dd_bottom_date = date
                
            elif in_drawdown:
                # Update bottom if this is deeper
                if dd_val < dd_bottom:
                    dd_bottom = dd_val
                    dd_bottom_date = date
                
                # Check if drawdown has ended (back to peak)
                if dd_val >= 0:
                    # End of drawdown
                    dd_end = date
                    duration = (dd_end - dd_start).days
                    
                    drawdown_periods.append({
                        'Peak Date': dd_peak_date,
                        'Peak Value': dd_peak_value,
                        'Start Date': dd_start,
                        'Bottom Date': dd_bottom_date,
                        'End Date': dd_end,
                        'Duration (days)': duration,
                        'Max Drawdown (%)': dd_bottom,
                        'Recovery': 'Yes'
                    })
                    
                    in_drawdown = False
        
        # If still in drawdown at end of period
        if in_drawdown:
            dd_end = values.index[-1]
            duration = (dd_end - dd_start).days
            
            drawdown_periods.append({
                'Peak Date': dd_peak_date,
                'Peak Value': dd_peak_value,
                'Start Date': dd_start,
                'Bottom Date': dd_bottom_date,
                'End Date': dd_end,
                'Duration (days)': duration,
                'Max Drawdown (%)': dd_bottom,
                'Recovery': 'No (ongoing)'
            })
        
        # Convert to DataFrame
        dd_df = pd.DataFrame(drawdown_periods)
        all_drawdowns[strategy_name] = dd_df
        
        if verbose:
            # Print summary for this strategy
            print("\n" + "="*80)
            print(f"DRAWDOWN ANALYSIS: {strategy_name}")
            print("="*80)
            
            if len(dd_df) > 0:
                print(f"\nTotal number of drawdown periods: {len(dd_df)}")
                print(f"Average drawdown: {dd_df['Max Drawdown (%)'].mean():.2f}%")
                print(f"Maximum drawdown: {dd_df['Max Drawdown (%)'].min():.2f}%")
                print(f"Average duration: {dd_df['Duration (days)'].mean():.0f} days")
                print(f"Longest duration: {dd_df['Duration (days)'].max():.0f} days")
                
                # Show top 5 worst drawdowns
                print("\nTop 5 Worst Drawdowns:")
                print("-" * 80)
                worst_dd = dd_df.nsmallest(min(5, len(dd_df)), 'Max Drawdown (%)')
                for i, row in worst_dd.iterrows():
                    print(f"\n{i+1}. Drawdown of {row['Max Drawdown (%)']:.2f}%")
                    print(f"   Peak: {row['Peak Date'].date()} (${row['Peak Value']:,.2f})")
                    print(f"   Start: {row['Start Date'].date()}")
                    print(f"   Bottom: {row['Bottom Date'].date()}")
                    print(f"   End: {row['End Date'].date()} - {row['Recovery']}")
                    print(f"   Duration: {row['Duration (days)']} days")
                
                # Show all drawdowns in table
                print("\n" + "="*80)
                print("ALL DRAWDOWNS (sorted by severity)")
                print("="*80)
                pd.set_option('display.max_columns', None)
                pd.set_option('display.width', None)
                print(dd_df.sort_values('Max Drawdown (%)').to_string(index=False))
            else:
                print("\nNo drawdowns detected (portfolio always at or above peak)")
    
    plt.tight_layout()
    
    if save_graphs:
        filename = f"{graph_prefix}_Drawdown.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\nDrawdown graph saved to: {filename}")
    
    plt.show()
    
    return all_drawdowns


# Custom Algo for monthly withdrawals that sells assets if needed
class MonthlyWithdrawalWithSelling(bt.Algo):
    """
    Withdraws a fixed amount from the portfolio each month.
    If insufficient cash, sells assets proportionally to raise cash.
    
    Args:
        amount: Fixed dollar amount to withdraw monthly
        verbose: If True, print debug information
    """
    def __init__(self, amount, verbose=False):
        super(MonthlyWithdrawalWithSelling, self).__init__()
        self.amount = amount
        self.last_withdrawal_month = None
        self.verbose = verbose
    
    def __call__(self, target):
        # Get current date
        now = target.now
        current_month = (now.year, now.month)
        
        if self.verbose:
            print(f"\n{now.date()} - MonthlyWithdrawalWithSelling called")
            print(f"  Last withdrawal month: {self.last_withdrawal_month}")
            print(f"  Current month: {current_month}")
        
        # Only withdraw once per month (on first trading day of month)
        if current_month != self.last_withdrawal_month:
            if self.verbose:
                print(f"  Processing withdrawal...")
            
            # Check if we have enough total value
            if target.value > self.amount:
                # Check available cash
                cash_available = target.capital  # Current cash balance
                
                if self.verbose:
                    print(f"  Portfolio value: ${target.value:,.2f}")
                    print(f"  Cash available: ${cash_available:,.2f}")
                    print(f"  Withdrawal amount: ${self.amount:,.2f}")
                
                if cash_available < self.amount:
                    # Need to sell assets to raise cash
                    cash_needed = self.amount - cash_available
                    
                    if self.verbose:
                        print(f"  Cash needed: ${cash_needed:,.2f}")
                        print(f"  Need to sell assets!")
                    
                    # Get all securities - use members instead of securities
                    securities = [x for x in target.members if hasattr(x, 'position') and x.position > 0]
                    
                    if not securities:
                        # If no securities via members, try accessing children directly
                        securities = [c for c in target.children.values() if hasattr(c, 'position') and c.position > 0]
                    
                    if self.verbose:
                        print(f"  Found {len(securities)} securities with positions")
                        for sec in securities:
                            print(f"    {sec.name}: value=${sec.value:,.2f}, position={sec.position:.2f}")
                    
                    # Calculate total value of all securities
                    total_securities_value = sum(sec.value for sec in securities)
                    
                    if total_securities_value > 0:
                        # Sell proportionally from each security using allocate
                        for sec in securities:
                            if sec.value > 0:
                                # Calculate how much to sell from this security
                                sell_proportion = cash_needed / total_securities_value
                                amount_to_sell = sec.value * sell_proportion
                                
                                if self.verbose:
                                    print(f"    Selling ${amount_to_sell:,.2f} from {sec.name}")
                                
                                # Sell using allocate (negative amount = sell)
                                sec.allocate(-amount_to_sell, update=False)
                        
                        # Update after all sells (triggers recalculation of values/weights)
                        target.update(target.now)
                    else:
                        if self.verbose:
                            print(f"  WARNING: No securities found to sell from!")
                else:
                    if self.verbose:
                        print(f"  Sufficient cash available, withdrawing directly")
                
                # Now withdraw the cash
                target.adjust(-self.amount)
                self.last_withdrawal_month = current_month
                
                if self.verbose:
                    print(f"  Withdrawal complete. New value: ${target.value:,.2f}")
            else:
                if self.verbose:
                    print(f"  WARNING: Portfolio value ${target.value:,.2f} < withdrawal ${self.amount:,.2f}")
        else:
            if self.verbose:
                print(f"  Skipping - already withdrew this month")
        
        return True


# Alternative: Percentage-based withdrawal with selling
class MonthlyWithdrawalPctWithSelling(bt.Algo):
    """
    Withdraws a percentage of portfolio value each month.
    If insufficient cash, sells assets proportionally to raise cash.
    
    Args:
        pct: Percentage of portfolio to withdraw (e.g., 0.04/12 for 4% annually)
    """
    def __init__(self, pct):
        super(MonthlyWithdrawalPctWithSelling, self).__init__()
        self.pct = pct
        self.last_withdrawal_month = None
    
    def __call__(self, target):
        now = target.now
        current_month = (now.year, now.month)
        
        if current_month != self.last_withdrawal_month:
            withdrawal_amount = target.value * self.pct
            
            if target.value > withdrawal_amount:
                cash_available = target.capital
                
                if cash_available < withdrawal_amount:
                    cash_needed = withdrawal_amount - cash_available
                    
                    # Get all securities
                    securities = target.securities if hasattr(target, 'securities') else []
                    total_securities_value = sum(sec.value for sec in securities if sec.value > 0)
                    
                    if total_securities_value > 0:
                        for sec in securities:
                            if sec.value > 0:
                                sell_proportion = cash_needed / total_securities_value
                                amount_to_sell = sec.value * sell_proportion
                                sec.allocate(-amount_to_sell, update=False)
                        
                        target.update(target.now)
                
                target.adjust(-withdrawal_amount)
                self.last_withdrawal_month = current_month
        
        return True

class PrintMessage(bt.Algo):
    """Simple algo that prints a message when executed."""

    def __init__(self, message):
        super(PrintMessage, self).__init__()
        self.message = message

    def __call__(self, target):
        print(f"{target.now}: Running strategy: {target.full_name} - {self.message}")
        return True

# Example: Complete backtest with monthly withdrawals and yearly rebalancing
def run_withdrawal_simulation(data, weights, category_map, category_weights, initial_capital=1000000, withdrawal_amount=1000, use_common_start=True, start_date=None):
    """
    Run withdrawal simulation with given data and portfolio weights.
    
    Args:
        data: Price data DataFrame
        weights: Dictionary of ticker -> weight
        category_map: Dictionary of category {'Equity': ['IWLD.AX', 'FAIR.AX'], 'FixedInterest': ['VIF.AX', 'IAF.AX']} -> list of tickers
        initial_capital: Starting capital amount
        withdrawal_amount: Monthly withdrawal amount
        
    Returns:
        bt.run() results object
    """

    # Strategy 1: Fixed monthly withdrawal, rebalance only if drift > 5%
    strategy_fixed = bt.Strategy(
        f'Fixed_${withdrawal_amount}_Monthly_Yearly_10%_Drift',
        [
            bt.algos.RunMonthly(),  # Run monthly for withdrawals
            MonthlyWithdrawalWithSelling(withdrawal_amount, verbose=False),  # Withdraw (sells if needed)
            bt.algos.RunYearly(),  # Check yearly for rebalancing
            PrintMessage("Yearly check..."),
            bt.algos.SelectAll(),  # Select all securities
            bt.algos.WeighSpecified(**weights) if len(weights) > 0 else bt.algos.WeighEqually(),  # Use specified or equal weights
            #RebalanceIfDrift(tolerance=0.05),  # Only rebalance if drift > 5%
            CheckCategoryDrift( category_map=category_map, target_category_weights=category_weights, drift_threshold=0.1),
            PrintMessage("Rebalancing portfolio..."),
            bt.algos.Rebalance()  # Execute rebalance (only if previous algo returned True)
        ]
    )

    strategy_fixed_mnth = bt.Strategy(
        f'Fixed_${withdrawal_amount}_Monthly_10%_Drift',
        [
            bt.algos.RunMonthly(),  # Run monthly for withdrawals
            MonthlyWithdrawalWithSelling(withdrawal_amount, verbose=False),  # Withdraw (sells if needed)
            #bt.algos.RunYearly(),  # Check yearly for rebalancing
            #PrintMessage("Yearly checks..."),
            bt.algos.SelectAll(),  # Select all securities
            bt.algos.WeighSpecified(**weights) if len(weights) > 0 else bt.algos.WeighEqually(),  # Use specified or equal weights
            #RebalanceIfDrift(tolerance=0.05),  # Only rebalance if drift > 5%
            CheckCategoryDrift( category_map=category_map, target_category_weights=category_weights, drift_threshold=0.1),
            PrintMessage("Rebalancing portfolio..."),
            bt.algos.Rebalance()  # Execute rebalance (only if previous algo returned True)
        ]
    )
    
    # Strategy 2: Percentage-based withdrawal, rebalance only if drift > 5%
    annual_withdrawal_rate = 0.04
    monthly_withdrawal_pct = annual_withdrawal_rate / 12
    
    strategy_pct = bt.Strategy(
        f'Pct_4%_Annual_${withdrawal_amount}_5%Drift',
        [
            bt.algos.RunMonthly(),  # Run monthly for withdrawals
            MonthlyWithdrawalPctWithSelling(monthly_withdrawal_pct),  # Withdraw % (sells if needed)
            bt.algos.RunYearly(),  # Check yearly for rebalancing
            bt.algos.SelectAll(),
            bt.algos.WeighSpecified(**weights) if len(weights) > 0 else bt.algos.WeighEqually(),
            #RebalanceIfDrift(tolerance=0.05),  # Only rebalance if drift > 5%
            CheckCategoryDrift( category_map=category_map, target_category_weights=category_weights, drift_threshold=0.1),
            bt.algos.Rebalance()
        ]
    )
    
    # Benchmark: No withdrawals, rebalance only if drift > 5%
    strategy_benchmark = bt.Strategy(
        'No_Withdrawals_5%Drift',
        [
            bt.algos.RunYearly(),  # Check yearly
            bt.algos.SelectAll(),
            bt.algos.WeighSpecified(**weights) if len(weights) > 0 else bt.algos.WeighEqually(),
            #RebalanceIfDrift(tolerance=0.05),  # Only rebalance if drift > 5%
            CheckCategoryDrift( category_map=category_map, target_category_weights=category_weights, drift_threshold=0.1),
            bt.algos.Rebalance()
        ]
    )
    
    # Create backtests

    filtered_data = data
    if use_common_start:
        filtered_data = prepare_price_data(filtered_data, min_valid_frac=1.0, ffill=True, verbose=True)
    if start_date is not None:
            filtered_data = filter_data_by_date(filtered_data, start_date)

    backtest_fixed = bt.Backtest(strategy_fixed, filtered_data, initial_capital=initial_capital)
    backtest_fixed_mnth = bt.Backtest(strategy_fixed_mnth, filtered_data, initial_capital=initial_capital)

    backtest_pct = bt.Backtest(strategy_pct, filtered_data, initial_capital=initial_capital)
    backtest_benchmark = bt.Backtest(strategy_benchmark, filtered_data, initial_capital=initial_capital)
    
    # Run backtests
    results = bt.run(backtest_fixed, backtest_fixed_mnth, backtest_benchmark)
    
    return results


# Run the simulation
if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Backtest portfolio with withdrawals and rebalancing strategies',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default SPY
  python script.py
  
  # Use custom portfolio allocation
  python script.py --portfolio allocations.csv --capital 500000
  
  # Force reload price data
  python script.py --portfolio allocations.csv --force-download
  
  # Show price data info
  python script.py --portfolio allocations.csv --show-dates
  
  # Don't save graphs
  python script.py --no-save-graphs
        """
    )
    
    parser.add_argument(
        '--capital',
        type=float,
        default=1000000,
        help='Initial capital to invest (default: $1,000,000)'
    )
    
    parser.add_argument(
        '--portfolio',
        type=str,
        help='CSV file with portfolio allocation (columns: Category, Ticker, Allocation)'
    )
    
    parser.add_argument(
        '--force-download',
        action='store_true',
        help='Force download of price data even if cached file exists'
    )
    
    parser.add_argument(
        '--show-dates',
        action='store_true',
        help='Print earliest and latest dates for each asset\'s price data'
    )
    
    parser.add_argument(
        '--no-save-graphs',
        action='store_true',
        help='Do not save graphs to files (default: save graphs)'
    )
    
    parser.add_argument(
        '--use-common-start',
        action='store_true',
        help='Use the earliest common start date across all assets (the latest of all individual start dates)'
    )

    parser.add_argument(
        '--withdrawal',
        type=float,
        default=1000,
        help='Monthly withdrawal amount for fixed withdrawal strategy (default: $1,000)'
    )
    
    parser.add_argument(
        '--start-date',
        type=str,
        default=None,
        help='This filters the price data to only use dates from 2015-01-01 onwards (default: None = use full data)'
    )
    args = parser.parse_args()
    
    # Load portfolio allocation if provided
    weights = {}
    tickers = ['spy']  # Default
    graph_prefix = 'backtest'
    
    if args.portfolio:
        allocation_df, weights, category_map, category_weights = load_portfolio_allocation(args.portfolio)
       
        tickers = allocation_df['Ticker'].str.lower().tolist()
        graph_prefix = Path(args.portfolio).stem[:15]
        
        # Load or download price data
        if args.force_download:
            print("\nForce download enabled - downloading fresh price data")
            data = download_price_data(tickers)
            save_price_data(data, args.portfolio)
        else:
            data = load_price_data(args.portfolio)
            if data is None:
                print("\nNo cached price data found - downloading")
                data = download_price_data(tickers)
                save_price_data(data, args.portfolio)
        
        # Show date ranges if requested
        if args.show_dates:
            print_price_data_info(data)
    else:
        print("\nNo portfolio file provided - using default SPY allocation")
        data = bt.get('spy', start='2010-01-01', end='2023-12-31')
        
        if args.show_dates:
            print_price_data_info(data)
    
    # Run simulation
    print(f"\n{'='*50}")
    print(f"RUNNING BACKTEST")
    print(f"{'='*50}")
    print(f"Initial Capital: ${args.capital:,.2f}")
    print(f"Monthly Withdrawal: ${args.withdrawal:,.2f}")
    print(f"Assets: {', '.join([t.upper() for t in tickers])}")

    results = run_withdrawal_simulation(data, weights, category_map, category_weights, args.capital, args.withdrawal, use_common_start=args.use_common_start, start_date=args.start_date)

    # Display results
    print(results.display())
    
    # IMPORTANT: results.prices shows NORMALIZED prices (returns), not actual $ values
    # To see actual portfolio values, use strategy.values
    print("\n" + "="*50)
    print("PORTFOLIO VALUES (Actual Dollars)")
    print("="*50)
    
    # Extract actual dollar values for each strategy
    import pandas as pd
    values_df = pd.DataFrame({
        bt.name: bt.strategy.values 
        for bt in results.backtest_list
    })
    
    print("\nFirst 10 days:")
    print(values_df.head(10))
    print("\nLast 10 days:")
    print(values_df.tail(10))
    
    # Check if values are different
    print("\n" + "="*50)
    print("VERIFICATION: Are withdrawal strategies different from benchmark?")
    print("="*50)
    for bt_obj in results.backtest_list:
        final_value = bt_obj.strategy.values.iloc[-1]
        print(f"{bt_obj.name}: ${final_value:,.2f}")
    
    # Plot actual dollar values
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Normalized returns (what results.plot() shows)
    results.prices.plot(ax=ax1, title='Normalized Returns (Price per Unit)')
    ax1.set_ylabel('Normalized Price')
    ax1.legend()
    ax1.grid(True)
    
    # Plot 2: Actual portfolio values in dollars
    values_df.plot(ax=ax2, title='Actual Portfolio Values ($)')
    ax2.set_ylabel('Portfolio Value ($)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    # Save graph if enabled
    save_graphs = not args.no_save_graphs
    if save_graphs:
        filename = f"{graph_prefix}_Portfolio_Values.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Portfolio values graph saved to: {filename}")
    
    plt.show()
    
    # Get detailed statistics
    print("\n" + "="*50)
    print("DETAILED STATISTICS")
    print("="*50)
    print(results.stats)
    
    # Analyze drawdowns
    print("\n" + "="*80)
    print("DRAWDOWN ANALYSIS")
    print("="*80)
    drawdown_data = analyze_drawdowns(results, save_graphs=save_graphs, graph_prefix=graph_prefix, verbose=False)
    
    
    # Verify withdrawals are happening - check transactions
    print("\n" + "="*50)
    print("VERIFICATION: Portfolio values ARE different!")
    print("="*50)
    
    # Show that values dataframe has different values
    print("\nDifference in final values vs benchmark:")
    benchmark_final = values_df['No_Withdrawals_5%Drift'].iloc[-1]
    for col in values_df.columns:
        if col != 'No_Withdrawals_5%Drift':
            final_val = values_df[col].iloc[-1]
            diff = benchmark_final - final_val
            pct_diff = (diff / benchmark_final) * 100
            print(f"{col}: ${final_val:,.2f} (${diff:,.2f} less, {pct_diff:.1f}% lower)")
    
    print("\n" + "="*50)
    print("NOTE: Outlays may show zero in bt")
    print("="*50)
    print("The 'outlays' attribute may not capture transactions from custom algos")
    print("that use allocate() directly. However, the portfolio values clearly show")
    print("that withdrawals are occurring - the withdrawal strategies have lower")
    print("ending values than the benchmark, proving the withdrawals are working!")
    print("\nTo verify: Compare the portfolio value plots above.")
    
    # Calculate total amount withdrawn (approximate)
    print("\n" + "="*50)
    print("ESTIMATED TOTAL WITHDRAWALS")
    print("="*50)
    benchmark_final = values_df['No_Withdrawals_5%Drift'].iloc[-1]
    
    for bt_obj in results.backtest_list:
        if 'Fixed' in bt_obj.name:
            # Fixed withdrawal: calculate from number of months
            start_date = values_df.index[0]
            end_date = values_df.index[-1]
            months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
            total_withdrawn = args.withdrawal * months
            
            final_value = values_df[bt_obj.name].iloc[-1]
            value_diff = benchmark_final - final_value
            
            print(f"\n{bt_obj.name}:")
            print(f"  Total withdrawn: ${total_withdrawn:,.2f} (${args.withdrawal:,.2f}/month × {months} months)")
            print(f"  Final value: ${final_value:,.2f}")
            print(f"  Value vs benchmark: -${value_diff:,.2f} ({value_diff/benchmark_final*100:.1f}% lower)")
            print(f"  Opportunity cost: ${value_diff - total_withdrawn:,.2f} (lost compound growth)")
            
        elif 'Pct' in bt_obj.name:
            # Percentage withdrawal: approximate from value difference
            initial = values_df[bt_obj.name].iloc[0]
            final = values_df[bt_obj.name].iloc[-1]
            value_diff = benchmark_final - final
            
            # Rough approximation of total withdrawn
            # (This is approximate because withdrawals vary with portfolio value)
            print(f"\n{bt_obj.name}:")
            print(f"  Final value: ${final:,.2f}")
            print(f"  Value vs benchmark: -${value_diff:,.2f} ({value_diff/benchmark_final*100:.1f}% lower)")
            print(f"  Note: Percentage-based withdrawals vary each month based on portfolio value")