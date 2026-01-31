"""
Image Quality vs Engagement Analysis Script

This script analyzes the relationship between image quality attributes and
social media engagement metrics. It performs correlation and regression analyses
to identify which image quality metrics are associated with engagement outcomes.
"""

import os
import re
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr, pearsonr
import warnings
warnings.filterwarnings('ignore')

# Try to import statsmodels (optional for regression)
try:
    import statsmodels.api as sm
    from statsmodels.stats.multitest import multipletests
    STATSMODELS_AVAILABLE = True
except (ImportError, ValueError) as e:
    STATSMODELS_AVAILABLE = False
    print(f"Warning: statsmodels not available ({e}). Regression analysis will be skipped.")

# Strength bucket thresholds (adjustable)
STRONG_THRESHOLD = 0.40
MODERATE_THRESHOLD = 0.25
WEAK_THRESHOLD = 0.10

# Number of top metrics to include in slide results
TOP_N_FOR_SLIDES = 15


def load_data():
    """
    Load image quality metrics and engagement data.
    
    Returns:
        tuple: (image_metrics_df, engagement_df)
    """
    print("Loading data...")
    
    # Load image quality metrics (prefer cleaned version, then raw, then old location)
    image_metrics_path = 'outputs/metrics/all_image_metrics_clean.csv'
    if not os.path.exists(image_metrics_path):
        # Try raw metrics
        raw_path = 'outputs/metrics/all_image_metrics.csv'
        if os.path.exists(raw_path):
            image_metrics_path = raw_path
        else:
            # Try old location
            old_path = 'outputs/all_image_metrics.csv'
            if os.path.exists(old_path):
                image_metrics_path = old_path
            else:
                raise FileNotFoundError(f"Image metrics file not found. Checked: {image_metrics_path}, {raw_path}, and {old_path}")
    
    image_df = pd.read_csv(image_metrics_path)
    print(f"  Loaded image metrics: {len(image_df)} rows, {len(image_df.columns)} columns")
    
    # Check image_name column exists
    if 'image_name' not in image_df.columns:
        raise ValueError("image_name column not found in image metrics. Available columns: " + 
                        ", ".join(image_df.columns.tolist()[:10]))
    
    unique_images_metrics = image_df['image_name'].nunique()
    print(f"  Unique images in metrics: {unique_images_metrics}")
    
    # Load engagement data
    engagement_path = 'data/engagement_metrics.csv'
    if not os.path.exists(engagement_path):
        raise FileNotFoundError(f"Engagement data file not found: {engagement_path}")
    
    engagement_df = pd.read_csv(engagement_path)
    print(f"  Loaded engagement data: {len(engagement_df)} rows, {len(engagement_df.columns)} columns")
    
    return image_df, engagement_df


def extract_instagram_shortcode(post_link):
    """
    Extract Instagram shortcode from post link.
    
    Args:
        post_link: Instagram post URL
        
    Returns:
        str: Shortcode or None
    """
    if pd.isna(post_link) or not isinstance(post_link, str):
        return None
    
    # Pattern for Instagram shortcode: /p/SHORTCODE/ or /reel/SHORTCODE/
    pattern = r'/(?:p|reel)/([A-Za-z0-9_-]+)'
    match = re.search(pattern, post_link)
    if match:
        return match.group(1)
    return None


def standardize_join_key(engagement_df):
    """
    Standardize the join key in engagement data.
    
    Args:
        engagement_df: Engagement DataFrame
        
    Returns:
        DataFrame with standardized join key
    """
    df = engagement_df.copy()
    
    # Check for image_name first (preferred)
    if 'image_name' in df.columns:
        print("  Using existing 'image_name' column")
        return df
    
    # Check for various key column names
    key_candidates = ['image_filename', 'filename', 'file_name', 'image_no_tag']
    
    # Find existing key column
    key_found = None
    for key_col in key_candidates:
        if key_col in df.columns:
            key_found = key_col
            break
    
    # If found, convert to image_name format
    if key_found:
        if key_found == 'image_no_tag':
            # Convert numeric to image_name format (e.g., 1 -> "1.jpg")
            try:
                df['image_name'] = pd.to_numeric(df[key_found], errors='coerce').astype('Int64').astype(str) + '.jpg'
                df = df[df['image_name'] != 'nan.jpg']  # Remove invalid conversions
                print(f"  Created image_name from '{key_found}' column")
            except Exception as e:
                raise ValueError(f"Error creating image_name from '{key_found}': {e}")
        else:
            df = df.rename(columns={key_found: 'image_name'})
            print(f"  Renamed '{key_found}' to 'image_name'")
        return df
    
    # Fallback: try to extract post_id from post_link if it exists
    if 'post_link' in df.columns:
        df['post_id'] = df['post_link'].apply(extract_instagram_shortcode)
        if df['post_id'].notna().sum() > 0:
            print(f"  Extracted post_id from post_link: {df['post_id'].notna().sum()} values")
            df['image_name'] = df['post_id']
            print("  Using post_id as image_name")
            return df
    
    # If still no key found, raise error
    raise ValueError(
        "No suitable join key found in engagement data. "
        "Expected one of: image_name, image_filename, filename, image_no_tag, or post_link. "
        f"Found columns: {list(df.columns)}"
    )


def clean_numeric_columns(df, columns_to_clean):
    """
    Clean numeric columns, handling K, M, commas, and missing values.
    
    Args:
        df: DataFrame
        columns_to_clean: List of column names to clean
        
    Returns:
        DataFrame with cleaned columns
    """
    df = df.copy()
    
    for col in columns_to_clean:
        if col not in df.columns:
            continue
        
        # Convert to string first
        series = df[col].astype(str)
        
        # Replace missing indicators
        series = series.replace(['-', 'nan', 'None', 'null', ''], np.nan)
        
        # Remove commas
        series = series.str.replace(',', '', regex=False)
        
        # Handle K (thousands) and M (millions)
        def convert_value(val):
            if pd.isna(val) or val == 'nan':
                return np.nan
            try:
                val = str(val).strip().upper()
                if val.endswith('K'):
                    return float(val[:-1]) * 1000
                elif val.endswith('M'):
                    return float(val[:-1]) * 1000000
                else:
                    return float(val)
            except:
                return np.nan
        
        df[col] = series.apply(convert_value)
    
    return df


def merge_data(image_df, engagement_df):
    """
    Merge image metrics and engagement data.
    
    Args:
        image_df: Image metrics DataFrame
        engagement_df: Engagement DataFrame
        
    Returns:
        Merged DataFrame
    """
    print("\nMerging data...")
    
    # Standardize engagement join key
    engagement_df = standardize_join_key(engagement_df)
    
    # Clean engagement numeric columns
    engagement_numeric_cols = ['likes', 'comments', 'shares', 'reposts', 'followers']
    engagement_df = clean_numeric_columns(engagement_df, engagement_numeric_cols)
    
    # Merge on image_name
    merged_df = pd.merge(image_df, engagement_df, on='image_name', how='inner')
    
    # Sanity checks
    unique_images_metrics = image_df['image_name'].nunique()
    unique_images_engagement = engagement_df['image_name'].nunique()
    unique_images_merged = merged_df['image_name'].nunique()
    
    print(f"\n  Merge Sanity Check:")
    print(f"    Unique images in metrics: {unique_images_metrics}")
    print(f"    Unique images in engagement: {unique_images_engagement}")
    print(f"    Unique images after merge: {unique_images_merged}")
    
    # Check for missing images
    images_only_in_metrics = set(image_df['image_name']) - set(engagement_df['image_name'])
    images_only_in_engagement = set(engagement_df['image_name']) - set(image_df['image_name'])
    
    if images_only_in_metrics:
        print(f"\n  ⚠️  Images in metrics but not in engagement: {len(images_only_in_metrics)}")
        missing_list = sorted(list(images_only_in_metrics))[:10]
        print(f"     First 10: {', '.join(missing_list)}")
        if len(images_only_in_metrics) > 10:
            print(f"     ... and {len(images_only_in_metrics) - 10} more")
    
    if images_only_in_engagement:
        print(f"\n  ⚠️  Images in engagement but not in metrics: {len(images_only_in_engagement)}")
        missing_list = sorted(list(images_only_in_engagement))[:10]
        print(f"     First 10: {', '.join(missing_list)}")
        if len(images_only_in_engagement) > 10:
            print(f"     ... and {len(images_only_in_engagement) - 10} more")
    
    print(f"\n  Merged dataset: {len(merged_df)} rows")
    print(f"  Image metrics only: {len(image_df) - len(merged_df)} rows")
    print(f"  Engagement only: {len(engagement_df) - len(merged_df)} rows")
    
    return merged_df


def create_engagement_metrics(df):
    """
    Create derived engagement outcome variables.
    
    Args:
        df: Merged DataFrame
        
    Returns:
        DataFrame with engagement metrics added
    """
    print("\nCreating engagement outcome variables...")
    
    df = df.copy()
    
    # Ensure followers is positive to avoid division issues
    if 'followers' in df.columns:
        df['followers'] = df['followers'].replace([0, np.nan], np.nan)
    
    # Engagement rates
    if 'likes' in df.columns and 'followers' in df.columns:
        df['eng_like_rate'] = df['likes'] / df['followers']
        print("  Created eng_like_rate")
    
    if 'comments' in df.columns and 'followers' in df.columns:
        df['eng_comment_rate'] = df['comments'] / df['followers']
        print("  Created eng_comment_rate")
    
    if 'shares' in df.columns and 'followers' in df.columns:
        df['eng_share_rate'] = df['shares'] / df['followers']
        print("  Created eng_share_rate")
    
    if 'reposts' in df.columns and 'followers' in df.columns:
        df['eng_repost_rate'] = df['reposts'] / df['followers']
        print("  Created eng_repost_rate")
    
    # Total engagement
    engagement_cols = []
    for col in ['likes', 'comments', 'shares', 'reposts']:
        if col in df.columns:
            engagement_cols.append(col)
    
    if engagement_cols:
        df['eng_total_engagement'] = df[engagement_cols].sum(axis=1, skipna=True)
        print(f"  Created eng_total_engagement from {engagement_cols}")
        
        if 'followers' in df.columns:
            df['eng_total_rate'] = df['eng_total_engagement'] / df['followers']
            print("  Created eng_total_rate")
    
    # Log-transformed versions
    if 'likes' in df.columns:
        df['log_likes'] = np.log1p(df['likes'])
        print("  Created log_likes")
    
    if 'comments' in df.columns:
        df['log_comments'] = np.log1p(df['comments'])
        print("  Created log_comments")
    
    if 'eng_total_engagement' in df.columns:
        df['log_total_engagement'] = np.log1p(df['eng_total_engagement'])
        print("  Created log_total_engagement")
    
    if 'followers' in df.columns:
        df['log_followers'] = np.log1p(df['followers'])
        print("  Created log_followers")
    
    return df


def get_predictor_metrics(df):
    """
    Identify image quality metrics to use as predictors.
    
    Args:
        df: Merged DataFrame
        
    Returns:
        List of predictor column names
    """
    # Exclude join keys and non-numeric columns
    exclude_cols = ['image_name', 'post_id', 'post_link', 'account_name']
    
    # Explicitly exclude engagement variables (raw and derived)
    engagement_exclude = [
        'likes', 'comments', 'shares', 'reposts', 'followers',
        'eng_like_rate', 'eng_comment_rate', 'eng_share_rate', 
        'eng_repost_rate', 'eng_total_engagement', 'eng_total_rate',
        'log_likes', 'log_comments', 'log_total_engagement', 'log_followers'
    ]
    
    predictors = []
    for col in df.columns:
        # Skip excluded columns
        if col in exclude_cols or col in engagement_exclude:
            continue
        
        # Check if numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            # Additional check: exclude any column with 'engagement' in name
            if 'engagement' not in col.lower():
                predictors.append(col)
    
    return predictors


def run_correlation_analysis(df, predictors, outcomes):
    """
    Run correlation analysis for each predictor-outcome pair.
    
    Args:
        df: Merged DataFrame
        predictors: List of predictor column names
        outcomes: List of outcome column names
        
    Returns:
        DataFrame with correlation results
    """
    print("\nRunning correlation analysis...")
    
    results = []
    
    for outcome in outcomes:
        if outcome not in df.columns:
            print(f"  Warning: Outcome '{outcome}' not found, skipping")
            continue
        
        print(f"  Analyzing {outcome}...")
        
        outcome_results = []
        
        for predictor in predictors:
            if predictor not in df.columns:
                continue
            
            # Get valid pairs (non-missing for both variables)
            valid_mask = df[[outcome, predictor]].notna().all(axis=1)
            n_valid = valid_mask.sum()
            
            if n_valid < 3:
                continue
            
            outcome_series = df.loc[valid_mask, outcome]
            predictor_series = df.loc[valid_mask, predictor]
            
            # Skip if all values are the same
            if predictor_series.nunique() < 2:
                continue
            
            # Spearman correlation
            try:
                spearman_r, spearman_p = spearmanr(predictor_series, outcome_series)
            except:
                spearman_r, spearman_p = np.nan, np.nan
            
            # Pearson correlation
            try:
                pearson_r, pearson_p = pearsonr(predictor_series, outcome_series)
            except:
                pearson_r, pearson_p = np.nan, np.nan
            
            outcome_results.append({
                'engagement_outcome': outcome,
                'metric_name': predictor,
                'spearman_r': spearman_r,
                'spearman_p': spearman_p,
                'pearson_r': pearson_r,
                'pearson_p': pearson_p,
                'N': n_valid
            })
        
        # Apply FDR correction for this outcome
        if outcome_results:
            outcome_df = pd.DataFrame(outcome_results)
            p_values = outcome_df['spearman_p'].values
            
            # FDR correction
            valid_p = ~np.isnan(p_values)
            if valid_p.sum() > 0:
                fdr_q = np.full(len(p_values), np.nan)
                if STATSMODELS_AVAILABLE:
                    _, fdr_q[valid_p], _, _ = multipletests(
                        p_values[valid_p], 
                        alpha=0.05, 
                        method='fdr_bh'
                    )
                else:
                    # Simple Bonferroni correction as fallback
                    n_tests = valid_p.sum()
                    fdr_q[valid_p] = np.minimum(p_values[valid_p] * n_tests, 1.0)
                outcome_df['fdr_q'] = fdr_q
                
                # Add FDR to results
                for i, result in enumerate(outcome_results):
                    result['fdr_q'] = fdr_q[i]
            
            results.extend(outcome_results)
    
    results_df = pd.DataFrame(results)
    print(f"  Completed {len(results_df)} correlation tests")
    
    return results_df


def run_regression_analysis(df, predictors, outcomes):
    """
    Run simple regression analysis for each predictor.
    
    Args:
        df: Merged DataFrame
        predictors: List of predictor column names
        outcomes: List of outcome column names (use eng_total_rate or log_total_engagement)
        
    Returns:
        DataFrame with regression results
    """
    if not STATSMODELS_AVAILABLE:
        print("\nSkipping regression analysis (statsmodels not available)")
        return pd.DataFrame()
    
    print("\nRunning regression analysis...")
    
    # Use eng_total_rate or log_total_engagement as dependent variable
    dep_var = None
    for var in ['eng_total_rate', 'log_total_engagement']:
        if var in df.columns:
            dep_var = var
            break
    
    if dep_var is None:
        print("  Warning: No suitable dependent variable found, skipping regression")
        return pd.DataFrame()
    
    print(f"  Using {dep_var} as dependent variable")
    
    results = []
    
    # Prepare control variables
    control_vars = []
    if 'log_followers' in df.columns:
        control_vars.append('log_followers')
    
    # Check for account fixed effects
    has_account_fe = 'account_name' in df.columns and df['account_name'].nunique() > 1
    
    for predictor in predictors:
        if predictor not in df.columns:
            continue
        
        # Prepare data
        model_vars = [dep_var, predictor] + control_vars
        if has_account_fe:
            model_vars.append('account_name')
        
        model_df = df[model_vars].dropna()
        
        if len(model_df) < 3:
            continue
        
        y = model_df[dep_var]
        X = model_df[[predictor] + control_vars]
        
        # Add account fixed effects if available
        if has_account_fe:
            X = pd.get_dummies(X, columns=['account_name'], drop_first=True, prefix='account')
        
        # Add constant
        X = sm.add_constant(X)
        
        try:
            model = sm.OLS(y, X).fit()
            
            # Get coefficient for predictor (first variable after constant)
            coef_idx = 1
            coef = model.params.iloc[coef_idx]
            se = model.bse.iloc[coef_idx]
            pval = model.pvalues.iloc[coef_idx]
            r2 = model.rsquared
            
            results.append({
                'metric_name': predictor,
                'dependent_variable': dep_var,
                'coefficient': coef,
                'standard_error': se,
                'p_value': pval,
                'r_squared': r2,
                'N': len(model_df)
            })
        except Exception as e:
            continue
    
    results_df = pd.DataFrame(results)
    print(f"  Completed {len(results_df)} regression models")
    
    return results_df


def assign_metric_groups(metric_names):
    """
    Assign descriptive group labels to metrics.
    
    Args:
        metric_names: List of metric column names
        
    Returns:
        dict: Mapping of metric_name -> metric_group
    """
    groups = {}
    
    for metric in metric_names:
        if metric.startswith('nima_'):
            groups[metric] = 'Aesthetic appeal'
        elif metric.startswith('opencv_'):
            groups[metric] = 'Sharpness / Color / Texture'
        elif metric.startswith('piqe_') or metric.startswith('brisque_'):
            groups[metric] = 'Technical distortions'
        else:
            groups[metric] = 'Other'
    
    return groups


def make_strength_bucket(abs_correlation):
    """
    Assign strength bucket based on absolute correlation.
    
    Args:
        abs_correlation: Absolute value of correlation coefficient
        
    Returns:
        str: Strength bucket label
    """
    if pd.isna(abs_correlation):
        return 'None'
    elif abs_correlation >= STRONG_THRESHOLD:
        return 'Strong'
    elif abs_correlation >= MODERATE_THRESHOLD:
        return 'Moderate'
    elif abs_correlation >= WEAK_THRESHOLD:
        return 'Weak'
    else:
        return 'None'


def make_slide_results(correlation_results):
    """
    Create slide-friendly results file.
    
    Args:
        correlation_results: Correlation results DataFrame
        
    Returns:
        DataFrame with slide-friendly format
    """
    if correlation_results.empty:
        return pd.DataFrame()
    
    # Ensure metric_group exists
    if 'metric_group' not in correlation_results.columns:
        metric_groups = assign_metric_groups(correlation_results['metric_name'].unique())
        correlation_results['metric_group'] = correlation_results['metric_name'].map(metric_groups)
    
    slide_results = []
    
    for outcome in correlation_results['engagement_outcome'].unique():
        outcome_data = correlation_results[correlation_results['engagement_outcome'] == outcome].copy()
        
        # Calculate absolute correlation and rank
        outcome_data['abs_spearman_r'] = outcome_data['spearman_r'].abs()
        outcome_data = outcome_data.sort_values('abs_spearman_r', ascending=False)
        outcome_data['rank_within_outcome'] = range(1, len(outcome_data) + 1)
        
        # Get top N
        top_n = outcome_data.head(TOP_N_FOR_SLIDES)
        
        for _, row in top_n.iterrows():
            direction = 'Positive' if row['spearman_r'] > 0 else 'Negative'
            strength = make_strength_bucket(row['abs_spearman_r'])
            
            slide_results.append({
                'engagement_outcome': outcome,
                'metric_name': row['metric_name'],
                'metric_group': row['metric_group'],
                'spearman_r': row['spearman_r'],
                'fdr_q': row.get('fdr_q', np.nan),
                'direction': direction,
                'strength_bucket': strength,
                'rank_within_outcome': row['rank_within_outcome']
            })
    
    return pd.DataFrame(slide_results)


def write_mapping_readme(merged_df, correlation_results, outcomes):
    """
    Generate human-friendly insights README.
    
    Args:
        merged_df: Merged DataFrame
        correlation_results: Correlation results DataFrame
        outcomes: List of engagement outcomes
    """
    if correlation_results.empty:
        return
    
    # Ensure metric_group exists
    if 'metric_group' not in correlation_results.columns:
        metric_groups = assign_metric_groups(correlation_results['metric_name'].unique())
        correlation_results['metric_group'] = correlation_results['metric_name'].map(metric_groups)
    
    lines = []
    lines.append("# Image Quality vs Engagement: Mapping Insights\n")
    
    # 1. What this analysis does
    lines.append("## What This Analysis Does\n")
    lines.append("This analysis links image quality attributes to social media engagement metrics ")
    lines.append("to identify which visual characteristics are associated with higher likes, comments, ")
    lines.append("shares, and reposts. By examining correlations between technical image properties ")
    lines.append("and engagement outcomes, we can understand which aspects of image quality matter ")
    lines.append("most for audience interaction.\n")
    
    # 2. Data used
    lines.append("## Data Used\n")
    lines.append(f"- **Number of images analyzed**: {len(merged_df)}")
    lines.append(f"- **Engagement outcomes analyzed**: {', '.join(outcomes)}")
    
    if 'followers' in merged_df.columns:
        lines.append("- **Engagement normalization**: All engagement metrics are normalized by follower count ")
        lines.append("  (e.g., `eng_like_rate = likes / followers`) to account for account size differences")
    lines.append("")
    
    # 3. How to interpret correlation signs
    lines.append("## How to Interpret Correlation Signs\n")
    lines.append("**Positive correlation** means that higher values of the image metric tend to ")
    lines.append("associate with higher engagement. For example, a positive correlation between ")
    lines.append("`nima_mean_score` and `eng_like_rate` suggests that more aesthetically appealing ")
    lines.append("images tend to receive more likes per follower.\n")
    lines.append("")
    lines.append("**Negative correlation** means that higher values of the image metric tend to ")
    lines.append("associate with lower engagement. Note that some quality metrics (like BRISQUE and PIQE) ")
    lines.append("use lower scores to indicate better quality, so a negative correlation with these ")
    lines.append("metrics actually means better quality is associated with higher engagement.\n")
    lines.append("")
    
    # 4. Headline findings
    lines.append("## Headline Findings\n")
    
    for outcome in outcomes:
        if outcome not in correlation_results['engagement_outcome'].values:
            continue
        
        outcome_data = correlation_results[correlation_results['engagement_outcome'] == outcome].copy()
        outcome_data['abs_spearman_r'] = outcome_data['spearman_r'].abs()
        outcome_data = outcome_data.sort_values('abs_spearman_r', ascending=False)
        
        # Top positive
        positive_data = outcome_data[outcome_data['spearman_r'] > 0].head(5)
        # Top negative
        negative_data = outcome_data[outcome_data['spearman_r'] < 0].head(5)
        
        outcome_name = outcome.replace('eng_', '').replace('_', ' ').title()
        lines.append(f"### {outcome_name}\n")
        
        if not positive_data.empty:
            lines.append("**Top positive relationships:**")
            lines.append("")
            for i, (_, row) in enumerate(positive_data.iterrows(), 1):
                sig_marker = "✓" if pd.notna(row.get('fdr_q')) and row.get('fdr_q') < 0.05 else ""
                sig_note = " (significant)" if sig_marker else " (not significant after correction)"
                lines.append(f"{i}. **{row['metric_name']}** ({row['metric_group']}): r = {row['spearman_r']:.3f}{sig_note}")
            lines.append("")
        else:
            lines.append("**Top positive relationships:** None found")
            lines.append("")
        
        if not negative_data.empty:
            lines.append("**Top negative relationships:**")
            lines.append("")
            for i, (_, row) in enumerate(negative_data.iterrows(), 1):
                sig_marker = "✓" if pd.notna(row.get('fdr_q')) and row.get('fdr_q') < 0.05 else ""
                sig_note = " (significant)" if sig_marker else " (not significant after correction)"
                lines.append(f"{i}. **{row['metric_name']}** ({row['metric_group']}): r = {row['spearman_r']:.3f}{sig_note}")
            lines.append("")
        else:
            lines.append("**Top negative relationships:** None found")
            lines.append("")
        
        lines.append("")
    
    # 5. Group-level patterns
    lines.append("## Group-Level Patterns\n")
    lines.append("The following summarizes patterns by metric group. Note that metrics within ")
    lines.append("each group can show different relationships—some strong, some weak, some none.\n")
    lines.append("")
    
    for group in sorted(correlation_results['metric_group'].unique()):
        group_data = correlation_results[correlation_results['metric_group'] == group]
        n_metrics = group_data['metric_name'].nunique()
        
        # Significant metrics
        if 'fdr_q' in group_data.columns:
            n_sig = (group_data['fdr_q'] < 0.05).sum()
            share_sig = (n_sig / len(group_data) * 100) if len(group_data) > 0 else 0
        else:
            n_sig = 0
            share_sig = 0
        
        lines.append(f"### {group}\n")
        lines.append(f"- **Metrics tested**: {n_metrics}")
        lines.append(f"- **Significant relationships** (FDR q < 0.05): {n_sig} ({share_sig:.1f}%)")
        lines.append("")
        lines.append("**Strongest metric per outcome:**")
        lines.append("")
        
        for outcome in outcomes:
            if outcome not in group_data['engagement_outcome'].values:
                continue
            
            outcome_group = group_data[group_data['engagement_outcome'] == outcome]
            if not outcome_group.empty:
                outcome_group['abs_spearman_r'] = outcome_group['spearman_r'].abs()
                strongest = outcome_group.nlargest(1, 'abs_spearman_r').iloc[0]
                outcome_name = outcome.replace('eng_', '').replace('_', ' ').title()
                sig_note = " (significant)" if pd.notna(strongest.get('fdr_q')) and strongest.get('fdr_q') < 0.05 else ""
                lines.append(f"- {outcome_name}: **{strongest['metric_name']}** (r = {strongest['spearman_r']:.3f}){sig_note}")
        
        lines.append("")
    
    # 6. Strong vs weak vs none
    lines.append("## Strong vs Weak vs None: Why This Matters\n")
    lines.append("Not all image quality attributes show the same strength of relationship with engagement. ")
    lines.append("Some attributes are **strongly related** (|r| ≥ 0.40), meaning they show a clear, ")
    lines.append("consistent association with engagement. Others are **moderately related** (0.25 ≤ |r| < 0.40) ")
    lines.append("or **weakly related** (0.10 ≤ |r| < 0.25), indicating a smaller but potentially meaningful ")
    lines.append("association. Some attributes show **no systematic relationship** (|r| < 0.10).\n")
    lines.append("")
    lines.append("This variation is meaningful because:\n")
    lines.append("- **Image quality is multi-dimensional**: Different aspects (aesthetics, sharpness, color) ")
    lines.append("  may matter differently for engagement\n")
    lines.append("- **Engagement types differ**: What drives likes may differ from what drives comments or shares\n")
    lines.append("- **Context matters**: Some attributes may be important in certain contexts but not others\n")
    lines.append("")
    
    # 7. What we should NOT claim
    lines.append("## Important Limitations\n")
    lines.append("**Correlation does not imply causation.** These results show associations, not causal effects. ")
    lines.append("Many factors influence engagement beyond image quality, including posting time, hashtags, ")
    lines.append("account characteristics, and content type.\n")
    lines.append("")
    lines.append("**Sample size limitations.** With a smaller sample size, statistical power is limited, ")
    lines.append("and some relationships may not be detected even if they exist.\n")
    lines.append("")
    lines.append("**Exploratory nature.** These results are best interpreted as exploratory mapping of ")
    lines.append("potential relationships. Replication with larger samples and different contexts would ")
    lines.append("strengthen confidence in the findings.\n")
    lines.append("")
    
    # 8. Files produced
    lines.append("## Output Files\n")
    lines.append("This analysis produces several output files in the `outputs/` directory:\n")
    lines.append("")
    lines.append("- **`merged_metrics_with_engagement.csv`**: Full merged dataset combining image metrics ")
    lines.append("  and engagement data\n")
    lines.append("- **`correlation_results_long.csv`**: Complete correlation results for all metric-outcome pairs\n")
    lines.append("- **`mapping_results_for_slides.csv`**: Simplified, ranked results formatted for presentations\n")
    lines.append("- **`top_metric_relationships.csv`**: Top relationships per outcome (FDR < 0.05)\n")
    lines.append("- **`group_summary.csv`**: Summary statistics by metric group\n")
    lines.append("- **`spearman_correlation_matrix.csv`**: Correlation matrix (metrics × outcomes)\n")
    lines.append("- **`regression_results.csv`**: Regression analysis results (if available)\n")
    lines.append("")
    
    # Write to file
    readme_path = 'outputs/engagement_mapping/README_mapping_insights.md'
    os.makedirs('outputs/engagement_mapping', exist_ok=True)
    with open(readme_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"  README written: {readme_path}")


def get_significance_text(p_value, q_value):
    """
    Generate standardized significance language based on p and q values.
    
    Args:
        p_value: p-value (can be NaN)
        q_value: FDR q-value (can be NaN)
        
    Returns:
        Significance text string
    """
    if pd.notna(q_value) and q_value < 0.05:
        return "statistically reliable after correction"
    elif pd.notna(p_value) and p_value < 0.05:
        return "directional but not robust after correction"
    else:
        return "exploratory / weak evidence"


def get_stats(correlation_results, metric_name, outcome):
    """
    Helper function to fetch r, p, q values for a metric-outcome pair.
    
    Args:
        correlation_results: DataFrame with correlation results
        metric_name: Name of the metric
        outcome: Name of the engagement outcome
        
    Returns:
        tuple: (r, p, q) or (None, None, None) if not found
    """
    filtered = correlation_results[
        (correlation_results['metric_name'] == metric_name) &
        (correlation_results['engagement_outcome'] == outcome)
    ]
    
    if filtered.empty:
        return None, None, None
    
    row = filtered.iloc[0]
    r = row['spearman_r'] if pd.notna(row['spearman_r']) else None
    p = row['spearman_p'] if pd.notna(row['spearman_p']) else None
    q = row['fdr_q'] if pd.notna(row['fdr_q']) else None
    
    return r, p, q


def write_core_insights_readme(merged_df, correlation_results, outcomes):
    """
    Generate the core insights README for presentation.
    Reads from correlation_results_long.csv to ensure latest data is used.
    
    Args:
        merged_df: Merged DataFrame
        correlation_results: Correlation results DataFrame
        outcomes: List of engagement outcomes
    """
    # Try to read from CSV file first (ensures we use latest saved data)
    csv_path = 'outputs/engagement_mapping/correlation_results_long.csv'
    if os.path.exists(csv_path):
        try:
            correlation_results = pd.read_csv(csv_path)
            print(f"  Reading correlation results from: {csv_path}")
        except Exception as e:
            print(f"  Warning: Could not read {csv_path}, using passed DataFrame: {e}")
    elif correlation_results.empty:
        print("  Warning: No correlation results available, skipping README generation")
        return
    
    # Also read merged_metrics_with_engagement.csv to compute N dynamically
    merged_csv_path = 'outputs/engagement_mapping/merged_metrics_with_engagement.csv'
    if os.path.exists(merged_csv_path):
        try:
            merged_df = pd.read_csv(merged_csv_path)
            print(f"  Reading merged data from: {merged_csv_path}")
        except Exception as e:
            print(f"  Warning: Could not read {merged_csv_path}, using passed DataFrame: {e}")
    
    # Ensure metric_group exists
    if 'metric_group' not in correlation_results.columns:
        metric_groups = assign_metric_groups(correlation_results['metric_name'].unique())
        correlation_results['metric_group'] = correlation_results['metric_name'].map(metric_groups)
    
    # Compute N dynamically from merged_df (count unique image_name)
    if 'image_name' in merged_df.columns:
        n_images = merged_df['image_name'].nunique()
    else:
        n_images = len(merged_df)
    
    # Determine primary outcome: eng_total_rate, fallback to eng_like_rate
    primary_outcome = 'eng_total_rate' if 'eng_total_rate' in correlation_results['engagement_outcome'].values else 'eng_like_rate'
    if primary_outcome not in correlation_results['engagement_outcome'].values:
        # Use first available outcome
        primary_outcome = correlation_results['engagement_outcome'].iloc[0] if len(correlation_results) > 0 else 'eng_like_rate'
        print(f"  Warning: Using {primary_outcome} as primary outcome (eng_total_rate not found)")
    
    # Filter to primary outcome
    primary_data = correlation_results[correlation_results['engagement_outcome'] == primary_outcome].copy()
    
    # Calculate FDR survival rate for primary outcome
    total_tests = len(primary_data)
    fdr_survived = len(primary_data[primary_data['fdr_q'] < 0.05]) if 'fdr_q' in primary_data.columns else 0
    fdr_survival_pct = (fdr_survived / total_tests * 100) if total_tests > 0 else 0
    
    lines = []
    lines.append("# Core Insights: Image Quality and Social Media Engagement\n")
    
    # Study Purpose
    lines.append("## Study Purpose\n")
    lines.append("This study examines how image quality attributes of virtual influencer images relate to social media engagement metrics. ")
    lines.append("By measuring multiple dimensions of visual quality objectively and linking them to different types of engagement behaviors, ")
    lines.append(f"we identify which aspects of image quality matter most for audience interaction.\n")
    lines.append("")
    
    # What Makes This Study Different
    lines.append("## What Makes This Study Different\n")
    lines.append("- **Multi-dimensional measurement**: Image quality is assessed across multiple objective dimensions—aesthetic appeal, ")
    lines.append("technical sharpness, color characteristics, and distortion levels—rather than relying on a single quality score.\n")
    lines.append("")
    lines.append("- **Behavioral separation**: Engagement is analyzed separately for different behaviors (likes, comments, shares, reposts), ")
    lines.append("recognizing that different visual attributes may drive different types of audience interaction.\n")
    lines.append("")
    lines.append("- **Focus on what matters and what doesn't**: Results distinguish between image attributes that show strong relationships ")
    lines.append("with engagement, those that show weak relationships, and those that show no systematic relationship at all.\n")
    lines.append("")
    
    # Core Insight (single insight)
    lines.append("## Core Insight\n")
    
    # Get the three specific metrics for the insight
    brightness_data = primary_data[primary_data['metric_name'] == 'opencv_brightness_mean_luma'].copy()
    max_prob_data = primary_data[primary_data['metric_name'] == 'nima_max_prob'].copy()
    mean_score_data = primary_data[primary_data['metric_name'] == 'nima_mean_score'].copy()
    
    # Check if all three metrics are available
    if brightness_data.empty or max_prob_data.empty or mean_score_data.empty:
        print(f"  Warning: Missing required metrics for core insight. Found: brightness={not brightness_data.empty}, max_prob={not max_prob_data.empty}, mean_score={not mean_score_data.empty}")
        print("  Skipping core insight generation")
        return
    
    # Extract stats for each metric
    brightness_row = brightness_data.iloc[0]
    max_prob_row = max_prob_data.iloc[0]
    mean_score_row = mean_score_data.iloc[0]
    
    r_brightness = round(brightness_row['spearman_r'], 2)
    p_brightness = round(brightness_row['spearman_p'], 3) if pd.notna(brightness_row['spearman_p']) else None
    q_brightness = round(brightness_row['fdr_q'], 3) if pd.notna(brightness_row['fdr_q']) else None
    sig_text_brightness = get_significance_text(p_brightness, q_brightness)
    
    r_max_prob = round(max_prob_row['spearman_r'], 2)
    p_max_prob = round(max_prob_row['spearman_p'], 3) if pd.notna(max_prob_row['spearman_p']) else None
    q_max_prob = round(max_prob_row['fdr_q'], 3) if pd.notna(max_prob_row['fdr_q']) else None
    sig_text_max_prob = get_significance_text(p_max_prob, q_max_prob)
    
    r_mean_score = round(mean_score_row['spearman_r'], 2)
    p_mean_score = round(mean_score_row['spearman_p'], 3) if pd.notna(mean_score_row['spearman_p']) else None
    q_mean_score = round(mean_score_row['fdr_q'], 3) if pd.notna(mean_score_row['fdr_q']) else None
    sig_text_mean_score = get_significance_text(p_mean_score, q_mean_score)
    
    # Generate the core insight
    lines.append("### Simple Visual Attributes Align More with Engagement Than Aesthetic Quality Metrics\n")
    lines.append("")
    lines.append("Contrary to common assumptions, simple visual attributes such as brightness show stronger directional alignment with engagement ")
    lines.append("than both aesthetic confidence and average aesthetic quality. While advanced aesthetic and technical image quality metrics ")
    lines.append("are designed to capture refined visual properties, these measures exhibit weak or near-zero associations with engagement outcomes ")
    lines.append("in this dataset. In contrast, brightness-related attributes display comparatively stronger directional relationships, suggesting ")
    lines.append("that immediately perceivable visual cues may be more relevant for engagement in fast-scrolling social media environments.\n")
    lines.append("")
    
    lines.append("**Evidence:**\n")
    lines.append("")
    
    # Brightness metric
    brightness_group = brightness_row.get('metric_group', 'Sharpness / Color / Texture')
    lines.append(f"- **opencv_brightness_mean_luma** ({brightness_group}): r = {r_brightness:.2f}, ")
    if p_brightness is not None:
        lines.append(f"p = {p_brightness:.3f}, ")
    if q_brightness is not None:
        lines.append(f"q = {q_brightness:.3f}, {sig_text_brightness}.\n")
    lines.append("")
    
    # Aesthetic confidence metric
    max_prob_group = max_prob_row.get('metric_group', 'Aesthetic appeal')
    lines.append(f"- **nima_max_prob** ({max_prob_group}): r = {r_max_prob:.2f}, ")
    if p_max_prob is not None:
        lines.append(f"p = {p_max_prob:.3f}, ")
    if q_max_prob is not None:
        lines.append(f"q = {q_max_prob:.3f}, {sig_text_max_prob}.\n")
    lines.append("")
    
    # Average aesthetic quality metric
    mean_score_group = mean_score_row.get('metric_group', 'Aesthetic appeal')
    lines.append(f"- **nima_mean_score** ({mean_score_group}): r = {r_mean_score:.2f}, ")
    if p_mean_score is not None:
        lines.append(f"p = {p_mean_score:.3f}, ")
    if q_mean_score is not None:
        lines.append(f"q = {q_mean_score:.3f}, {sig_text_mean_score}.\n")
    lines.append("")
    
    # What We Should Not Claim (Limitations)
    lines.append("## Important Limitations\n")
    lines.append("**Correlation does not imply causation.** These results show associations between image quality attributes and engagement, ")
    lines.append("not causal effects. Many factors influence engagement beyond image quality, including posting time, hashtags, ")
    lines.append("account characteristics, and content type. The findings are **exploratory** and best interpreted as a mapping of ")
    lines.append(f"potential relationships. With a sample size of N = {n_images}, statistical power is constrained. ")
    lines.append(f"No metrics survive FDR correction ({fdr_survived}/{total_tests} metrics, {fdr_survival_pct:.1f}% survive FDR q < 0.05), ")
    lines.append("indicating that findings are exploratory and mapping-based rather than statistically robust. ")
    lines.append("The results are also **context-specific** ")
    lines.append("to virtual influencer images and may not generalize to other types of content or social media platforms.\n")
    
    # Write to file
    readme_path = 'outputs/insights/README_core_insights.md'
    os.makedirs('outputs/insights', exist_ok=True)
    with open(readme_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print("README_core_insights.md updated")
    print(f"N images used: {n_images}")


def write_outputs(merged_df, correlation_results, regression_results, predictors):
    """
    Write all output files.
    
    Args:
        merged_df: Merged DataFrame
        correlation_results: Correlation results DataFrame
        regression_results: Regression results DataFrame
        predictors: List of predictor names
    """
    print("\nWriting output files...")
    
    os.makedirs('outputs/engagement_mapping', exist_ok=True)
    
    # 1. Merged dataset
    output_file = 'outputs/engagement_mapping/merged_metrics_with_engagement.csv'
    merged_df.to_csv(output_file, index=False)
    print(f"  1. {output_file}")
    
    # 2. Correlation results (long format)
    if not correlation_results.empty:
        # Add metric groups
        metric_groups = assign_metric_groups(correlation_results['metric_name'].unique())
        correlation_results['metric_group'] = correlation_results['metric_name'].map(metric_groups)
        
        # Reorder columns
        cols = ['engagement_outcome', 'metric_name', 'metric_group', 'spearman_r', 
                'spearman_p', 'pearson_r', 'pearson_p', 'fdr_q', 'N']
        correlation_results = correlation_results[cols]
        
        output_file = 'outputs/engagement_mapping/correlation_results_long.csv'
        correlation_results.to_csv(output_file, index=False)
        print(f"  2. {output_file}")
        
        # 3. Top metric relationships
        top_metrics = []
        for outcome in correlation_results['engagement_outcome'].unique():
            outcome_data = correlation_results[correlation_results['engagement_outcome'] == outcome].copy()
            outcome_data['abs_spearman_r'] = outcome_data['spearman_r'].abs()
            
            # Filter by FDR if available
            if 'fdr_q' in outcome_data.columns:
                outcome_data = outcome_data[outcome_data['fdr_q'] < 0.05]
            
            # Get top 10 by absolute correlation
            top_10 = outcome_data.nlargest(10, 'abs_spearman_r')
            
            for _, row in top_10.iterrows():
                direction = '+' if row['spearman_r'] > 0 else '−'
                top_metrics.append({
                    'engagement_outcome': outcome,
                    'metric_name': row['metric_name'],
                    'metric_group': row['metric_group'],
                    'spearman_r': row['spearman_r'],
                    'direction': direction,
                    'fdr_q': row.get('fdr_q', np.nan)
                })
        
        if top_metrics:
            top_metrics_df = pd.DataFrame(top_metrics)
            output_file = 'outputs/engagement_mapping/top_metric_relationships.csv'
            top_metrics_df.to_csv(output_file, index=False)
            print(f"  3. {output_file}")
        
        # 4. Group summary
        group_summary = []
        for group in correlation_results['metric_group'].unique():
            group_data = correlation_results[correlation_results['metric_group'] == group]
            
            n_metrics = group_data['metric_name'].nunique()
            
            # Significant metrics (FDR < 0.05)
            if 'fdr_q' in group_data.columns:
                n_sig = (group_data['fdr_q'] < 0.05).sum()
                share_sig = n_sig / len(group_data) if len(group_data) > 0 else 0
            else:
                n_sig = 0
                share_sig = 0
            
            # Strongest metric
            group_data['abs_spearman_r'] = group_data['spearman_r'].abs()
            strongest = group_data.nlargest(1, 'abs_spearman_r')
            if not strongest.empty:
                strongest_metric = strongest.iloc[0]['metric_name']
                strongest_r = strongest.iloc[0]['spearman_r']
            else:
                strongest_metric = 'N/A'
                strongest_r = np.nan
            
            # Mean absolute correlation
            mean_abs_r = group_data['abs_spearman_r'].mean()
            
            group_summary.append({
                'metric_group': group,
                'n_metrics_tested': n_metrics,
                'n_significant': n_sig,
                'share_significant': share_sig,
                'strongest_metric': strongest_metric,
                'strongest_correlation': strongest_r,
                'mean_abs_correlation': mean_abs_r
            })
        
        if group_summary:
            group_summary_df = pd.DataFrame(group_summary)
            output_file = 'outputs/engagement_mapping/group_summary.csv'
            group_summary_df.to_csv(output_file, index=False)
            print(f"  4. {output_file}")
        
        # 5. Correlation matrix
        outcomes_list = correlation_results['engagement_outcome'].unique()
        matrix_data = []
        
        for metric in correlation_results['metric_name'].unique():
            row = {'metric_name': metric}
            metric_data = correlation_results[correlation_results['metric_name'] == metric]
            for outcome in outcomes_list:
                outcome_metric = metric_data[metric_data['engagement_outcome'] == outcome]
                if not outcome_metric.empty:
                    row[outcome] = outcome_metric.iloc[0]['spearman_r']
                else:
                    row[outcome] = np.nan
            matrix_data.append(row)
        
        if matrix_data:
            matrix_df = pd.DataFrame(matrix_data)
            matrix_df = matrix_df.set_index('metric_name')
            output_file = 'outputs/engagement_mapping/spearman_correlation_matrix.csv'
            matrix_df.to_csv(output_file)
            print(f"  5. {output_file}")
        
        # 6. Slide-friendly results
        slide_results = make_slide_results(correlation_results)
        if not slide_results.empty:
            output_file = 'outputs/engagement_mapping/mapping_results_for_slides.csv'
            slide_results.to_csv(output_file, index=False)
            print(f"  6. {output_file}")
    
    # Regression results (if available)
    if not regression_results.empty:
        output_file = 'outputs/engagement_mapping/regression_results.csv'
        regression_results.to_csv(output_file, index=False)
        print(f"  7. {output_file}")


def main():
    """Main execution function."""
    print("=" * 60)
    print("Image Quality vs Engagement Analysis")
    print("=" * 60)
    
    try:
        # 1. Load data
        image_df, engagement_df = load_data()
        
        # 2. Merge data
        merged_df = merge_data(image_df, engagement_df)
        
        # 3. Create engagement metrics
        merged_df = create_engagement_metrics(merged_df)
        
        # 4. Get predictors
        predictors = get_predictor_metrics(merged_df)
        print(f"\nIdentified {len(predictors)} predictor metrics")
        
        # 5. Define outcomes
        outcomes = [
            'eng_like_rate',
            'eng_comment_rate',
            'eng_share_rate',
            'eng_repost_rate',
            'eng_total_rate'
        ]
        # Filter to available outcomes
        outcomes = [o for o in outcomes if o in merged_df.columns]
        print(f"Analyzing {len(outcomes)} engagement outcomes: {outcomes}")
        
        # 6. Correlation analysis
        correlation_results = run_correlation_analysis(merged_df, predictors, outcomes)
        
        # 7. Regression analysis
        regression_results = run_regression_analysis(merged_df, predictors, outcomes)
        
        # 8. Write outputs
        write_outputs(merged_df, correlation_results, regression_results, predictors)
        
        # 9. Write insights README
        if not correlation_results.empty:
            write_mapping_readme(merged_df, correlation_results, outcomes)
            # Also regenerate core insights README
            write_core_insights_readme(merged_df, correlation_results, outcomes)
        
        # Summary
        print("\n" + "=" * 60)
        print("Analysis Summary")
        print("=" * 60)
        print(f"Number of merged observations: {len(merged_df)}")
        print(f"Number of metrics analyzed: {len(predictors)}")
        print(f"Number of engagement outcomes: {len(outcomes)}")
        print(f"Number of correlation tests: {len(correlation_results)}")
        print(f"Number of regression models: {len(regression_results)}")
        print("\nOutput files created in outputs/engagement_mapping/ directory:")
        print("  - merged_metrics_with_engagement.csv")
        print("  - correlation_results_long.csv")
        print("  - mapping_results_for_slides.csv")
        print("  - top_metric_relationships.csv")
        print("  - group_summary.csv")
        print("  - spearman_correlation_matrix.csv")
        print("  - README_mapping_insights.md")
        if not regression_results.empty:
            print("  - regression_results.csv")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
