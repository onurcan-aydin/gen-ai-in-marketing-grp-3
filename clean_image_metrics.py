"""
Clean Image Metrics Script

This script detects and removes invalid or non-informative metrics from the
image quality metrics dataset. It removes columns that are:
- All null/NaN
- All zero
- Constant (no variance)
- Near-constant (very low variance or few unique values)
- Non-numeric (cannot be converted)

Outputs:
- outputs/metrics/all_image_metrics_clean.csv: Cleaned dataset
- outputs/metrics/removed_metrics_log.csv: Log of removed metrics
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Configurable thresholds
MIN_VARIANCE_THRESHOLD = 1e-6  # Minimum standard deviation to keep a column
MIN_UNIQUE_VALUES = 2  # Minimum unique non-null values required


def load_data(input_file='outputs/metrics/all_image_metrics.csv'):
    """
    Load the image metrics dataset.
    
    Args:
        input_file: Path to input CSV file
        
    Returns:
        DataFrame with image metrics
    """
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    df = pd.read_csv(input_file)
    print(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns")
    
    return df


def identify_invalid_metrics(df, id_column='image_name'):
    """
    Identify invalid or non-informative metric columns.
    
    Args:
        df: Input DataFrame
        id_column: Name of identifier column (to keep)
        
    Returns:
        dict: Mapping of metric_name -> removal_info
    """
    removal_log = []
    metric_columns = [col for col in df.columns if col != id_column]
    
    print(f"\nAnalyzing {len(metric_columns)} metric columns...")
    
    for col in metric_columns:
        reason = None
        unique_count = df[col].nunique()
        non_null_count = df[col].notna().sum()
        
        # Check if all values are null
        if df[col].isna().all():
            reason = 'all_null'
        
        # Check if all values are zero (for numeric columns)
        elif pd.api.types.is_numeric_dtype(df[col]):
            # Check if all non-null values are zero
            non_null_values = df[col].dropna()
            if len(non_null_values) > 0 and (non_null_values == 0).all():
                reason = 'all_zero'
            
            # Check if constant (all values identical, accounting for NaN)
            elif unique_count <= 1:
                reason = 'constant'
            
            # Check if near-constant (very low variance)
            else:
                col_std = df[col].std()
                if pd.isna(col_std) or col_std < MIN_VARIANCE_THRESHOLD:
                    reason = 'near_constant'
                elif unique_count < MIN_UNIQUE_VALUES:
                    reason = 'near_constant'
        
        # Check if non-numeric and cannot be converted
        else:
            try:
                # Try to convert to numeric
                pd.to_numeric(df[col], errors='raise')
                # If conversion succeeds, check for constant
                if unique_count <= 1:
                    reason = 'constant'
            except (ValueError, TypeError):
                reason = 'non_numeric'
        
        if reason:
            removal_log.append({
                'metric_name': col,
                'reason_removed': reason,
                'unique_value_count': unique_count,
                'non_null_count': non_null_count
            })
    
    return removal_log


def clean_metrics(df, removal_log, id_column='image_name'):
    """
    Remove invalid metrics from the dataset.
    
    Args:
        df: Input DataFrame
        removal_log: List of metrics to remove
        id_column: Name of identifier column (to keep)
        
    Returns:
        DataFrame with invalid columns removed
    """
    metrics_to_remove = [item['metric_name'] for item in removal_log]
    
    # Keep identifier column and all valid metrics
    columns_to_keep = [id_column] + [col for col in df.columns 
                                      if col != id_column and col not in metrics_to_remove]
    
    cleaned_df = df[columns_to_keep].copy()
    
    return cleaned_df


def write_outputs(cleaned_df, removal_log, id_column='image_name'):
    """
    Write cleaned dataset and removal log to files.
    
    Args:
        cleaned_df: Cleaned DataFrame
        removal_log: List of removed metrics
        id_column: Name of identifier column
    """
    os.makedirs('outputs/metrics', exist_ok=True)
    
    # Write cleaned dataset
    output_file = 'outputs/metrics/all_image_metrics_clean.csv'
    cleaned_df.to_csv(output_file, index=False)
    print(f"\nCleaned dataset written to: {output_file}")
    print(f"  Rows: {len(cleaned_df)}, Columns: {len(cleaned_df.columns)}")
    
    # Write removal log
    if removal_log:
        log_df = pd.DataFrame(removal_log)
        log_file = 'outputs/metrics/removed_metrics_log.csv'
        log_df.to_csv(log_file, index=False)
        print(f"Removal log written to: {log_file}")
    else:
        print("No metrics were removed.")


def print_summary(df, cleaned_df, removal_log):
    """
    Print summary statistics to console.
    
    Args:
        df: Original DataFrame
        cleaned_df: Cleaned DataFrame
        removal_log: List of removed metrics
    """
    print("\n" + "=" * 60)
    print("Cleaning Summary")
    print("=" * 60)
    
    original_count = len([col for col in df.columns if col != 'image_name'])
    cleaned_count = len([col for col in cleaned_df.columns if col != 'image_name'])
    removed_count = len(removal_log)
    
    # Row counts (images)
    original_rows = len(df)
    cleaned_rows = len(cleaned_df)
    
    print(f"Images (rows) before cleaning: {original_rows}")
    print(f"Images (rows) after cleaning: {cleaned_rows}")
    if original_rows != cleaned_rows:
        print(f"⚠️  WARNING: Row count changed! ({original_rows} → {cleaned_rows})")
    print()
    print(f"Total metrics before cleaning: {original_count}")
    print(f"Total metrics after cleaning: {cleaned_count}")
    print(f"Total metrics removed: {removed_count}")
    
    if removal_log:
        print("\nRemoved by reason:")
        reason_counts = {}
        for item in removal_log:
            reason = item['reason_removed']
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        
        for reason, count in sorted(reason_counts.items()):
            print(f"  {reason}: {count}")
    
    print("\n" + "=" * 60)


def main():
    """Main execution function."""
    print("=" * 60)
    print("Image Metrics Cleaning Script")
    print("=" * 60)
    
    try:
        # 1. Load data
        df = load_data('outputs/metrics/all_image_metrics.csv')
        
        # 2. Identify invalid metrics
        removal_log = identify_invalid_metrics(df, id_column='image_name')
        
        # 3. Clean metrics
        cleaned_df = clean_metrics(df, removal_log, id_column='image_name')
        
        # 4. Write outputs
        write_outputs(cleaned_df, removal_log, id_column='image_name')
        
        # 5. Print summary
        print_summary(df, cleaned_df, removal_log)
        
        print("\nCleaning complete!")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
