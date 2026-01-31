"""
Merge Image Quality Metrics Script

This script merges all metric CSV files from the outputs/ folder into a single
comprehensive dataset. It standardizes column names, adds tool prefixes, and
creates documentation for all metrics.
"""

import os
import pandas as pd
from pathlib import Path
import warnings

# Known tool prefixes
TOOL_PREFIXES = ['nima_', 'brisque_', 'piqe_', 'opencv_', 'niqe_']


def get_images_in_folder(images_dir='images'):
    """
    Get set of all image filenames in the images folder.
    
    Args:
        images_dir: Directory containing images
        
    Returns:
        set: Set of image filenames
    """
    images_path = Path(images_dir)
    if not images_path.exists():
        return set()
    
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.JPG', '*.JPEG', '*.PNG', '*.WEBP']
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_path.glob(ext))
    
    # Remove duplicates (case-insensitive) and return just filenames
    seen = set()
    unique_files = []
    for img in image_files:
        key = img.name.lower()
        if key not in seen:
            seen.add(key)
            unique_files.append(img.name)
    
    return set(unique_files)


def check_coverage(loaded_data, images_dir='images'):
    """
    Check coverage of each tool's metrics against images in folder.
    
    Args:
        loaded_data: Dictionary mapping tool names to DataFrames
        images_dir: Directory containing images
        
    Returns:
        dict: Coverage information
    """
    images_in_folder = get_images_in_folder(images_dir)
    total_images = len(images_in_folder)
    
    if total_images == 0:
        print(f"Warning: No images found in '{images_dir}' folder")
        return {}
    
    coverage_info = {}
    
    print("\n" + "=" * 60)
    print("Coverage Sanity Check")
    print("=" * 60)
    print(f"Total images in '{images_dir}' folder: {total_images}")
    print()
    print(f"{'Tool':<15} {'Images Covered':<20} {'Missing':<20} {'Coverage %':<15}")
    print("-" * 70)
    
    for tool_name, df in loaded_data.items():
        if 'image_name' not in df.columns:
            # Try to find the key column
            key_cols = ['image_name', 'image_filename', 'filename', 'file_name']
            key_col = None
            for kc in key_cols:
                if kc in df.columns:
                    key_col = kc
                    break
            if key_col is None:
                print(f"{tool_name:<15} {'ERROR: No key column':<20}")
                continue
        else:
            key_col = 'image_name'
        
        images_covered = set(df[key_col].dropna().astype(str))
        images_covered_count = len(images_covered)
        missing_images = images_in_folder - images_covered
        missing_count = len(missing_images)
        coverage_pct = (images_covered_count / total_images * 100) if total_images > 0 else 0
        
        coverage_info[tool_name] = {
            'images_covered': images_covered_count,
            'missing_count': missing_count,
            'missing_images': missing_images,
            'coverage_pct': coverage_pct
        }
        
        status = "✓" if missing_count == 0 else "⚠️"
        print(f"{tool_name:<15} {images_covered_count:<20} {missing_count:<20} {coverage_pct:.1f}% {status}")
        
        # Print warning if coverage is incomplete
        if missing_count > 0:
            print(f"  ⚠️  WARNING: {tool_name} is missing {missing_count} images!")
            if missing_count <= 10:
                print(f"     Missing: {', '.join(sorted(missing_images))}")
            else:
                missing_list = sorted(list(missing_images))[:10]
                print(f"     Missing (first 10): {', '.join(missing_list)}")
                print(f"     ... and {missing_count - 10} more")
    
    print("-" * 70)
    print()
    
    return coverage_info


def load_metrics(outputs_dir='outputs/metrics'):
    """
    Load all metrics CSV files matching the pattern *_metrics.csv.
    
    Args:
        outputs_dir: Directory containing metric CSV files
        
    Returns:
        dict: Dictionary mapping tool names to DataFrames
    """
    outputs_path = Path(outputs_dir)
    if not outputs_path.exists():
        print(f"Warning: Outputs directory '{outputs_dir}' does not exist.")
        return {}
    
    # Find all metrics files (exclude the merged output file)
    metrics_files = sorted([f for f in outputs_path.glob('*_metrics.csv') 
                           if f.name != 'all_image_metrics.csv'])
    
    if not metrics_files:
        print(f"Warning: No *_metrics.csv files found in '{outputs_dir}'.")
        return {}
    
    loaded_data = {}
    for file_path in metrics_files:
        try:
            # Extract tool name from filename (e.g., "nima_metrics.csv" -> "nima")
            tool_name = file_path.stem.replace('_metrics', '')
            
            df = pd.read_csv(file_path)
            loaded_data[tool_name] = df
            print(f"Loaded: {file_path.name} ({len(df)} rows, {len(df.columns)} columns)")
        except Exception as e:
            print(f"Warning: Failed to load {file_path.name}: {e}")
            continue
    
    return loaded_data


def standardize_columns(df, tool_name):
    """
    Standardize column names and add tool prefix if needed.
    
    Args:
        df: DataFrame to process
        tool_name: Name of the tool (used for prefix)
        
    Returns:
        DataFrame with standardized columns
    """
    df = df.copy()
    
    # Standardize the join key column
    key_columns = ['image_name', 'image_filename', 'filename', 'file_name']
    key_found = None
    
    for key_col in key_columns:
        if key_col in df.columns:
            key_found = key_col
            break
    
    if key_found is None:
        raise ValueError(f"No recognized key column found in {tool_name} metrics. "
                        f"Expected one of: {key_columns}")
    
    # Rename key column to image_name
    if key_found != 'image_name':
        df = df.rename(columns={key_found: 'image_name'})
    
    # Add tool prefix to non-key columns
    prefix = f"{tool_name}_"
    
    new_columns = {}
    for col in df.columns:
        if col == 'image_name':
            new_columns[col] = col
        else:
            # Check if column already has a known prefix
            has_prefix = any(col.startswith(p) for p in TOOL_PREFIXES)
            
            # Also check if column name already clearly indicates the tool
            # (e.g., "brisque_score" is clearly from BRISQUE, even without underscore)
            clearly_from_tool = col.startswith(tool_name)
            
            if has_prefix or clearly_from_tool:
                # Already clearly prefixed or tool-identified, keep as is
                new_columns[col] = col
            else:
                # Add prefix
                new_columns[col] = f"{prefix}{col}"
    
    df = df.rename(columns=new_columns)
    
    return df


def merge_all(loaded_data):
    """
    Merge all metric DataFrames using outer join on image_name.
    
    Args:
        loaded_data: Dictionary mapping tool names to DataFrames
        
    Returns:
        Merged DataFrame
    """
    if not loaded_data:
        raise ValueError("No data to merge.")
    
    # Start with first dataframe
    tool_names = list(loaded_data.keys())
    merged_df = loaded_data[tool_names[0]].copy()
    
    # Merge remaining dataframes
    for tool_name in tool_names[1:]:
        df = loaded_data[tool_name].copy()
        
        # Perform outer join
        merged_df = pd.merge(merged_df, df, on='image_name', how='outer', suffixes=('', f'__{tool_name}'))
    
    # Handle duplicate columns (shouldn't happen with proper prefixes, but just in case)
    # Check for columns that appear multiple times (excluding image_name)
    cols = merged_df.columns.tolist()
    seen = {}
    duplicates = []
    
    for col in cols:
        if col == 'image_name':
            continue
        base_col = col.split('__')[0]  # Remove suffix if present
        if base_col in seen:
            duplicates.append(col)
        else:
            seen[base_col] = col
    
    if duplicates:
        print(f"Warning: Found duplicate columns after merge: {duplicates}")
        print("These will be kept with their suffixes.")
    
    # Sort columns: image_name first, then alphabetically
    cols_sorted = ['image_name'] + sorted([c for c in merged_df.columns if c != 'image_name'])
    merged_df = merged_df[cols_sorted]
    
    return merged_df


def get_column_metadata():
    """
    Get metadata for all known metric columns.
    
    Returns:
        dict: Dictionary mapping column names to metadata
    """
    metadata = {
        # NIMA metrics
        'nima_mean_score': {
            'tool': 'NIMA',
            'meaning': 'Expected aesthetic rating (weighted average of 1-10 rating distribution)',
            'range': '1-10, higher = better aesthetic quality'
        },
        'nima_variance': {
            'tool': 'NIMA',
            'meaning': 'Variance of the rating distribution',
            'range': '≥0, higher = more uncertainty in rating'
        },
        'nima_std_dev': {
            'tool': 'NIMA',
            'meaning': 'Standard deviation of the rating distribution',
            'range': '≥0, higher = more spread in predicted ratings'
        },
        'nima_entropy': {
            'tool': 'NIMA',
            'meaning': 'Information entropy of the rating distribution',
            'range': '≥0, higher = more uncertainty in the distribution'
        },
        'nima_skewness': {
            'tool': 'NIMA',
            'meaning': 'Asymmetry of the rating distribution',
            'range': 'Any real number, positive = right-skewed (toward high ratings)'
        },
        'nima_kurtosis': {
            'tool': 'NIMA',
            'meaning': 'Tail heaviness of the rating distribution (excess kurtosis)',
            'range': 'Any real number, positive = heavy tails, negative = light tails'
        },
        'nima_prop_high': {
            'tool': 'NIMA',
            'meaning': 'Proportion of high ratings (8-10) in the distribution',
            'range': '0-1, higher = more probability mass on high ratings'
        },
        'nima_prop_mid': {
            'tool': 'NIMA',
            'meaning': 'Proportion of mid ratings (4-7) in the distribution',
            'range': '0-1, higher = more probability mass on mid ratings'
        },
        'nima_prop_low': {
            'tool': 'NIMA',
            'meaning': 'Proportion of low ratings (1-3) in the distribution',
            'range': '0-1, higher = more probability mass on low ratings'
        },
        'nima_max_prob': {
            'tool': 'NIMA',
            'meaning': 'Maximum probability value in the rating distribution',
            'range': '0-1, higher = more confident prediction'
        },
        'nima_max_rating': {
            'tool': 'NIMA',
            'meaning': 'Rating with the highest probability',
            'range': '1-10, the most likely aesthetic rating'
        },
        # NIMA probability columns
        'nima_prob_rating_1': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 1 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        'nima_prob_rating_2': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 2 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        'nima_prob_rating_3': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 3 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        'nima_prob_rating_4': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 4 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        'nima_prob_rating_5': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 5 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        'nima_prob_rating_6': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 6 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        'nima_prob_rating_7': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 7 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        'nima_prob_rating_8': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 8 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        'nima_prob_rating_9': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 9 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        'nima_prob_rating_10': {
            'tool': 'NIMA',
            'meaning': 'Predicted probability the image is rated 10 on a 1-10 aesthetic scale',
            'range': '0-1 probability'
        },
        # BRISQUE metrics
        'brisque_score': {
            'tool': 'BRISQUE',
            'meaning': 'BRISQUE quality score measuring spatial quality and distortions',
            'range': '≥0, lower = better quality (fewer distortions)'
        },
        # PIQE metrics
        'piqe_score': {
            'tool': 'PIQE',
            'meaning': 'PIQE quality score measuring perceptual block-level degradation',
            'range': '≥0, lower = better quality (fewer distorted blocks)'
        },
        'piqe_distorted_blocks': {
            'tool': 'PIQE',
            'meaning': 'Number of image blocks identified as distorted',
            'range': '≥0 integer, count of distorted blocks'
        },
        'piqe_total_blocks': {
            'tool': 'PIQE',
            'meaning': 'Total number of blocks analyzed',
            'range': '>0 integer, total block count'
        },
        'piqe_distorted_block_ratio': {
            'tool': 'PIQE',
            'meaning': 'Ratio of distorted blocks to total blocks',
            'range': '0-1, higher = more blocks are distorted'
        },
        'piqe_noise_blocks': {
            'tool': 'PIQE',
            'meaning': 'Number of blocks with high noise levels',
            'range': '≥0 integer'
        },
        'piqe_activity_blocks': {
            'tool': 'PIQE',
            'meaning': 'Number of blocks with low activity (texture)',
            'range': '≥0 integer'
        },
        'piqe_avg_noise_distorted': {
            'tool': 'PIQE',
            'meaning': 'Average noise level in distorted blocks',
            'range': '≥0, higher = more noise in distorted regions'
        },
        'piqe_avg_activity_distorted': {
            'tool': 'PIQE',
            'meaning': 'Average activity (texture) level in distorted blocks',
            'range': '≥0, higher = more texture in distorted regions'
        },
        # OpenCV metrics - Sharpness/Blur
        'opencv_sharp_laplacian_var': {
            'tool': 'OpenCV',
            'meaning': 'Variance of Laplacian operator (sharpness measure)',
            'range': '≥0, higher = sharper image'
        },
        'opencv_sharp_tenengrad_mean': {
            'tool': 'OpenCV',
            'meaning': 'Mean Sobel gradient magnitude (Tenengrad sharpness)',
            'range': '≥0, higher = sharper image'
        },
        'opencv_sharp_tenengrad_var': {
            'tool': 'OpenCV',
            'meaning': 'Variance of Sobel gradient magnitude',
            'range': '≥0, higher = more variation in sharpness'
        },
        'opencv_blur_fft_highfreq_ratio': {
            'tool': 'OpenCV',
            'meaning': 'Ratio of high-frequency energy in FFT spectrum',
            'range': '0-1, lower = more blur'
        },
        # OpenCV metrics - Edges/Texture
        'opencv_edge_density_canny': {
            'tool': 'OpenCV',
            'meaning': 'Proportion of pixels identified as edges by Canny detector',
            'range': '0-1, higher = more edges'
        },
        'opencv_edge_mean_gradient': {
            'tool': 'OpenCV',
            'meaning': 'Mean gradient magnitude across the image',
            'range': '≥0, higher = stronger edges'
        },
        'opencv_texture_glcm_contrast': {
            'tool': 'OpenCV',
            'meaning': 'GLCM contrast (local intensity variation)',
            'range': '≥0, higher = more texture contrast'
        },
        'opencv_texture_glcm_homogeneity': {
            'tool': 'OpenCV',
            'meaning': 'GLCM homogeneity (uniformity of texture)',
            'range': '0-1, higher = more uniform texture'
        },
        'opencv_texture_glcm_energy': {
            'tool': 'OpenCV',
            'meaning': 'GLCM energy (texture regularity)',
            'range': '0-1, higher = more regular texture'
        },
        'opencv_texture_glcm_correlation': {
            'tool': 'OpenCV',
            'meaning': 'GLCM correlation (linear dependency of gray levels)',
            'range': '-1 to 1, higher = more correlated texture'
        },
        # OpenCV metrics - Brightness/Contrast
        'opencv_brightness_mean_luma': {
            'tool': 'OpenCV',
            'meaning': 'Mean luminance (brightness)',
            'range': '0-255, higher = brighter image'
        },
        'opencv_brightness_std_luma': {
            'tool': 'OpenCV',
            'meaning': 'Standard deviation of luminance',
            'range': '≥0, higher = more variation in brightness'
        },
        'opencv_contrast_rms': {
            'tool': 'OpenCV',
            'meaning': 'Root mean square contrast',
            'range': '≥0, higher = more contrast'
        },
        'opencv_contrast_michelson': {
            'tool': 'OpenCV',
            'meaning': 'Michelson contrast: (max - min) / (max + min)',
            'range': '0-1, higher = more contrast'
        },
        # OpenCV metrics - Noise
        'opencv_noise_laplacian_mad': {
            'tool': 'OpenCV',
            'meaning': 'Median absolute deviation of Laplacian (noise proxy)',
            'range': '≥0, higher = more noise'
        },
        'opencv_noise_highfreq_std': {
            'tool': 'OpenCV',
            'meaning': 'Standard deviation of high-pass filtered image',
            'range': '≥0, higher = more high-frequency noise'
        },
        # OpenCV metrics - Color
        'opencv_saturation_mean': {
            'tool': 'OpenCV',
            'meaning': 'Mean color saturation',
            'range': '0-255, higher = more saturated colors'
        },
        'opencv_saturation_std': {
            'tool': 'OpenCV',
            'meaning': 'Standard deviation of color saturation',
            'range': '≥0, higher = more variation in saturation'
        },
        'opencv_hue_entropy': {
            'tool': 'OpenCV',
            'meaning': 'Entropy of hue distribution (color diversity)',
            'range': '≥0, higher = more diverse colors'
        },
        'opencv_colorfulness_hasler_susstrunk': {
            'tool': 'OpenCV',
            'meaning': 'Perceptual colorfulness measure (Hasler & Süsstrunk, 2003)',
            'range': '≥0, higher = more colorful image'
        }
    }
    
    return metadata


def write_readme(merged_df, loaded_data, output_file='outputs/metrics/README_metrics.md'):
    """
    Write comprehensive README documenting all metrics.
    
    Args:
        merged_df: Merged DataFrame
        loaded_data: Dictionary of loaded data (for source file info)
        output_file: Path to output README file
    """
    metadata = get_column_metadata()
    
    # Create README content
    lines = []
    lines.append("# Image Quality Metrics Documentation\n")
    lines.append("This document describes all metrics in the merged dataset `all_image_metrics.csv`.\n")
    
    # Source files section
    lines.append("## Source Files\n")
    lines.append("The merged dataset combines metrics from the following source files:\n")
    for tool_name, df in loaded_data.items():
        lines.append(f"- **{tool_name}_metrics.csv**: {len(df.columns)} columns, {len(df)} images")
    lines.append("")
    
    # Merge key
    lines.append("## Merge Key\n")
    lines.append("- **Column**: `image_name`")
    lines.append("- **Type**: Image filename (string)")
    lines.append("- **Join**: Outer join (all images from all sources are included)")
    lines.append("")
    
    # Data dictionary
    lines.append("## Data Dictionary\n")
    lines.append("| Column Name | Generated By | Meaning | Expected Range / Interpretation |")
    lines.append("|-------------|--------------|---------|--------------------------------|")
    
    # Sort columns: image_name first, then by tool, then alphabetically
    cols = sorted([c for c in merged_df.columns if c != 'image_name'])
    
    # Add image_name first
    lines.append("| `image_name` | - | Image filename (join key) | String |")
    
    # Add all other columns
    for col in cols:
        if col in metadata:
            info = metadata[col]
            tool = info['tool']
            meaning = info['meaning']
            range_info = info['range']
        else:
            # Unknown column - try to infer from name
            tool = 'Unknown'
            if col.startswith('nima_'):
                tool = 'NIMA'
            elif col.startswith('brisque_'):
                tool = 'BRISQUE'
            elif col.startswith('piqe_'):
                tool = 'PIQE'
            elif col.startswith('opencv_'):
                tool = 'OpenCV'
            elif col.startswith('niqe_'):
                tool = 'NIQE'
            
            meaning = 'See source tool documentation'
            range_info = 'See source tool documentation'
        
        # Escape pipe characters in text
        meaning = meaning.replace('|', '\\|')
        range_info = range_info.replace('|', '\\|')
        
        lines.append(f"| `{col}` | {tool} | {meaning} | {range_info} |")
    
    lines.append("")
    
    # Special notes
    lines.append("## Special Notes\n")
    lines.append("### NIMA Probability Columns\n")
    lines.append("The columns `nima_prob_rating_1` through `nima_prob_rating_10` represent the ")
    lines.append("predicted probability distribution that the image receives each rating (1-10) ")
    lines.append("on an aesthetic quality scale. These probabilities sum to 1.0 for each image.\n")
    lines.append("")
    lines.append("### Quality Score Interpretation\n")
    lines.append("- **NIMA**: Higher scores = better aesthetic quality (1-10 scale)")
    lines.append("- **BRISQUE**: Lower scores = better quality (fewer spatial distortions)")
    lines.append("- **PIQE**: Lower scores = better quality (fewer distorted blocks)")
    lines.append("")
    
    # Write to file
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"README written to: {output_file}")


def main():
    """Main execution function."""
    print("=" * 60)
    print("Merge Image Quality Metrics")
    print("=" * 60)
    print()
    
    # Load all metrics files
    loaded_data = load_metrics('outputs/metrics')
    
    if not loaded_data:
        print("Error: No metrics files found to merge.")
        return
    
    # Check coverage before merging
    coverage_info = check_coverage(loaded_data, images_dir='images')
    
    # Standardize columns and add prefixes
    standardized_data = {}
    for tool_name, df in loaded_data.items():
        try:
            standardized_df = standardize_columns(df, tool_name)
            standardized_data[tool_name] = standardized_df
        except Exception as e:
            print(f"Warning: Failed to standardize {tool_name} metrics: {e}")
            continue
    
    if not standardized_data:
        print("Error: No data could be standardized for merging.")
        return
    
    # Merge all dataframes
    try:
        merged_df = merge_all(standardized_data)
    except Exception as e:
        print(f"Error during merge: {e}")
        return
    
    # Save merged dataset
    output_file = 'outputs/metrics/all_image_metrics.csv'
    os.makedirs('outputs/metrics', exist_ok=True)
    merged_df.to_csv(output_file, index=False)
    
    print()
    print("=" * 60)
    print("Merge Summary")
    print("=" * 60)
    print(f"Total images: {len(merged_df)}")
    print(f"Total columns: {len(merged_df.columns)}")
    print(f"Merged files: {', '.join(sorted(standardized_data.keys()))}")
    print(f"Output file: {output_file}")
    print()
    
    # Check for missing files
    expected_files = ['nima', 'brisque', 'piqe', 'opencv']
    missing_files = [f"{f}_metrics.csv" for f in expected_files if f not in standardized_data]
    if missing_files:
        print(f"Note: Expected files not found: {', '.join(missing_files)}")
        print("(This is okay if those tools haven't been run yet.)")
        print()
    
    # Write README
    write_readme(merged_df, standardized_data)
    
    print()
    print("Merge complete!")


if __name__ == '__main__':
    main()
