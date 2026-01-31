"""
Convert Engagement Excel to CSV Script

This script reads engagement data from Excel and converts it to CSV format,
standardizing column names and matching image names to existing image files.
"""

import os
import warnings
warnings.filterwarnings('ignore')
import pandas as pd
from pathlib import Path
import re


def standardize_column_name(col_name):
    """
    Standardize column name: lowercase, trim, replace spaces and / with _.
    
    Args:
        col_name: Original column name
        
    Returns:
        Standardized column name
    """
    if pd.isna(col_name):
        return None
    
    # Convert to string and lowercase
    col = str(col_name).lower().strip()
    
    # Replace spaces and / with underscore
    col = re.sub(r'[\s/]+', '_', col)
    
    # Remove multiple underscores
    col = re.sub(r'_+', '_', col)
    
    # Remove leading/trailing underscores
    col = col.strip('_')
    
    return col


def get_existing_images(images_dir='images'):
    """
    Get list of existing image filenames.
    
    Args:
        images_dir: Directory containing images
        
    Returns:
        set: Set of image filenames (e.g., {'1.jpg', '2.jpg', ...})
    """
    images_path = Path(images_dir)
    if not images_path.exists():
        print(f"Warning: Images directory '{images_dir}' does not exist.")
        return set()
    
    # Get all image files
    image_files = (
        list(images_path.glob('*.jpg')) +
        list(images_path.glob('*.jpeg')) +
        list(images_path.glob('*.png')) +
        list(images_path.glob('*.webp')) +
        list(images_path.glob('*.JPG')) +
        list(images_path.glob('*.JPEG')) +
        list(images_path.glob('*.PNG')) +
        list(images_path.glob('*.WEBP'))
    )
    
    # Extract just the filenames
    image_names = {f.name for f in image_files}
    
    return image_names


def convert_excel_to_csv(excel_file='data/engagement_metrics.xlsx', 
                         output_file='data/engagement_metrics.csv',
                         images_dir='images'):
    """
    Convert Excel file to CSV with standardized column names and image matching.
    
    Args:
        excel_file: Path to input Excel file
        output_file: Path to output CSV file
        images_dir: Directory containing images
    """
    print("=" * 60)
    print("Convert Engagement Excel to CSV")
    print("=" * 60)
    
    # Check if Excel file exists (try root directory if not in data/)
    if not os.path.exists(excel_file):
        # Try root directory as fallback
        root_excel = os.path.basename(excel_file)
        if os.path.exists(root_excel):
            excel_file = root_excel
            print(f"  Found Excel file in root directory: {excel_file}")
        else:
            raise FileNotFoundError(f"Excel file not found. Checked: {excel_file} and {root_excel}")
    
    # Read Excel file (first sheet)
    print(f"\nReading Excel file: {excel_file}")
    try:
        df = pd.read_excel(excel_file, sheet_name=0, engine='openpyxl')  # First sheet
    except Exception as e:
        # Fallback: try reading with openpyxl directly
        try:
            from openpyxl import load_workbook
            wb = load_workbook(excel_file, read_only=True, data_only=True)
            ws = wb.active
            # Convert to DataFrame
            data = []
            headers = None
            for row in ws.iter_rows(values_only=True):
                if headers is None:
                    headers = [str(cell) if cell is not None else '' for cell in row]
                else:
                    data.append([cell for cell in row])
            df = pd.DataFrame(data, columns=headers)
            wb.close()
            print("  Read Excel using openpyxl directly")
        except Exception as e2:
            raise ValueError(f"Could not read Excel file: {e}. Also tried openpyxl directly: {e2}")
    
    print(f"Rows read from Excel: {len(df)}")
    print(f"Columns in Excel: {len(df.columns)}")
    
    # Standardize column names
    print("\nStandardizing column names...")
    df.columns = [standardize_column_name(col) for col in df.columns]
    
    # Find the image number/tag column
    image_col_candidates = ['image_no_tag', 'image_no', 'image_tag', 'image_number', 
                           'imageno', 'imagetag', 'no', 'tag', 'image']
    
    image_col = None
    for candidate in image_col_candidates:
        if candidate in df.columns:
            image_col = candidate
            break
    
    if image_col is None:
        # Try to find any column that looks like it contains integers
        for col in df.columns:
            if col != 'image_name':
                try:
                    # Try to convert to int
                    test_values = pd.to_numeric(df[col], errors='coerce').dropna()
                    if len(test_values) > 0 and test_values.dtype in ['int64', 'float64']:
                        # Check if values look like image numbers
                        if test_values.min() >= 1 and test_values.max() <= 1000:
                            image_col = col
                            print(f"  Found potential image column: {col}")
                            break
                except:
                    continue
    
    if image_col is None:
        raise ValueError(
            f"Could not find image number column. "
            f"Expected one of: {image_col_candidates}. "
            f"Found columns: {list(df.columns)}"
        )
    
    print(f"  Using column '{image_col}' for image numbers")
    
    # Create image_name column
    print("\nCreating image_name column...")
    try:
        # Convert to numeric, then to int, then to string, then add .jpg
        df['image_name'] = pd.to_numeric(df[image_col], errors='coerce').astype('Int64').astype(str) + '.jpg'
        
        # Handle NaN values (from conversion errors)
        df = df[df['image_name'] != 'nan.jpg']
        
        print(f"  Created image_name for {len(df)} rows")
    except Exception as e:
        raise ValueError(f"Error creating image_name from column '{image_col}': {e}")
    
    # Get existing images
    existing_images = get_existing_images(images_dir)
    print(f"\nFound {len(existing_images)} images in '{images_dir}' directory")
    
    # Filter to keep only rows with matching images
    initial_count = len(df)
    df = df[df['image_name'].isin(existing_images)].copy()
    final_count = len(df)
    
    print(f"\nFiltering results:")
    print(f"  Rows before filtering: {initial_count}")
    print(f"  Rows after filtering: {final_count}")
    print(f"  Rows removed: {initial_count - final_count}")
    print(f"  Unique image_name values: {df['image_name'].nunique()}")
    
    if final_count == 0:
        raise ValueError(
            "No rows matched existing images. "
            "Please check that image numbers in Excel correspond to image filenames."
        )
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    
    print(f"\nOutput saved to: {output_file}")
    print(f"  Rows: {len(df)}, Columns: {len(df.columns)}")
    
    print("\n" + "=" * 60)
    print("Conversion complete!")
    print("=" * 60)


def main():
    """Main execution function."""
    convert_excel_to_csv(
        excel_file='data/engagement_metrics.xlsx',
        output_file='data/engagement_metrics.csv',
        images_dir='images'
    )


if __name__ == '__main__':
    main()
