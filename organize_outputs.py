"""
Organize Output Files Script

This script reorganizes output files into a clear directory structure:
- metrics/ - Image quality metrics per image
- engagement_mapping/ - Technical mapping artifacts
- insights/ - Final presentation-ready outputs
- archive/ - Old/temporary files
"""

import os
import shutil
from pathlib import Path


def get_unique_filename(dest_dir, filename):
    """
    Get a unique filename if the target file already exists.
    
    Args:
        dest_dir: Destination directory
        filename: Original filename
        
    Returns:
        str: Unique filename (may have _v2, _v3 suffix)
    """
    dest_path = Path(dest_dir) / filename
    
    if not dest_path.exists():
        return filename
    
    # File exists, add version suffix
    base_name = Path(filename).stem
    extension = Path(filename).suffix
    version = 2
    
    while True:
        new_filename = f"{base_name}_v{version}{extension}"
        new_path = Path(dest_dir) / new_filename
        if not new_path.exists():
            return new_filename
        version += 1


def organize_outputs(outputs_dir='outputs'):
    """
    Reorganize output files into subdirectories.
    
    Args:
        outputs_dir: Base outputs directory
    """
    outputs_path = Path(outputs_dir)
    
    if not outputs_path.exists():
        print(f"Outputs directory '{outputs_dir}' does not exist.")
        return
    
    # Create subdirectories
    subdirs = {
        'metrics': outputs_path / 'metrics',
        'engagement_mapping': outputs_path / 'engagement_mapping',
        'insights': outputs_path / 'insights',
        'archive': outputs_path / 'archive'
    }
    
    for subdir in subdirs.values():
        subdir.mkdir(exist_ok=True)
    
    # File patterns and their destinations
    moved_files = {
        'metrics': [],
        'engagement_mapping': [],
        'insights': [],
        'archive': []
    }
    
    # Pattern 1: Metrics files
    metrics_patterns = [
        '*_metrics.csv',
        'all_image_metrics.csv',
        'README_metrics.md'
    ]
    
    for pattern in metrics_patterns:
        for file_path in outputs_path.glob(pattern):
            if file_path.is_file() and file_path.parent == outputs_path:
                unique_name = get_unique_filename(subdirs['metrics'], file_path.name)
                dest = subdirs['metrics'] / unique_name
                shutil.move(str(file_path), str(dest))
                moved_files['metrics'].append((file_path.name, unique_name))
    
    # Pattern 2: Engagement mapping files
    mapping_patterns = [
        'merged_*.csv',
        'correlation_*.csv',
        'mapping_*.csv',
        'top_*.csv',
        'group_*.csv',
        'spearman_*.csv',
        'regression_*.csv',
        'README_mapping_*.md'
    ]
    
    for pattern in mapping_patterns:
        for file_path in outputs_path.glob(pattern):
            if file_path.is_file() and file_path.parent == outputs_path:
                unique_name = get_unique_filename(subdirs['engagement_mapping'], file_path.name)
                dest = subdirs['engagement_mapping'] / unique_name
                shutil.move(str(file_path), str(dest))
                moved_files['engagement_mapping'].append((file_path.name, unique_name))
    
    # Pattern 3: Insights files (if any exist)
    insights_patterns = [
        'README_core_insights.md',
        'README_insights.md'
    ]
    
    for pattern in insights_patterns:
        for file_path in outputs_path.glob(pattern):
            if file_path.is_file() and file_path.parent == outputs_path:
                unique_name = get_unique_filename(subdirs['insights'], file_path.name)
                dest = subdirs['insights'] / unique_name
                shutil.move(str(file_path), str(dest))
                moved_files['insights'].append((file_path.name, unique_name))
    
    # Pattern 4: Archive remaining CSVs and old files
    archive_patterns = [
        '*.csv',
        '*.Rhistory',
        'README*.md'
    ]
    
    for pattern in archive_patterns:
        for file_path in outputs_path.glob(pattern):
            if file_path.is_file() and file_path.parent == outputs_path:
                # Skip if already moved
                already_moved = False
                for category_files in moved_files.values():
                    if any(orig == file_path.name for orig, _ in category_files):
                        already_moved = True
                        break
                
                if not already_moved:
                    unique_name = get_unique_filename(subdirs['archive'], file_path.name)
                    dest = subdirs['archive'] / unique_name
                    shutil.move(str(file_path), str(dest))
                    moved_files['archive'].append((file_path.name, unique_name))
    
    # Print summary
    print("=" * 60)
    print("Output Files Reorganization Summary")
    print("=" * 60)
    
    total_moved = 0
    for category, files in moved_files.items():
        if files:
            print(f"\n{category.upper().replace('_', ' ')} ({len(files)} files):")
            for orig, new in files:
                if orig == new:
                    print(f"  - {orig}")
                else:
                    print(f"  - {orig} → {new}")
            total_moved += len(files)
    
    if total_moved == 0:
        print("\nNo files to reorganize (files may already be in subdirectories)")
    else:
        print(f"\nTotal files moved: {total_moved}")
    
    print("\nDirectory structure:")
    print("  outputs/")
    print("    metrics/ - Image quality metrics per image")
    print("    engagement_mapping/ - Technical mapping artifacts")
    print("    insights/ - Final presentation-ready outputs")
    print("    archive/ - Old/temporary files")


def main():
    """Main execution function."""
    organize_outputs('outputs')


if __name__ == '__main__':
    main()
