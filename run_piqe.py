"""
PIQE (Perception-based Image Quality Evaluator) Analysis Script

This script computes PIQE quality metrics for images.
PIQE is a no-reference image quality assessment algorithm that measures
perceptual distortions by analyzing block-level degradation in images.
It divides the image into blocks, computes activity and noise measures,
identifies distorted blocks, and calculates a quality score based on
the proportion and characteristics of distorted regions.

Lower PIQE scores indicate higher quality (better images).
"""

import os
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from pathlib import Path

# Force rerun mode: if True, delete output file and recompute for all images
FORCE_RERUN = True


def compute_piqe(image_array, block_size=16):
    """
    Compute PIQE (Perception-based Image Quality Evaluator) metrics.
    
    PIQE algorithm:
    1. Divide image into blocks
    2. Compute activity measure (variance of gradients) for each block
    3. Compute noise measure for each block
    4. Identify distorted blocks based on thresholds
    5. Calculate quality score based on distorted blocks
    
    Args:
        image_array: Input image as numpy array (H, W, C) or (H, W) in range [0, 255]
        block_size: Size of blocks for analysis (default: 16)
        
    Returns:
        dict: Dictionary containing PIQE metrics
    """
    # Convert to grayscale if needed
    if len(image_array.shape) == 3:
        if image_array.shape[2] == 3:
            # Convert RGB to grayscale
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array[:, :, 0]
    else:
        gray = image_array.copy()
    
    # Ensure uint8
    if gray.dtype != np.uint8:
        if gray.max() <= 1.0:
            gray = (gray * 255).astype(np.uint8)
        else:
            gray = gray.astype(np.uint8)
    
    h, w = gray.shape
    
    # Divide image into blocks
    num_blocks_h = h // block_size
    num_blocks_w = w // block_size
    total_blocks = num_blocks_h * num_blocks_w
    
    if total_blocks == 0:
        # Image too small, return default values
        return {
            'score': 100.0,
            'distorted_blocks': 0,
            'total_blocks': 0,
            'distorted_block_ratio': 0.0,
            'noise_blocks': 0,
            'activity_blocks': 0
        }
    
    # Compute gradients using Sobel operators
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    
    # Initialize block statistics
    block_activities = []
    block_noises = []
    distorted_blocks = 0
    noise_blocks = 0
    activity_blocks = 0
    
    # Process each block
    for i in range(num_blocks_h):
        for j in range(num_blocks_w):
            # Block boundaries
            y_start = i * block_size
            y_end = min((i + 1) * block_size, h)
            x_start = j * block_size
            x_end = min((j + 1) * block_size, w)
            
            block = gray[y_start:y_end, x_start:x_end]
            block_grad = gradient_magnitude[y_start:y_end, x_start:x_end]
            
            # Activity measure: variance of gradients in the block
            if block_grad.size > 0:
                activity = np.var(block_grad)
                block_activities.append(activity)
            else:
                activity = 0.0
                block_activities.append(activity)
            
            # Noise measure: mean absolute deviation from median
            block_flat = block.flatten()
            if len(block_flat) > 0:
                median_val = np.median(block_flat)
                mad = np.mean(np.abs(block_flat - median_val))
                block_noises.append(mad)
            else:
                block_noises.append(0.0)
    
    # Convert to numpy arrays
    block_activities = np.array(block_activities)
    block_noises = np.array(block_noises)
    
    # Compute thresholds for distorted block detection
    # PIQE identifies distorted blocks as those with low activity and high noise
    # Activity threshold: blocks below median activity are considered low-activity
    # Noise threshold: blocks above median noise are considered high-noise
    activity_median = np.median(block_activities)
    noise_median = np.median(block_noises)
    
    # Use more lenient thresholds: lower quartile for activity, upper quartile for noise
    activity_threshold = np.percentile(block_activities, 30)  # 30th percentile
    noise_threshold = np.percentile(block_noises, 70)  # 70th percentile
    
    # Identify distorted blocks: low activity AND high noise
    # Also consider blocks with very high noise relative to their activity
    activity_normalized = block_activities / (np.max(block_activities) + 1e-6)
    noise_normalized = block_noises / (np.max(block_noises) + 1e-6)
    
    # Distorted blocks: low activity and high noise, or high noise-to-activity ratio
    noise_to_activity_ratio = np.where(block_activities > 1e-6, 
                                       block_noises / (block_activities + 1e-6), 
                                       block_noises * 100)
    ratio_threshold = np.percentile(noise_to_activity_ratio, 75)
    
    distorted_mask = ((block_activities < activity_threshold) & (block_noises > noise_threshold)) | \
                     (noise_to_activity_ratio > ratio_threshold)
    distorted_blocks = np.sum(distorted_mask)
    
    # Additional statistics
    noise_blocks = np.sum(block_noises > noise_threshold)
    activity_blocks = np.sum(block_activities < activity_threshold)
    
    # Compute PIQE score
    # Higher score = more distortion = lower quality
    if total_blocks > 0:
        distorted_ratio = distorted_blocks / total_blocks
        
        # Compute quality score based on distorted blocks
        if distorted_blocks > 0:
            avg_noise_distorted = np.mean(block_noises[distorted_mask])
            avg_activity_distorted = np.mean(block_activities[distorted_mask])
            
            # PIQE score formula: combines noise, activity, and ratio of distorted blocks
            # Base score from noise-to-activity ratio in distorted blocks
            if avg_activity_distorted > 1e-6:
                base_score = (avg_noise_distorted / (avg_activity_distorted + 1e-6)) * 10
            else:
                base_score = avg_noise_distorted * 10
            
            # Scale by distorted block ratio and normalize
            score = base_score * (1 + distorted_ratio * 5)
        else:
            # No distorted blocks, high quality
            score = 0.0
            avg_noise_distorted = 0.0
            avg_activity_distorted = 0.0
    else:
        score = 100.0
        distorted_ratio = 0.0
        avg_noise_distorted = 0.0
        avg_activity_distorted = 0.0
    
    return {
        'score': float(score),
        'distorted_blocks': int(distorted_blocks),
        'total_blocks': int(total_blocks),
        'distorted_block_ratio': float(distorted_ratio),
        'noise_blocks': int(noise_blocks),
        'activity_blocks': int(activity_blocks),
        'avg_noise_distorted': float(np.mean(block_noises[distorted_mask])) if distorted_blocks > 0 else 0.0,
        'avg_activity_distorted': float(np.mean(block_activities[distorted_mask])) if distorted_blocks > 0 else 0.0
    }


def preprocess_image(image_path):
    """
    Load and preprocess image for PIQE computation.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        numpy array: Image array ready for processing
    """
    try:
        # Load image
        img = Image.open(image_path)
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Convert to numpy array
        img_array = np.array(img, dtype=np.uint8)
        
        return img_array
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None


def analyze_images(images_dir='images', output_dir='outputs'):
    """
    Analyze all images in the directory using PIQE.
    
    Args:
        images_dir: Directory containing images
        output_dir: Directory to save output CSV
        
    Returns:
        DataFrame with all computed metrics
    """
    # Get all image files
    images_path = Path(images_dir)
    image_files = (
        sorted(images_path.glob('*.jpg')) +
        sorted(images_path.glob('*.jpeg')) +
        sorted(images_path.glob('*.png')) +
        sorted(images_path.glob('*.webp')) +
        sorted(images_path.glob('*.JPG')) +
        sorted(images_path.glob('*.JPEG')) +
        sorted(images_path.glob('*.PNG')) +
        sorted(images_path.glob('*.WEBP'))
    )
    
    if not image_files:
        raise ValueError(f"No image files found in {images_dir}")
    
    print(f"Found {len(image_files)} images to process...")
    
    # Store results
    results = []
    
    # Process each image
    for img_path in image_files:
        print(f"Processing: {img_path.name}")
        
        try:
            # Load and preprocess image
            img_array = preprocess_image(img_path)
            if img_array is None:
                print(f"  Skipping {img_path.name} due to preprocessing error")
                continue
            
            # Compute PIQE metrics
            metrics = compute_piqe(img_array)
            
            # Prepare row data
            row = {
                'image_name': img_path.name,
                'piqe_score': metrics['score'],
                'piqe_distorted_blocks': metrics['distorted_blocks'],
                'piqe_total_blocks': metrics['total_blocks'],
                'piqe_distorted_block_ratio': metrics['distorted_block_ratio']
            }
            
            # Add additional metrics if available
            if 'noise_blocks' in metrics:
                row['piqe_noise_blocks'] = metrics['noise_blocks']
            if 'activity_blocks' in metrics:
                row['piqe_activity_blocks'] = metrics['activity_blocks']
            if 'avg_noise_distorted' in metrics:
                row['piqe_avg_noise_distorted'] = metrics['avg_noise_distorted']
            if 'avg_activity_distorted' in metrics:
                row['piqe_avg_activity_distorted'] = metrics['avg_activity_distorted']
            
            results.append(row)
            
        except Exception as e:
            print(f"  Error processing {img_path.name}: {e}")
            continue
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    return df


def main():
    """Main execution function."""
    print("=" * 60)
    print("PIQE Image Quality Analysis")
    print("=" * 60)
    
    # Create output directory if it doesn't exist
    os.makedirs('outputs/metrics', exist_ok=True)
    
    # Handle FORCE_RERUN mode
    output_file = os.path.join('outputs/metrics', 'piqe_metrics.csv')
    if FORCE_RERUN and os.path.exists(output_file):
        print(f"FORCE_RERUN=True: Deleting existing output file {output_file}")
        os.remove(output_file)
    
    # Analyze images
    df = analyze_images(images_dir='images', output_dir='outputs/metrics')
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    
    print(f"\nAnalysis complete!")
    print(f"Results saved to: {output_file}")
    print(f"Processed {len(df)} images")
    
    # Show column information
    print(f"\nOutput columns: {len(df.columns)}")
    print("  - image_name: Name of the image file")
    print("  - piqe_score: PIQE quality score (lower = better quality)")
    print("  - piqe_distorted_blocks: Number of blocks identified as distorted")
    print("  - piqe_total_blocks: Total number of blocks analyzed")
    print("  - piqe_distorted_block_ratio: Ratio of distorted blocks to total blocks")
    if 'piqe_noise_blocks' in df.columns:
        print("  - piqe_noise_blocks: Number of blocks with high noise")
    if 'piqe_activity_blocks' in df.columns:
        print("  - piqe_activity_blocks: Number of blocks with low activity")
    if 'piqe_avg_noise_distorted' in df.columns:
        print("  - piqe_avg_noise_distorted: Average noise in distorted blocks")
    if 'piqe_avg_activity_distorted' in df.columns:
        print("  - piqe_avg_activity_distorted: Average activity in distorted blocks")


if __name__ == '__main__':
    main()
