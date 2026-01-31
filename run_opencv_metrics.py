"""
OpenCV Handcrafted Visual Metrics Analysis Script

This script computes a comprehensive set of handcrafted visual metrics for images
using OpenCV, NumPy, and scikit-image. The metrics are organized into five groups:

A) Sharpness/Blur: Measures image sharpness and blur using Laplacian variance,
   Sobel gradients, and frequency domain analysis.

B) Edges/Texture: Analyzes edge density, gradient statistics, and texture
   characteristics using GLCM (Gray-Level Co-occurrence Matrix) features.

C) Brightness/Contrast: Computes luminance statistics and contrast measures
   including RMS and Michelson contrast.

D) Noise: Estimates noise levels using Laplacian-based and high-frequency
   filtering approaches.

E) Color: Analyzes color properties including saturation, hue distribution,
   and perceptual colorfulness.
"""

import os
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

import numpy as np
import pandas as pd
import cv2
from PIL import Image

# Force rerun mode: if True, delete output file and recompute for all images
FORCE_RERUN = True
from pathlib import Path
from scipy import stats

# Try to import scikit-image, with fallback if it fails
try:
    from skimage.feature import graycomatrix, graycoprops
    SKIMAGE_AVAILABLE = True
except (ImportError, ValueError) as e:
    print(f"Warning: scikit-image not available ({e}). GLCM texture features will be disabled.")
    SKIMAGE_AVAILABLE = False
    # Create dummy functions
    def graycomatrix(*args, **kwargs):
        return None
    def graycoprops(*args, **kwargs):
        return np.array([[0.0]])


def rgb_to_luma(rgb_image):
    """
    Convert RGB image to luminance (grayscale) using ITU-R BT.601 formula.
    
    Args:
        rgb_image: RGB image array (H, W, 3)
        
    Returns:
        Luminance image array (H, W)
    """
    # ITU-R BT.601 coefficients
    luma = 0.299 * rgb_image[:, :, 0] + 0.587 * rgb_image[:, :, 1] + 0.114 * rgb_image[:, :, 2]
    return luma.astype(np.float64)


def compute_sharpness_metrics(gray_image):
    """
    Compute sharpness and blur metrics.
    
    A) Sharpness/Blur metrics:
    - Laplacian variance: Higher variance indicates sharper image
    - Tenengrad (Sobel gradient): Mean and variance of gradient magnitude
    - FFT high-frequency ratio: Ratio of high-frequency energy
    
    Args:
        gray_image: Grayscale image array (H, W)
        
    Returns:
        dict: Sharpness metrics
    """
    metrics = {}
    
    # Laplacian variance (sharpness measure)
    laplacian = cv2.Laplacian(gray_image.astype(np.uint8), cv2.CV_64F)
    metrics['sharp_laplacian_var'] = float(np.var(laplacian))
    
    # Tenengrad (Sobel gradient magnitude)
    sobel_x = cv2.Sobel(gray_image.astype(np.uint8), cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_image.astype(np.uint8), cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    metrics['sharp_tenengrad_mean'] = float(np.mean(gradient_magnitude))
    metrics['sharp_tenengrad_var'] = float(np.var(gradient_magnitude))
    
    # FFT high-frequency ratio (blur measure)
    # Compute 2D FFT
    f_transform = np.fft.fft2(gray_image.astype(np.float64))
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.abs(f_shift)
    
    # Define high-frequency region (outer 50% of spectrum)
    h, w = gray_image.shape
    center_h, center_w = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    mask = np.sqrt((x - center_w)**2 + (y - center_h)**2)
    max_radius = min(center_h, center_w)
    high_freq_mask = mask > (max_radius * 0.5)
    
    total_energy = np.sum(magnitude_spectrum**2)
    high_freq_energy = np.sum(magnitude_spectrum[high_freq_mask]**2)
    metrics['blur_fft_highfreq_ratio'] = float(high_freq_energy / (total_energy + 1e-10))
    
    return metrics


def compute_edge_texture_metrics(gray_image):
    """
    Compute edge and texture metrics.
    
    B) Edges/Texture metrics:
    - Canny edge density: Proportion of edge pixels
    - Mean gradient: Average gradient magnitude
    - GLCM features: Contrast, homogeneity, energy, correlation
    
    Args:
        gray_image: Grayscale image array (H, W)
        
    Returns:
        dict: Edge and texture metrics
    """
    metrics = {}
    
    # Normalize to 0-255 for Canny
    gray_uint8 = cv2.normalize(gray_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Canny edge detection
    edges = cv2.Canny(gray_uint8, 50, 150)
    total_pixels = gray_image.size
    edge_pixels = np.sum(edges > 0)
    metrics['edge_density_canny'] = float(edge_pixels / total_pixels)
    
    # Mean gradient
    sobel_x = cv2.Sobel(gray_uint8, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_uint8, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    metrics['edge_mean_gradient'] = float(np.mean(gradient_magnitude))
    
    # GLCM texture features
    if SKIMAGE_AVAILABLE:
        # Quantize to 8 levels for GLCM computation
        gray_quantized = (gray_uint8 // 32).astype(np.uint8)
        
        # Compute GLCM (distance=1, angles=[0, 45, 90, 135])
        try:
            glcm = graycomatrix(gray_quantized, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                               levels=8, symmetric=True, normed=True)
            
            # Compute properties (average across angles)
            contrast = graycoprops(glcm, 'contrast').mean()
            homogeneity = graycoprops(glcm, 'homogeneity').mean()
            energy = graycoprops(glcm, 'energy').mean()
            correlation = graycoprops(glcm, 'correlation').mean()
            
            metrics['texture_glcm_contrast'] = float(contrast)
            metrics['texture_glcm_homogeneity'] = float(homogeneity)
            metrics['texture_glcm_energy'] = float(energy)
            metrics['texture_glcm_correlation'] = float(correlation)
        except Exception as e:
            # Fallback if GLCM computation fails
            metrics['texture_glcm_contrast'] = 0.0
            metrics['texture_glcm_homogeneity'] = 0.0
            metrics['texture_glcm_energy'] = 0.0
            metrics['texture_glcm_correlation'] = 0.0
    else:
        # GLCM not available
        metrics['texture_glcm_contrast'] = 0.0
        metrics['texture_glcm_homogeneity'] = 0.0
        metrics['texture_glcm_energy'] = 0.0
        metrics['texture_glcm_correlation'] = 0.0
    
    return metrics


def compute_brightness_contrast_metrics(gray_image):
    """
    Compute brightness and contrast metrics.
    
    C) Brightness/Contrast metrics:
    - Luminance mean and std: Basic brightness statistics
    - RMS contrast: Root mean square contrast
    - Michelson contrast: (max - min) / (max + min)
    
    Args:
        gray_image: Grayscale image array (H, W)
        
    Returns:
        dict: Brightness and contrast metrics
    """
    metrics = {}
    
    # Brightness statistics
    metrics['brightness_mean_luma'] = float(np.mean(gray_image))
    metrics['brightness_std_luma'] = float(np.std(gray_image))
    
    # RMS contrast
    mean_val = np.mean(gray_image)
    rms_contrast = np.sqrt(np.mean((gray_image - mean_val)**2))
    metrics['contrast_rms'] = float(rms_contrast)
    
    # Michelson contrast
    min_val = np.min(gray_image)
    max_val = np.max(gray_image)
    if (max_val + min_val) > 0:
        michelson_contrast = (max_val - min_val) / (max_val + min_val + 1e-10)
    else:
        michelson_contrast = 0.0
    metrics['contrast_michelson'] = float(michelson_contrast)
    
    return metrics


def compute_noise_metrics(gray_image):
    """
    Compute noise estimation metrics.
    
    D) Noise metrics:
    - Laplacian MAD: Median absolute deviation of Laplacian (noise proxy)
    - High-frequency std: Standard deviation of high-pass filtered image
    
    Args:
        gray_image: Grayscale image array (H, W)
        
    Returns:
        dict: Noise metrics
    """
    metrics = {}
    
    # Laplacian MAD (noise proxy)
    laplacian = cv2.Laplacian(gray_image.astype(np.uint8), cv2.CV_64F)
    laplacian_median = np.median(laplacian)
    mad = np.median(np.abs(laplacian - laplacian_median))
    metrics['noise_laplacian_mad'] = float(mad)
    
    # High-frequency std (using high-pass filter)
    # Create high-pass filter (subtract low-pass from original)
    kernel_size = 5
    low_pass = cv2.GaussianBlur(gray_image.astype(np.float64), (kernel_size, kernel_size), 0)
    high_pass = gray_image.astype(np.float64) - low_pass
    metrics['noise_highfreq_std'] = float(np.std(high_pass))
    
    return metrics


def compute_color_metrics(rgb_image):
    """
    Compute color metrics.
    
    E) Color metrics:
    - Saturation mean and std: Color intensity statistics
    - Hue entropy: Distribution of hue values
    - Colorfulness (Hasler & Süsstrunk): Perceptual colorfulness measure
    
    Args:
        rgb_image: RGB image array (H, W, 3)
        
    Returns:
        dict: Color metrics
    """
    metrics = {}
    
    # Convert to HSV
    hsv = cv2.cvtColor(rgb_image.astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    
    # Saturation statistics
    metrics['saturation_mean'] = float(np.mean(s))
    metrics['saturation_std'] = float(np.std(s))
    
    # Hue entropy (distribution of hue values)
    # Normalize hue to 0-255 for histogram
    h_normalized = h.astype(np.float64)
    hist, _ = np.histogram(h_normalized, bins=256, range=(0, 256))
    hist = hist / (hist.sum() + 1e-10)  # Normalize to probabilities
    hist = hist[hist > 0]  # Remove zeros for entropy calculation
    hue_entropy = -np.sum(hist * np.log2(hist + 1e-10))
    metrics['hue_entropy'] = float(hue_entropy)
    
    # Colorfulness (Hasler & Süsstrunk, 2003)
    # Convert RGB to opponent color space
    rg = rgb_image[:, :, 0].astype(np.float64) - rgb_image[:, :, 1].astype(np.float64)
    yb = (rgb_image[:, :, 0].astype(np.float64) + rgb_image[:, :, 1].astype(np.float64)) / 2 - rgb_image[:, :, 2].astype(np.float64)
    
    # Compute mean and std
    rg_mean = np.mean(rg)
    rg_std = np.std(rg)
    yb_mean = np.mean(yb)
    yb_std = np.std(yb)
    
    # Colorfulness formula
    colorfulness = np.sqrt(rg_std**2 + yb_std**2) + 0.3 * np.sqrt(rg_mean**2 + yb_mean**2)
    metrics['colorfulness_hasler_susstrunk'] = float(colorfulness)
    
    return metrics


def compute_all_metrics(image_path):
    """
    Compute all visual metrics for a single image.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: All computed metrics
    """
    try:
        # Load image
        img = Image.open(image_path)
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Convert to numpy array
        rgb_array = np.array(img, dtype=np.float64)
        
        # Convert to grayscale (luminance)
        gray_array = rgb_to_luma(rgb_array)
        
        # Compute all metric groups
        all_metrics = {}
        
        # A) Sharpness/Blur
        sharpness_metrics = compute_sharpness_metrics(gray_array)
        all_metrics.update(sharpness_metrics)
        
        # B) Edges/Texture
        edge_texture_metrics = compute_edge_texture_metrics(gray_array)
        all_metrics.update(edge_texture_metrics)
        
        # C) Brightness/Contrast
        brightness_contrast_metrics = compute_brightness_contrast_metrics(gray_array)
        all_metrics.update(brightness_contrast_metrics)
        
        # D) Noise
        noise_metrics = compute_noise_metrics(gray_array)
        all_metrics.update(noise_metrics)
        
        # E) Color
        color_metrics = compute_color_metrics(rgb_array)
        all_metrics.update(color_metrics)
        
        return all_metrics
        
    except Exception as e:
        print(f"  Error computing metrics for {image_path.name}: {e}")
        return None


def analyze_images(images_dir='images', output_dir='outputs'):
    """
    Analyze all images in the directory using handcrafted visual metrics.
    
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
        
        metrics = compute_all_metrics(img_path)
        if metrics is not None:
            # Add image name
            metrics['image_name'] = img_path.name
            results.append(metrics)
        else:
            print(f"  Skipping {img_path.name} due to computation error")
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Reorder columns to put image_name first
    if 'image_name' in df.columns:
        cols = ['image_name'] + [c for c in df.columns if c != 'image_name']
        df = df[cols]
    
    return df


def main():
    """Main execution function."""
    print("=" * 60)
    print("OpenCV Handcrafted Visual Metrics Analysis")
    print("=" * 60)
    
    # Create output directory if it doesn't exist
    os.makedirs('outputs/metrics', exist_ok=True)
    
    # Handle FORCE_RERUN mode
    output_file = os.path.join('outputs/metrics', 'opencv_metrics.csv')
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
    print("\nMetric groups:")
    print("  A) Sharpness/Blur: sharp_laplacian_var, sharp_tenengrad_mean, sharp_tenengrad_var, blur_fft_highfreq_ratio")
    print("  B) Edges/Texture: edge_density_canny, edge_mean_gradient, texture_glcm_*")
    print("  C) Brightness/Contrast: brightness_mean_luma, brightness_std_luma, contrast_rms, contrast_michelson")
    print("  D) Noise: noise_laplacian_mad, noise_highfreq_std")
    print("  E) Color: saturation_mean, saturation_std, hue_entropy, colorfulness_hasler_susstrunk")


if __name__ == '__main__':
    main()
