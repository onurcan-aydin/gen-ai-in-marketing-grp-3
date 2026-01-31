"""
BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator) Analysis Script

This script computes BRISQUE quality metrics for images.
BRISQUE is a no-reference image quality assessment algorithm that measures
spatial quality by analyzing natural scene statistics (NSS) in the spatial domain.
It does not require a reference image and works by extracting features from
the image and comparing them to a trained model of natural image statistics.

Lower BRISQUE scores indicate higher quality (better images).
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import sys

# Force rerun mode: if True, delete output file and recompute for all images
FORCE_RERUN = True


def check_brisque_dependencies():
    """
    Check for available BRISQUE libraries and return the best option.
    
    Returns:
        str: Name of available library ('piq', 'image_quality', 'imquality', 'pybrisque', 'opencv', or None)
    """
    # Try piq first (most reliable and well-maintained)
    try:
        import piq
        if hasattr(piq, 'brisque'):
            return 'piq'
    except ImportError:
        pass
    
    # Try image-quality
    try:
        import image_quality
        return 'image_quality'
    except ImportError:
        pass
    
    # Try imquality (skip for now due to format issues)
    # try:
    #     import imquality.brisque as brisque
    #     return 'imquality'
    # except ImportError:
    #     pass
    
    # Try pybrisque
    try:
        import pybrisque
        return 'pybrisque'
    except ImportError:
        pass
    
    # Try OpenCV quality module
    try:
        import cv2
        # Check if quality module exists and has BRISQUE
        if hasattr(cv2, 'quality'):
            # Check if BRISQUE is available in quality module
            quality_module = cv2.quality
            if (hasattr(quality_module, 'QualityBRISQUE_create') or 
                hasattr(quality_module, 'QualityBRISQUE')):
                return 'opencv'
    except ImportError:
        pass
    
    return None


def compute_brisque_piq(image_path):
    """
    Compute BRISQUE score using piq library.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: Dictionary with 'score' and optionally 'features'
    """
    try:
        import piq
        import torch
        
        # Load image
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img_array = np.array(img)
        
        # Convert to torch tensor (H, W, C) -> (1, C, H, W)
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        
        # Compute BRISQUE score
        score = piq.brisque(img_tensor, data_range=1.0).item()
        
        # Try to get feature vector if available
        try:
            # piq doesn't directly expose features, but we can compute them
            # For now, return None for features
            return {
                'score': float(score),
                'features': None
            }
        except (AttributeError, TypeError):
            return {
                'score': float(score),
                'features': None
            }
            
    except Exception as e:
        raise RuntimeError(f"Error computing BRISQUE with piq: {e}")


def compute_brisque_image_quality(image_path):
    """
    Compute BRISQUE score using image-quality library.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: Dictionary with 'score' and optionally 'features'
    """
    try:
        import image_quality
        
        # Load image
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img_array = np.array(img)
        
        # Compute BRISQUE score
        score = image_quality.brisque(img_array)
        
        # Try to get feature vector if available
        try:
            features = image_quality.brisque_features(img_array)
            return {
                'score': float(score),
                'features': features.flatten() if features is not None else None
            }
        except (AttributeError, TypeError):
            return {
                'score': float(score),
                'features': None
            }
            
    except Exception as e:
        raise RuntimeError(f"Error computing BRISQUE with image-quality: {e}")


def compute_brisque_imquality(image_path):
    """
    Compute BRISQUE score using imquality library.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: Dictionary with 'score' and optionally 'features'
    """
    try:
        import imquality.brisque as brisque
        
        # Load image
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img_array = np.array(img)
        
        # Compute BRISQUE score
        score = brisque.score(img_array)
        
        # Try to get feature vector if available
        try:
            features = brisque.features(img_array)
            return {
                'score': score,
                'features': features.flatten() if features is not None else None
            }
        except (AttributeError, TypeError):
            return {
                'score': score,
                'features': None
            }
            
    except Exception as e:
        raise RuntimeError(f"Error computing BRISQUE with imquality: {e}")


def compute_brisque_pybrisque(image_path):
    """
    Compute BRISQUE score using pybrisque library.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: Dictionary with 'score' and optionally 'features'
    """
    try:
        import pybrisque
        
        # Load image
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img_array = np.array(img)
        
        # Compute BRISQUE score
        score = pybrisque.score(img_array)
        
        # Try to get feature vector if available
        try:
            features = pybrisque.features(img_array)
            return {
                'score': score,
                'features': features.flatten() if features is not None else None
            }
        except (AttributeError, TypeError):
            return {
                'score': score,
                'features': None
            }
            
    except Exception as e:
        raise RuntimeError(f"Error computing BRISQUE with pybrisque: {e}")


def compute_brisque_opencv(image_path):
    """
    Compute BRISQUE score using OpenCV quality module.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: Dictionary with 'score' and optionally 'features'
    """
    try:
        import cv2
        
        # Load image
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # OpenCV quality module API may vary by version
        # Try different possible APIs
        try:
            # Method 1: QualityBRISQUE_create (OpenCV 4.5+)
            if hasattr(cv2.quality, 'QualityBRISQUE_create'):
                brisque_detector = cv2.quality.QualityBRISQUE_create()
                result = brisque_detector.compute(img)
                score = result[0] if isinstance(result, (list, tuple)) else result
                
                # Try to get features
                features = None
                if hasattr(brisque_detector, 'getFeatures'):
                    try:
                        features = brisque_detector.getFeatures(img)
                        if features is not None:
                            features = np.array(features).flatten()
                    except:
                        pass
                
                return {
                    'score': float(score),
                    'features': features
                }
            # Method 2: Direct quality function (if available)
            elif hasattr(cv2.quality, 'QualityBRISQUE'):
                # Alternative API
                score = cv2.quality.QualityBRISQUE.compute(img)
                return {
                    'score': float(score),
                    'features': None
                }
            else:
                raise AttributeError("BRISQUE not available in cv2.quality module")
                
        except Exception as e:
            raise RuntimeError(f"OpenCV quality API error: {e}")
            
    except Exception as e:
        raise RuntimeError(f"Error computing BRISQUE with OpenCV: {e}")


def compute_brisque(image_path, library=None):
    """
    Compute BRISQUE score for an image using the specified library.
    
    Args:
        image_path: Path to the image file
        library: Name of library to use ('imquality', 'pybrisque', 'opencv')
                 If None, auto-detect available library
        
    Returns:
        dict: Dictionary with 'score' and optionally 'features'
    """
    if library is None:
        library = check_brisque_dependencies()
    
    if library == 'piq':
        return compute_brisque_piq(image_path)
    elif library == 'image_quality':
        return compute_brisque_image_quality(image_path)
    elif library == 'imquality':
        return compute_brisque_imquality(image_path)
    elif library == 'pybrisque':
        return compute_brisque_pybrisque(image_path)
    elif library == 'opencv':
        return compute_brisque_opencv(image_path)
    else:
        raise RuntimeError(
            "No BRISQUE library available. Please install one of:\n"
            "  - piq: pip install piq\n"
            "  - image-quality: pip install image-quality\n"
            "  - imquality: pip install imquality\n"
            "  - pybrisque: pip install pybrisque\n"
            "  - opencv-contrib-python: pip install opencv-contrib-python"
        )


def analyze_images(images_dir='images', output_dir='outputs'):
    """
    Analyze all images in the directory using BRISQUE.
    
    Args:
        images_dir: Directory containing images
        output_dir: Directory to save output CSV
        
    Returns:
        DataFrame with all computed metrics
    """
    # Check for available BRISQUE library
    print("Checking for BRISQUE libraries...")
    library = check_brisque_dependencies()
    
    if library is None:
        print("\nERROR: No BRISQUE library found!")
        print("\nPlease install one of the following:")
        print("  pip install piq")
        print("  pip install image-quality")
        print("  pip install imquality")
        print("  pip install pybrisque")
        print("  pip install opencv-contrib-python")
        print("\nNote: opencv-contrib-python includes the quality module.")
        sys.exit(1)
    
    print(f"Using library: {library}")
    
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
    feature_count = None
    
    # Process each image
    for img_path in image_files:
        print(f"Processing: {img_path.name}")
        
        try:
            # Compute BRISQUE metrics
            metrics = compute_brisque(img_path, library=library)
            
            # Prepare row data
            row = {
                'image_name': img_path.name,
                'brisque_score': metrics['score']
            }
            
            # Add feature vectors if available
            if metrics['features'] is not None:
                features = metrics['features']
                
                # Determine feature count on first image
                if feature_count is None:
                    feature_count = len(features)
                    print(f"  Detected {feature_count} BRISQUE features")
                
                # Add each feature as a column
                for i, feat_val in enumerate(features, start=1):
                    row[f'brisque_f{i}'] = feat_val
            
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
    print("BRISQUE Image Quality Analysis")
    print("=" * 60)
    
    # Create output directory if it doesn't exist
    output_dir = 'outputs/metrics'
    os.makedirs(output_dir, exist_ok=True)
    
    # Handle FORCE_RERUN mode
    output_file = os.path.join(output_dir, 'brisque_metrics.csv')
    if FORCE_RERUN and os.path.exists(output_file):
        print(f"FORCE_RERUN=True: Deleting existing output file {output_file}")
        os.remove(output_file)
    
    # Analyze images
    df = analyze_images(images_dir='images', output_dir=output_dir)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    
    print(f"\nAnalysis complete!")
    print(f"Results saved to: {output_file}")
    print(f"Processed {len(df)} images")
    
    # Show column information
    print(f"\nOutput columns: {len(df.columns)}")
    print("  - image_name: Name of the image file")
    print("  - brisque_score: BRISQUE quality score (lower = better quality)")
    if any(col.startswith('brisque_f') for col in df.columns):
        feature_cols = [col for col in df.columns if col.startswith('brisque_f')]
        print(f"  - brisque_f1 to brisque_f{len(feature_cols)}: BRISQUE feature vectors")


if __name__ == '__main__':
    main()
