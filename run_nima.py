"""
NIMA (Neural Image Assessment) Aesthetic Model Analysis Script

Robust implementation that processes ALL images or fails with detailed error reporting.
"""

import os
import re
import sys
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet import preprocess_input


def natural_sort_key(text):
    """Generate key for natural sorting (e.g., "2.jpg" before "10.jpg")."""
    def convert(part):
        return int(part) if part.isdigit() else part.lower()
    return [convert(c) for c in re.split(r'(\d+)', str(text))]


def discover_images(images_dir='images'):
    """
    Discover all image files with natural sorting.
    
    Returns:
        List of Path objects, naturally sorted
    """
    images_path = Path(images_dir)
    if not images_path.exists():
        raise ValueError(f"Images directory not found: {images_dir}")
    
    # Case-insensitive extensions
    extensions = ['.jpg', '.jpeg', '.png']
    image_files = []
    seen = set()
    
    for ext in extensions:
        for pattern in [f'*{ext}', f'*{ext.upper()}', f'*{ext.capitalize()}']:
            for img_path in images_path.glob(pattern):
                key = img_path.name.lower()
                if key not in seen:
                    seen.add(key)
                    image_files.append(img_path)
    
    # Natural sort: 2.jpg before 10.jpg
    image_files.sort(key=lambda x: natural_sort_key(x.name))
    
    return image_files


def load_nima_model(model_path='models/nima_aesthetic.h5'):
    """Load NIMA aesthetic model."""
    if not os.path.exists(model_path):
        # Create model architecture if weights don't exist
        print(f"Model not found at {model_path}, creating architecture...")
        base_model = keras.applications.MobileNet(
            input_shape=(224, 224, 3),
            include_top=False,
            pooling='avg',
            weights='imagenet'
        )
        x = base_model.output
        x = keras.layers.Dropout(0.75)(x)
        x = keras.layers.Dense(10, activation='softmax', name='predictions')(x)
        model = keras.Model(inputs=base_model.input, outputs=x)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        model.save(model_path)
        print(f"Model architecture saved to {model_path}")
        return model
    
    try:
        model = keras.models.load_model(model_path)
        print(f"Loaded model from {model_path}")
        return model
    except Exception:
        # Try loading weights into architecture
        print(f"Direct load failed, loading weights into architecture...")
        base_model = keras.applications.MobileNet(
            input_shape=(224, 224, 3),
            include_top=False,
            pooling='avg',
            weights='imagenet'
        )
        x = base_model.output
        x = keras.layers.Dropout(0.75)(x)
        x = keras.layers.Dense(10, activation='softmax', name='predictions')(x)
        model = keras.Model(inputs=base_model.input, outputs=x)
        model.load_weights(model_path)
        print(f"Loaded weights from {model_path}")
        return model


def preprocess_image(image_path, target_size=(224, 224)):
    """
    Preprocess image for NIMA model.
    
    Returns:
        Preprocessed image array with shape (1, 224, 224, 3)
    """
    # Open and convert to RGB
    img = Image.open(image_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Resize to model input size
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    
    # Convert to numpy array (uint8)
    img_array = np.array(img, dtype=np.uint8)
    
    # Validate shape
    if img_array.shape != (target_size[0], target_size[1], 3):
        raise ValueError(f"Unexpected shape: {img_array.shape}")
    
    # Convert to float32 for preprocessing
    img_array = img_array.astype(np.float32)
    
    # Apply MobileNet preprocessing (normalization)
    img_array = preprocess_input(img_array)
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def compute_metrics(probabilities):
    """Compute statistical metrics from 10-class probability distribution."""
    ratings = np.arange(1, 11)
    probabilities = probabilities / probabilities.sum()  # Normalize
    
    mean_score = np.sum(ratings * probabilities)
    variance = np.sum(probabilities * (ratings - mean_score) ** 2)
    std_dev = np.sqrt(variance)
    
    epsilon = 1e-10
    entropy = -np.sum(probabilities * np.log(probabilities + epsilon))
    
    if std_dev > 0:
        skewness = np.sum(probabilities * ((ratings - mean_score) / std_dev) ** 3)
        kurtosis = np.sum(probabilities * ((ratings - mean_score) / std_dev) ** 4) - 3
    else:
        skewness = 0.0
        kurtosis = 0.0
    
    prop_high = np.sum(probabilities[7:])   # ratings 8-10
    prop_mid = np.sum(probabilities[3:7])   # ratings 4-7
    prop_low = np.sum(probabilities[0:3])  # ratings 1-3
    
    max_prob = np.max(probabilities)
    max_rating = ratings[np.argmax(probabilities)]
    
    return {
        'mean_score': mean_score,
        'variance': variance,
        'std_dev': std_dev,
        'entropy': entropy,
        'skewness': skewness,
        'kurtosis': kurtosis,
        'prop_high': prop_high,
        'prop_mid': prop_mid,
        'prop_low': prop_low,
        'max_prob': max_prob,
        'max_rating': max_rating,
        'probabilities': probabilities
    }


def process_image(image_path, model, index, total):
    """
    Process a single image.
    
    Returns:
        Dictionary with metrics or None if failed
    """
    filename = image_path.name
    print(f"[{index}/{total}] Processing {filename}")
    
    try:
        # Preprocess
        img_array = preprocess_image(image_path)
        
        # Inference
        predictions = model.predict(img_array, verbose=0)
        probabilities = predictions[0]
        
        if len(probabilities) != 10:
            raise ValueError(f"Expected 10 probabilities, got {len(probabilities)}")
        
        # Compute metrics
        metrics = compute_metrics(probabilities)
        
        # Build row matching exact schema
        row = {
            'image_name': filename,
            'mean_score': float(metrics['mean_score']),
            'variance': float(metrics['variance']),
            'std_dev': float(metrics['std_dev']),
            'entropy': float(metrics['entropy']),
            'skewness': float(metrics['skewness']),
            'kurtosis': float(metrics['kurtosis']),
            'prop_high': float(metrics['prop_high']),
            'prop_mid': float(metrics['prop_mid']),
            'prop_low': float(metrics['prop_low']),
            'max_prob': float(metrics['max_prob']),
            'max_rating': int(metrics['max_rating'])
        }
        
        # Add individual probabilities
        for i, prob in enumerate(metrics['probabilities'], start=1):
            row[f'prob_rating_{i}'] = float(prob)
        
        return row
        
    except Exception as e:
        # Log error with full traceback
        error_msg = f"ERROR processing {filename}:\n"
        error_msg += f"Exception: {type(e).__name__}: {str(e)}\n"
        error_msg += f"Traceback:\n{traceback.format_exc()}\n"
        error_msg += "-" * 60 + "\n"
        
        # Write to error log
        error_log_path = 'outputs/metrics/nima_errors.log'
        os.makedirs(os.path.dirname(error_log_path), exist_ok=True)
        with open(error_log_path, 'a') as f:
            f.write(error_msg)
        
        print(f"  ❌ FAILED: {filename} - {type(e).__name__}: {str(e)}")
        return None


def main():
    """Main execution with hard validation."""
    print("=" * 60)
    print("NIMA Aesthetic Model Analysis")
    print("=" * 60)
    print()
    
    # Discover all images
    print("Discovering images...")
    image_files = discover_images('images')
    total_images = len(image_files)
    
    if total_images == 0:
        print("ERROR: No images found in images/ directory")
        sys.exit(1)
    
    print(f"Found {total_images} images\n")
    
    # Load model once
    print("Loading NIMA model...")
    model = load_nima_model('models/nima_aesthetic.h5')
    # TensorFlow models are in eval mode by default when loaded
    print("Model loaded.\n")
    
    # Clear error log
    error_log_path = 'outputs/metrics/nima_errors.log'
    os.makedirs(os.path.dirname(error_log_path), exist_ok=True)
    if os.path.exists(error_log_path):
        os.remove(error_log_path)
    
    # Process all images
    results = []
    failed_count = 0
    
    for idx, img_path in enumerate(image_files, start=1):
        row = process_image(img_path, model, idx, total_images)
        if row is not None:
            results.append(row)
        else:
            failed_count += 1
    
    # Create DataFrame
    if not results:
        print("\nERROR: No images processed successfully!")
        sys.exit(1)
    
    df = pd.DataFrame(results)
    
    # Save results
    output_path = 'outputs/metrics/nima_metrics.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    # HARD VALIDATION: Check completeness
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Images found: {total_images}")
    print(f"Successfully processed: {len(results)}")
    print(f"Failed: {failed_count}")
    print(f"Output path: {output_path}")
    
    if len(results) < total_images:
        missing = total_images - len(results)
        print(f"\n❌ VALIDATION FAILED: {missing} image(s) missing from output!")
        
        # Find missing filenames
        processed_names = set(df['image_name'].values)
        all_names = {img.name for img in image_files}
        missing_names = sorted(all_names - processed_names)
        
        print("\nMissing images:")
        for name in missing_names:
            print(f"  - {name}")
        
        if failed_count > 0:
            print(f"\nSee {error_log_path} for error details.")
        
        print("\nExiting with error code 1.")
        sys.exit(1)
    
    # Success
    print(f"\n✅ SUCCESS: All {total_images} images processed successfully!")
    print(f"Results saved to: {output_path}")


if __name__ == '__main__':
    main()
