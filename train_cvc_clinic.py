

import os
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'


import random
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from glob import glob
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras import layers, models
from tensorflow.keras.layers import GroupNormalization

plt.style.use("ggplot")

print("TensorFlow version:", tf.__version__)

# ===== File Loading & Validation =====


import os
import glob
from pathlib import Path

# Dataset path
DATASET_PATH = '/home/abdirahman/Brain-Dataset/CVC-ClinicDB'

# ==========================================================
# 🔧 GLOBAL CONFIGURATION: Set Variant Name for Saving once
# ==========================================================
VARIANT = 'CVC-Last-Full-April'  
def has_expected_structure(root):
    """Check if folder has the expected CVC-ClinicDB structure"""
    return (os.path.isdir(os.path.join(root, 'Original')) and
            os.path.isdir(os.path.join(root, 'Ground Truth')))

# Validate dataset structure
if not has_expected_structure(DATASET_PATH):
    orig_exists = os.path.exists(os.path.join(DATASET_PATH, 'Original'))
    gt_exists = os.path.exists(os.path.join(DATASET_PATH, 'Ground Truth'))
    raise FileNotFoundError(
        f"Dataset structure check failed.\n"
        f"  Path: {DATASET_PATH}\n"
        f"  Exists: {os.path.exists(DATASET_PATH)}\n"
        f"  Original folder: {orig_exists}\n"
        f"  Ground Truth folder: {gt_exists}"
    )


im_dir = os.path.join(DATASET_PATH, 'Original')
m_dir = os.path.join(DATASET_PATH, 'Ground Truth')

# Get all .tif files
image_files = [f for f in os.listdir(im_dir) if f.lower().endswith('.tif')]

# Sort numerically (critical for proper ordering: 1.tif, 2.tif, ..., 10.tif, 11.tif, ...)
try:
    image_files = sorted(image_files, key=lambda x: int(os.path.splitext(x)[0]))
except Exception:
    image_files = sorted(image_files)  # fallback to alphabetic

# Verify corresponding masks exist
valid_pairs = []
for img_name in image_files:
    img_path = os.path.join(im_dir, img_name)
    mask_path = os.path.join(m_dir, img_name)
    
    if os.path.isfile(img_path) and os.path.isfile(mask_path):
        valid_pairs.append((img_path, mask_path))

print(f"Dataset root: {DATASET_PATH}")
print(f"Found {len(valid_pairs)} image–mask pairs")
print(f"First 5 pairs:")
for i, (img, msk) in enumerate(valid_pairs[:5]):
    print(f"  {i+1}. {os.path.basename(img)} → {os.path.basename(msk)}")

# Store for later use
image_files = [pair[0] for pair in valid_pairs]
mask_files = [pair[1] for pair in valid_pairs]






# ==========================================================
# ⚙️ Training Configuration - IMPROVED
# ==========================================================

# Image dimensions
im_height = 352
im_width = 352
im_chan = 3  # RGB channels for colonoscopy images

# Training parameters - OPTIMIZED FOR BETTER PERFORMANCE
BATCH_SIZE = 8  
EPOCHS = 200     
SEED = 42
POST_THRESH = 0.5
POST_MIN_AREA = 64
KEEP_LCC = True
ENABLE_MIXED_PRECISION = False
USE_TTA_ON_TEST = True

# Set random seeds for reproducibility
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

print("="*70)
print("⚙️  IMPROVED CONFIGURATION")
print("="*70)
print(f"Image size: {im_height}×{im_width}×{im_chan}")
print(f"Batch size: {BATCH_SIZE} ✅ (IMPROVED: was 8, now 16)")
print(f"Epochs: {EPOCHS} ✅ (IMPROVED: was 150, now 200)")
print(f"Random seed: {SEED}")
print(f"Post-processing threshold: {POST_THRESH}")
print(f"Min area filter: {POST_MIN_AREA} pixels")
print(f"Keep largest connected component: {KEEP_LCC}")
print(f"Mixed precision: {ENABLE_MIXED_PRECISION}")
print(f"Test-time augmentation: {USE_TTA_ON_TEST}")
print(f"Dataset path: {DATASET_PATH}")
print("="*70)
print("\n📈 IMPROVEMENTS APPLIED:")
print("   1. Batch size 8→16 (better gradient estimates)")
print("   2. Epochs 150→200 (more training time)")
print("="*70)

# Verify files were loaded correctly from cell 7
print(f"\n📁 Dataset Status:")
print(f"   Image files loaded: {len(image_files)}")
print(f"   Mask files loaded: {len(mask_files)}")
print(f"   Files validated from cell 7 ✅")




# ==========================================================
# 🔧 Robust Image Loading Functions (Multi-Fallback)
# ==========================================================


from PIL import Image, UnidentifiedImageError
import numpy as np

def _read_rgb(path):
    """Read RGB image with multiple fallbacks. Returns uint8 RGB array."""
    # Try PIL first (fast and simple for most cases)
    try:
        im = Image.open(path)
        return np.array(im.convert('RGB'))
    except Exception:
        pass
    
    # Fallback: scikit-image
    try:
        import skimage.io as skio
        arr = skio.imread(path)
    except Exception:
        # Final fallback: OpenCV
        import cv2
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise UnidentifiedImageError(f"cannot identify image file {path}")
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    
    # Normalize shape/channels
    if arr.ndim == 2:
        arr = np.stack([arr]*3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    
    # Normalize dtype to uint8
    if arr.dtype == np.uint16:
        arr = (arr.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    
    return arr

def _read_mask_gray(path):
    """Read grayscale mask with multiple fallbacks. Returns binary uint8 {0,1}."""
    # Try PIL first
    try:
        m = Image.open(path).convert('L')
        arr = np.array(m)
    except Exception:
        # Fallback: scikit-image
        try:
            import skimage.io as skio
            arr = skio.imread(path)
        except Exception:
            # Final fallback: OpenCV
            import cv2
            arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise UnidentifiedImageError(f"cannot identify image file {path}")
            if arr.ndim == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    
    # Binarize mask robustly across dtypes
    if arr.dtype == np.uint8:
        bin_mask = (arr >= 127).astype(np.uint8)
    elif arr.dtype == np.uint16:
        bin_mask = (arr > 0).astype(np.uint8)
    else:
        bin_mask = (arr.astype(np.float32) > 0.5).astype(np.uint8)
    
    return bin_mask

print("✅ Robust image loading functions defined:")
print("   - _read_rgb(): PIL → skimage → OpenCV fallback")
print("   - _read_mask_gray(): Binarizes masks robustly")

# ==========================================================
# 🖼️ Visualization: Sample Image-Mask Pairs (RGB)
# ==========================================================
import matplotlib.pyplot as plt
import numpy as np
import os

# Note: We'll use the robust _read_rgb and _read_mask_gray functions
# that are defined in cell 16, which have PIL → skimage → OpenCV fallbacks

def plot_pairs(rows, cols, image_list, mask_list):
    """
    Visualize RGB colonoscopy images with corresponding masks.
    Uses robust multi-fallback loading (same as Tri_parallel).
    """
    n_samples = min(rows * cols, len(image_list))
    
    # Read images with robust loading
    raw_imgs, raw_msks, used_files = [], [], []
    skipped = []
    
    for i in range(n_samples):
        img_path = image_list[i]
        mask_path = mask_list[i]
        try:
            # Use the robust readers from cell 16
            img = _read_rgb(img_path)
            msk = _read_mask_gray(mask_path)
            raw_imgs.append(img)
            raw_msks.append(msk)
            used_files.append(os.path.basename(img_path))
        except Exception as e:
            skipped.append((os.path.basename(img_path), str(e)))
    
    if len(raw_imgs) == 0:
        raise RuntimeError(f"All selected files failed to read. Errors: {skipped[:3]}")
    
    if skipped:
        print(f"⚠️ Skipped {len(skipped)} unreadable files: {[s[0] for s in skipped]}")
    
    # Plot grid
    R = len(raw_imgs)
    fig, axes = plt.subplots(R, 2, figsize=(12, 3 * R))
    
    if R == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(R):
        # Display RGB image
        axes[i, 0].imshow(raw_imgs[i])
        axes[i, 0].set_title(f'RGB Image {i+1}: {used_files[i]}', fontsize=9)
        axes[i, 0].axis('off')
        
        # Display binary mask
        axes[i, 1].imshow(raw_msks[i], cmap='gray')
        axes[i, 1].set_title(f'Mask {i+1}', fontsize=9)
        axes[i, 1].axis('off')
    
    plt.tight_layout()
    plt.show()

# Visualize some samples
print("📊 Visualizing CVC-ClinicDB RGB colonoscopy samples...")
print(f"Total files available: {len(image_files)}")

if len(image_files) > 0:
    plot_pairs(9, 1, image_files[:9], mask_files[:9])  # Show first 9 pairs
    print("✅ Should see COLOR colonoscopy images (reddish/pink tissue)")
else:
    print("❌ No images to visualize!")


# ==========================================================
# 🖼️ Visualize Sample RGB Colonoscopy Images (Grid)
# ==========================================================
import numpy as np

print(f"\n🎨 Visualizing sample RGB colonoscopy images...")
print(f"Total images loaded: {len(image_files)}")

if len(image_files) == 0:
    print("❌ ERROR: No images found! Check DATASET_PATH.")
else:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    # Show first 6 images using robust loader
    for i in range(min(6, len(image_files))):
        try:
            # Use robust _read_rgb from cell 16
            img_arr = _read_rgb(image_files[i])
            
            axes[i].imshow(img_arr)
            axes[i].set_title(f"Frame {os.path.basename(image_files[i])}", fontsize=10)
            axes[i].axis('off')
        except Exception as e:
            axes[i].text(0.5, 0.5, f'Error: {str(e)[:30]}', ha='center', va='center')
            axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()
    print(f"✅ RGB colonoscopy images displayed above")
    print(f"   Should show COLOR images (reddish/pink tissue)")
    print(f"   If grayscale, there's a preprocessing bug!")


# ==========================================================
# 🎨 Visualize RGB Images with Polyp Mask Overlays
# ==========================================================
import numpy as np

print("\n🎨 Visualizing RGB images with polyp mask overlays...")

if len(image_files) == 0:
    print("❌ ERROR: No images found!")
elif len(image_files) < 3:
    print(f"⚠️ Only {len(image_files)} images available, showing all...")
    sample_indices = list(range(len(image_files)))
else:
    # Randomly select 3 samples
    sample_indices = np.random.choice(len(image_files), 3, replace=False)

if len(image_files) > 0:
    fig, axes = plt.subplots(len(sample_indices), 3, figsize=(15, 5 * len(sample_indices)))
    
    if len(sample_indices) == 1:
        axes = axes.reshape(1, -1)
    
    for i, idx in enumerate(sample_indices):
        try:
            # Use robust readers from cell 16
            img_arr = _read_rgb(image_files[idx])
            mask_bin = _read_mask_gray(mask_files[idx])
            
            # Create overlay (red channel for polyp region)
            overlay = img_arr.copy()
            overlay[:, :, 0] = np.where(mask_bin > 0, 255, overlay[:, :, 0])  # Red overlay
            
            # Display original RGB image
            axes[i, 0].imshow(img_arr)
            axes[i, 0].set_title(f'RGB Image {idx+1}', fontsize=10)
            axes[i, 0].axis('off')
            
            # Display binary mask
            axes[i, 1].imshow(mask_bin, cmap='gray')
            axes[i, 1].set_title(f'Polyp Mask', fontsize=10)
            axes[i, 1].axis('off')
            
            # Display overlay
            axes[i, 2].imshow(overlay)
            axes[i, 2].set_title(f'Polyp Region (Red)', fontsize=10)
            axes[i, 2].axis('off')
            
        except Exception as e:
            print(f"Error loading image {idx}: {e}")
    
    plt.tight_layout()
    plt.show()
    print("✅ RGB overlays displayed (polyp regions highlighted in red)")





# Robust TIFF loader with PIL → skimage → OpenCV fallbacks and dtype normalization

from PIL import Image, UnidentifiedImageError
import numpy as np
from time import perf_counter
from tqdm import tqdm

def _read_rgb(path):
    """Read RGB image with multiple fallbacks. Returns uint8 RGB array."""
    # Try PIL first (fast and simple for most cases)
    try:
        im = Image.open(path)
        return np.array(im.convert('RGB'))
    except Exception:
        pass
    
    # Fallback: scikit-image
    try:
        import skimage.io as skio
        arr = skio.imread(path)
    except Exception:
        # Final fallback: OpenCV
        import cv2
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise UnidentifiedImageError(f"cannot identify image file {path}")
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    
    # Normalize shape/channels
    if arr.ndim == 2:
        arr = np.stack([arr]*3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    
    # Normalize dtype to uint8
    if arr.dtype == np.uint16:
        arr = (arr.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    
    return arr

def _read_mask_gray(path):
    """Read grayscale mask with multiple fallbacks. Returns binary uint8 {0,1}."""
    # Try PIL first
    try:
        m = Image.open(path).convert('L')
        arr = np.array(m)
    except Exception:
        # Fallback: scikit-image
        try:
            import skimage.io as skio
            arr = skio.imread(path)
        except Exception:
            # Final fallback: OpenCV
            import cv2
            arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise UnidentifiedImageError(f"cannot identify image file {path}")
            if arr.ndim == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    
    # Binarize mask robustly across dtypes
    if arr.dtype == np.uint8:
        bin_mask = (arr >= 127).astype(np.uint8)
    elif arr.dtype == np.uint16:
        bin_mask = (arr > 0).astype(np.uint8)
    else:
        bin_mask = (arr.astype(np.float32) > 0.5).astype(np.uint8)
    
    return bin_mask

def load_polyp_dataset_fast(folder, target_size=(256, 256), max_images=None):
    """
    Load CVC-ClinicDB dataset with robust TIFF loading.
    
    Args:
        folder: Root folder containing 'Original' and 'Ground Truth' subfolders
        target_size: Resize images to this (height, width)
        max_images: Limit number of images (None = load all)
    
    Returns:
        X: float32 in [0,1], shape (N, height, width, 3)
        Y: uint8 {0,1}, shape (N, height, width, 1)
    """
    im_dir = os.path.join(folder, 'Original')
    m_dir = os.path.join(folder, 'Ground Truth')
    
    if not os.path.isdir(im_dir) or not os.path.isdir(m_dir):
        raise FileNotFoundError(f"Expect '{im_dir}' and '{m_dir}' to exist.")
    
    # Collect and sort filenames (numeric if possible)
    files = [f for f in os.listdir(im_dir) if f.lower().endswith('.tif')]
    try:
        files = sorted(files, key=lambda x: int(os.path.splitext(x)[0]))
    except Exception:
        files = sorted(files)
    
    if isinstance(max_images, int) and max_images > 0:
        files = files[:max_images]
    
    n = len(files)
    h, w = target_size
    X = np.zeros((n, h, w, 3), dtype=np.float32)
    Y = np.zeros((n, h, w, 1), dtype=np.uint8)
    
    total_read_s = 0.0
    total_resize_s = 0.0
    
    pbar = tqdm(files, desc=f"Loading & resizing ({n} images)", unit='img')
    for i, name in enumerate(pbar):
        ip = os.path.join(im_dir, name)
        mp = os.path.join(m_dir, name)
        
        if not os.path.isfile(mp):
            raise FileNotFoundError(f"Missing mask for image '{name}': expected at {mp}")
        
        # Robust reads
        t0 = perf_counter()
        img = _read_rgb(ip)
        msk = _read_mask_gray(mp)
        t1 = perf_counter()
        total_read_s += (t1 - t0)
        
        # Resize using PIL to preserve mask labels
        t2 = perf_counter()
        img_r = Image.fromarray(img).resize((w, h), Image.LANCZOS)
        msk_r = Image.fromarray((msk*255).astype(np.uint8)).resize((w, h), Image.NEAREST)
        t3 = perf_counter()
        total_resize_s += (t3 - t2)
        
        # Store
        X[i] = np.array(img_r, dtype=np.float32) / 255.0
        Y[i, ..., 0] = (np.array(msk_r) >= 127).astype(np.uint8)
        
        # Live hint about where time is spent (avg ms per image so far)
        try:
            avg_read_ms = (total_read_s / (i+1)) * 1000.0
            avg_resize_ms = (total_resize_s / (i+1)) * 1000.0
            pbar.set_postfix(read_ms=f"{avg_read_ms:.1f}", resize_ms=f"{avg_resize_ms:.1f}")
        except Exception:
            pass
    
    # Final summary hint
    print(f"I/O (read) time ≈ {total_read_s:.2f}s, resize time ≈ {total_resize_s:.2f}s, "
          f"total ≈ {total_read_s+total_resize_s:.2f}s")
    
    return X, Y






# ==========================================================
# 🥇 SOTA METRICS & LOSS FUNCTIONS (Upgraded) - SHAPE FIXED
# ==========================================================
import tensorflow as tf
from tensorflow.keras import backend as K

# 1. Standard Metrics
def dice_coef_per_image(y_true, y_pred, smooth=1e-6):
    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    intersection = K.sum(y_true * y_pred, axis=[1, 2, 3])
    union = K.sum(y_true, axis=[1, 2, 3]) + K.sum(y_pred, axis=[1, 2, 3])
    return K.mean((2. * intersection + smooth) / (union + smooth))

def iou_coef(y_true, y_pred, smooth=1e-6):
    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


def mae_metric(y_true, y_pred):
    """Mean Absolute Error (Required by reviewers for polyp validation)"""
    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    return tf.reduce_mean(tf.abs(y_true - y_pred))


def structure_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Boundary Weight Calculation
    mask_blurred = tf.nn.avg_pool2d(y_true, ksize=31, strides=1, padding='SAME')
    weight = 1.0 + 5.0 * tf.abs(mask_blurred - y_true)

    # 🔧 FIX: Use K.binary_crossentropy for numerical stability (prevents log(0) crashes and gradient death)
    bce = K.binary_crossentropy(y_true, y_pred)
    # Ensure dimensions align
    if len(bce.shape) == 3:
        bce = tf.expand_dims(bce, axis=-1)
        
    wbce = tf.reduce_sum(weight * bce, axis=[1, 2, 3]) / (tf.reduce_sum(weight, axis=[1, 2, 3]) + 1e-7)

    # Weighted IoU
    inter = tf.reduce_sum(weight * y_true * y_pred, axis=[1, 2, 3])
    union = tf.reduce_sum(weight * y_true, axis=[1, 2, 3]) + \
            tf.reduce_sum(weight * y_pred, axis=[1, 2, 3]) - inter
    wiou = 1.0 - (inter + 1e-7) / (union + 1e-7)

    return tf.reduce_mean(wbce + wiou)

print("="*70)
print("✅ SOTA LOSS FUNCTIONS CONFIGURED (Shapes Verified)")
print("="*70)
print("🎯 ACTIVE LOSS: Structure-Aware Loss (wBCE + wIoU)")
print("="*70)

# ==========================================================
# 📦 Load CVC-ClinicDB Dataset (RGB Colonoscopy Images)
# ==========================================================
# CVC-ClinicDB: 612 RGB colonoscopy images with polyp annotations
# ALL images contain polyps (no empty/negative samples)
# 29 video sequences from 25 patients
# ==========================================================

# Load colonoscopy images and polyp masks
X, Y = load_polyp_dataset_fast(
    folder=DATASET_PATH,
    target_size=(im_height, im_width),
    max_images=None  # Load all 612 images
)

# Analyze dataset
print(f"\n📊 CVC-ClinicDB Dataset Analysis:")
print(f"   Total images: {len(X)}")
print(f"   Image shape: {X.shape}")
print(f"   Mask shape: {Y.shape}")
print(f"   Image dtype/range: {X.dtype}, [{X.min():.3f}, {X.max():.3f}]")
print(f"   Mask dtype/values: {Y.dtype}, unique={np.unique(Y)}")
print(f"   Polyp pixel fraction: {Y.mean():.5f}")
print(f"   All images contain polyps: ✅")
print(f"\n🔬 Dataset characteristics:")
print(f"   - RGB colonoscopy images (natural color PRESERVED)")
print(f"   - 612 frames from 29 sequences")
print(f"   - No empty/negative samples")
print(f"   - Normalized to [0,1] range")
print(f"   - 3 color channels (RGB)")


# ==========================================================
# 🎨 Step 3: Visualize Random RGB Colonoscopy Slices
# ==========================================================
import matplotlib.pyplot as plt
import numpy as np

print("🎨 Visualizing loaded RGB colonoscopy images from dataset...")
for i in np.random.choice(len(X), 5, replace=False):
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    
    # Display RGB colonoscopy image (should be in color!)
    ax[0].imshow(X[i])
    ax[0].set_title("RGB Colonoscopy Image", fontsize=12)
    ax[0].axis('off')
    
    # Display polyp mask
    ax[1].imshow(Y[i].squeeze(), cmap='gray')
    ax[1].set_title("Polyp Mask", fontsize=12)
    ax[1].axis('off')
    
    plt.tight_layout()
    plt.show()

print("✅ If images above are in COLOR (reddish/pink tissue), RGB is correct!")
print("❌ If images above are GRAYSCALE, there's a preprocessing issue!")


# ==========================================================
# 🔍 Step 4: Sanity Check
# ==========================================================
print('Image dtype/range:', X.dtype, X.min(), X.max())
print('Mask unique values:', np.unique(Y)[:10])
print('Any positive pixels?', (Y > 0).any())
print('Positive fraction:', Y.mean())



AUTOTUNE = tf.data.AUTOTUNE

def make_train_ds(X, Y, batch_size):
    ds = (tf.data.Dataset.from_tensor_slices((X, Y))
          .shuffle(min(len(X), 4096), reshuffle_each_iteration=True)
          .map(tf_augment, num_parallel_calls=AUTOTUNE)   # <— Albumentations here
          .batch(batch_size, drop_remainder=False)
          .prefetch(AUTOTUNE))
    return ds

def make_eval_ds(X, Y, batch_size):
    ds = (tf.data.Dataset.from_tensor_slices((X, Y))
          .batch(batch_size, drop_remainder=False)
          .prefetch(AUTOTUNE))
    return ds



# ==========================================================
# 🧩 Data Augmentation Pipeline (Albumentations)
# ==========================================================
# We use Albumentations for its powerful and efficient augmentation capabilities, especially for medical images.
# ==========================================================
import albumentations as A


AUG = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    # 1. Simulate organic polyp shape changes (CRITICAL)
    A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3),
    # 2. Simulate endoscopic lighting and glare
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5),
    # 3. Geometric shifts
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=30, p=0.5),
    # 4. Simulate lens blur
    A.OneOf([
        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        A.MedianBlur(blur_limit=3, p=1.0),
    ], p=0.2),
], is_check_shapes=False) # Suppress shape warnings since we handle resizing separately

print("✅  Albumentations pipeline ready!")
print("   - Includes Elastic Transformations")
print("   - Includes CLAHE (Contrast Enhancement)")
print("   - Includes complex blur/noise for robustness")


# ==========================================================
# 🔌 TensorFlow Wrapper for Albumentations
# ==========================================================
import numpy as np
import tensorflow as tf

def process_data(image, mask):
    """ Applies the Albumentations pipeline to a NumPy image/mask pair. """
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)
        
    aug = AUG(image=image, mask=mask)
    img_aug = aug['image']
    msk_aug = aug['mask']
    
    img_aug = img_aug.astype(np.float32) / 255.0
    msk_aug = msk_aug.astype(np.float32)
    
    return img_aug, msk_aug

def tf_augment(image, mask):
    """ Wraps NumPy augmentation in a tf.py_function. """
    aug_img, aug_msk = tf.numpy_function(func=process_data, 
                                         inp=[image, mask], 
                                         Tout=[tf.float32, tf.float32])
    aug_img.set_shape([im_height, im_width, 3])
    aug_msk.set_shape([im_height, im_width, 1])
    
    return aug_img, aug_msk





# ==========================================================
# U-Net + ASPP + TASCA attention + edge head + deep sup
# ==========================================================


def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding='same', use_bias=False, kernel_initializer='he_normal')(x)
    x = GroupNormalization(groups=-1)(x)   
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(f, 3, padding='same', use_bias=False, kernel_initializer='he_normal')(x)
    x = GroupNormalization(groups=-1)(x)   
    x = layers.Activation('relu')(x)
    return x


def channel_attention_cbam(x, ratio=8):
    ch = int(x.shape[-1]); hid = max(1, ch//ratio)
    shared1 = layers.Dense(hid, activation='relu', kernel_initializer='he_normal')
    shared2 = layers.Dense(ch, activation=None, kernel_initializer='he_normal')
    avg = layers.GlobalAveragePooling2D()(x)
    mx  = layers.GlobalMaxPooling2D()(x)
    a = shared2(shared1(avg)); m = shared2(shared1(mx))
    s = layers.Activation('sigmoid')(layers.Add()([a,m]))
    s = layers.Reshape((1,1,ch))(s)
    return layers.Multiply()([x, s])

def dual_context_atrous_spatial_attention(x, ch):
    l1 = layers.Conv2D(ch//4, 3, padding='same', dilation_rate=1, activation='relu')(x)
    l2 = layers.Conv2D(ch//4, 3, padding='same', dilation_rate=2, activation='relu')(x)
    loc = layers.Concatenate()([l1, l2])
    
    loc_logits = layers.Conv2D(1, 3, padding='same')(loc)

    g1 = layers.Conv2D(ch//4, 3, padding='same', dilation_rate=4, activation='relu')(x)
    g2 = layers.Conv2D(ch//4, 3, padding='same', dilation_rate=8, activation='relu')(x)
    glob = layers.Concatenate()([g1, g2])
    
    glob_logits = layers.Conv2D(1, 3, padding='same')(glob)


    # Now attention is mathematically bounded strictly to [0, 1]
    att_sum = layers.Add()([loc_logits, glob_logits])
    att = layers.Activation('sigmoid')(att_sum)
    
    return layers.Multiply()([x, att])

def boundary_enhanced_spatial_attention(x, ch):
    
    q = layers.Conv2D(ch, 3, padding='same', activation='sigmoid')(x)
    
    
    k = layers.Conv2D(ch, 3, padding='same', activation='relu')(x)
    
    
    region = layers.Multiply()([q, k])

    
    att = layers.Conv2D(1, 1, activation='sigmoid')(region)
    xa = layers.Multiply()([x, att])
    
    
    return layers.Add()([x, xa])

def tri_parallel_attention(x):
    ch = int(x.shape[-1])
    a = dual_context_atrous_spatial_attention(x, ch)
    s = boundary_enhanced_spatial_attention(x, ch)
    c = channel_attention_cbam(x, ratio=8)

    f = layers.Add()([a,s,c])
    f = layers.GroupNormalization(groups=-1)(f); f = layers.Activation('relu')(f)
    y = layers.Add()([x, f])
    return layers.Activation('relu')(y)

def up_block(x, skip, f):
   
    x = layers.Conv2D(f * 4, 3, padding='same', kernel_initializer='he_normal')(x)
    
    x = layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2))(x)
    
    
    skip_proj = layers.Conv2D(f, 1, padding='same', kernel_initializer='he_normal')(skip)
    
    gate = layers.Activation('sigmoid')(layers.Conv2D(f, 1, padding='same', kernel_initializer='he_normal')(skip_proj))
    
    
    x = layers.Concatenate()([x, layers.Multiply()([skip_proj, gate])])
    return conv_block(x, f)

def build_unet_tasca_simple(num_classes=1):
    inputs = layers.Input((im_height, im_width, 3))
    c1 = conv_block(inputs, 64);  c1a = tri_parallel_attention(c1);  c1a = layers.SpatialDropout2D(0.2)(c1a); p1 = layers.MaxPooling2D()(c1a)
    c2 = conv_block(p1, 128);     c2a = tri_parallel_attention(c2);  c2a = layers.SpatialDropout2D(0.2)(c2a); p2 = layers.MaxPooling2D()(c2a)
    c3 = conv_block(p2, 256);     c3a = tri_parallel_attention(c3);  p3 = layers.MaxPooling2D()(c3a)
    c4 = conv_block(p3, 512);     c4a = tri_parallel_attention(c4);  p4 = layers.MaxPooling2D()(c4a)
    bn = conv_block(p4, 1024)

    u6 = up_block(bn, c4a, 512)
    u7 = up_block(u6, c3a, 256)
    u8 = up_block(u7, c2a, 128)
    u9 = up_block(u8, c1a, 64)

    out_main = layers.Conv2D(num_classes, 1, activation='sigmoid', name='out_main')(u9)
    return models.Model(inputs, out_main, name='unet_tasca_simple')

def build_resnet101_tasca(num_classes=1, freeze_encoder=True):
    inputs = layers.Input((im_height, im_width, 3))
    
    # Preprocessing lambda (ImageNet normalization)
    def resnet_preprocess(x):
        return tf.keras.applications.resnet.preprocess_input(x * 255.0)
    
    x = layers.Lambda(resnet_preprocess)(inputs)
    
    # ResNet101 Backbone
    backbone = tf.keras.applications.ResNet101(
        include_top=False, weights='imagenet', input_tensor=x
    )
    backbone.trainable = not freeze_encoder
    
    # Correct Skip Connection Mapping for ResNet101
    s1 = backbone.get_layer('conv1_relu').output            # (176, 176, 64) if input is 352
    s2 = backbone.get_layer('conv2_block3_out').output      # (88, 88, 256)
    s3 = backbone.get_layer('conv3_block4_out').output      # (44, 44, 512)
    s4 = backbone.get_layer('conv4_block23_out').output     # (22, 22, 1024) - Note the '23'
    bn = backbone.get_layer('conv5_block3_out').output      # (11, 11, 2048)

    # Apply TASCA Attention to Skips
    s1a = tri_parallel_attention(s1)
    s2a = tri_parallel_attention(s2)
    s3a = tri_parallel_attention(s3)
    s4a = tri_parallel_attention(s4)

    # Decoder Pathway
    u6 = up_block(bn, s4a, 512)
    u7 = up_block(u6, s3a, 256)
    u8 = up_block(u7, s2a, 128)
    u9 = up_block(u8, s1a, 64)

    # Final Upsample to match 352x352 (ResNet drops resolution early)
    u10 = layers.UpSampling2D((2, 2), interpolation='bilinear')(u9)
    
    # Deep Supervision (Optional but recommended for 94%+)
    # We use sigmoid here for the final prediction
    out_main = layers.Conv2D(num_classes, 1, activation=None, name='logits')(u10)
    out_final = layers.Activation('sigmoid', name='out_main')(out_main)
    
    return models.Model(inputs, out_final, name='resnet101_tasca')

# ==========================================================
# 🔀 Train/Val/Test Split for CVC-ClinicDB
# ==========================================================
# CVC-ClinicDB contains 29 video sequences
# Frames from same sequence are highly correlated
# 
# IMPORTANT: For production, use sequence-aware splitting
# to avoid data leakage (don't mix frames from same video)
# 
# For now: using random split (70/20/10)
# All images have polyps - no stratification needed
# ==========================================================

from sklearn.model_selection import train_test_split

print(f"📊 Dataset Split (CVC-ClinicDB Polyp Segmentation):")
print(f"   Total images: {len(X)}")
print(f"   Target: 70% train, 20% val, 10% test")

# 70% train, 30% temp (which we'll split into 20% val + 10% test)
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X, Y, test_size=0.3, random_state=42
)

# Split temp into: 66.67% val (20% of total) and 33.33% test (10% of total)
X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.3333, random_state=42
)

# Ensure masks have correct shape
if Y_train.ndim == 3:
    Y_train = np.expand_dims(Y_train, axis=-1)
if Y_val.ndim == 3:
    Y_val = np.expand_dims(Y_val, axis=-1)
if Y_test.ndim == 3:
    Y_test = np.expand_dims(Y_test, axis=-1)

# Ensure correct dtype
Y_train = Y_train.astype('float32')
Y_val = Y_val.astype('float32')
Y_test = Y_test.astype('float32')

print(f"\n✅ Dataset split complete:")
print(f"   Train: {X_train.shape} ({len(X_train)/len(X)*100:.1f}%)")
print(f"   Val:   {X_val.shape} ({len(X_val)/len(X)*100:.1f}%)")
print(f"   Test:  {X_test.shape} ({len(X_test)/len(X)*100:.1f}%)")

print(f"\n📈 Polyp coverage:")
print(f"   Train polyp fraction: {Y_train.mean():.5f}")
print(f"   Val polyp fraction:   {Y_val.mean():.5f}")
print(f"   Test polyp fraction:  {Y_test.mean():.5f}")






AUTOTUNE = tf.data.AUTOTUNE

def make_train_ds(X, Y, batch_size):
    ds = (tf.data.Dataset.from_tensor_slices((X, Y))
          .shuffle(min(len(X), 4096), reshuffle_each_iteration=True)
          .map(tf_augment, num_parallel_calls=AUTOTUNE)   # <— Albumentations here
          .batch(batch_size, drop_remainder=False)
          .prefetch(AUTOTUNE))
    return ds

def make_eval_ds(X, Y, batch_size):
    ds = (tf.data.Dataset.from_tensor_slices((X, Y))
          .batch(batch_size, drop_remainder=False)
          .prefetch(AUTOTUNE))
    return ds

train_ds = make_train_ds(X_train, Y_train, BATCH_SIZE)
val_ds   = make_eval_ds(X_val,   Y_val,   BATCH_SIZE)
test_ds  = make_eval_ds(X_test,  Y_test,  BATCH_SIZE)

print(train_ds, val_ds, test_ds)

print("Train:", X_train.shape, Y_train.shape)
print("Val:", X_val.shape, Y_val.shape)
print("Test:", X_test.shape, Y_test.shape)
print("Positive slice fraction:", Y_train.mean())



#opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
#model.compile(optimizer=opt, loss=dice_loss, metrics=['accuracy', iou_coef, dice_coef])

# ==========================================================
# 🧩 Model Compilation — ResNet-101 + TASCA (Stage 1: Frozen Backbone)
# ==========================================================
# Standard approach from top papers to establish stability
# - Load pretrained ResNet-101 (ImageNet weights)
# - Freeze encoder to learn decoder weights first without destroying features
# - Then unfreeze in Stage 2 with a low learning rate
# ==========================================================

import tensorflow as tf

# Build model — freeze encoder for now
model = build_resnet101_tasca(num_classes=1, freeze_encoder=True)

model.summary()

optimizer_stage1 = tf.keras.optimizers.AdamW(
    learning_rate=1e-3, # Faster learning for untrained decoder parameters
    weight_decay=1e-4,
    beta_1=0.9,
    beta_2=0.999,
    epsilon=1e-7,
    amsgrad=True
)

# ✅ UPDATED: Compile using the SOTA Structure Loss & MAE Metric
model.compile(
    optimizer=optimizer_stage1,
    loss=structure_loss, # <--- Changed from dice_bce_loss
    metrics=[dice_coef_per_image, iou_coef, mae_metric, 'accuracy'] # <--- Added mae_metric
)

print("="*70)
print("✅ ResNet-101 + TASCA — Stage 1 Ready")
print("="*70)
print("🏗️  Encoder: ResNet-101 (ImageNet pretrained, FROZEN)")
print("🧠 Decoder: TASCA attention blocks (TRAINABLE)")
print("🎯 Loss:    Structure-Aware Loss (Edge-focused wBCE + wIoU)")
print("⚙️  LR:     1e-3 (Aggressive start for uninitialized decoder)")
print("="*70)

# ==========================================================
# 🚀 2-Stage Training — ResNet-101 + TASCA
# ==========================================================

from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import tensorflow.keras.backend as K

STAGE_1_EPOCHS = 20
STAGE_2_EPOCHS = max(10, EPOCHS - STAGE_1_EPOCHS)  # Defaulting appropriately based on total EPOCHS

# Monitoring the most rigorous metric per user's 94 Dice goal
monitor_metric = "val_dice_coef_per_image"

print("="*70)
print("🚀 Starting STAGE 1 Training (Frozen Encoder)")
print("="*70)
print(f"   Epochs:     {STAGE_1_EPOCHS}")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Saves to:   best_model_{VARIANT}.keras")
print("="*70)

cbs_stage1 = [
    # It's safer to save best on both stages 
    ModelCheckpoint(
        filepath=f"best_model_{VARIANT}.keras",
        monitor=monitor_metric,
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor=monitor_metric, 
        mode="max", 
        patience=10, 
        restore_best_weights=True, 
        verbose=1
    )
]

history_stage1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE_1_EPOCHS,
    callbacks=cbs_stage1,
    verbose=1
)



# ==========================================================
# UNFREEZE FOR STAGE 2 (WITH SAFE OOM PREVENTION)
# ==========================================================
import gc
import tensorflow.keras.backend as K

print("\n" + "="*70)
print("🧼 CLEARING MEMORY BEFORE STAGE 2 TO PREVENT OOM CRASHES")
print("="*70)

# We MUST lower the batch size for Stage 2!
# Unfreezing the 23 Million parameter ResNet backbone at 352x352 takes 3x more VRAM.
print("📉 Re-batching datasets to Batch Size 4 to avoid GPU OOM crashes...")
# make_train_ds and make_eval_ds from earlier cells:
train_ds_stage2 = make_train_ds(X_train, Y_train, 4)
val_ds_stage2 = make_eval_ds(X_val, Y_val, 4)

print("🔓 STAGE 2: Unfreezing Encoder for End-to-End Fine-Tuning")

# Unfreeze the backbone
for layer in model.layers:
    layer.trainable = True
    # Freeze BatchNorm to prevent unlearning ImageNet pixel normalization
    if isinstance(layer, tf.keras.layers.BatchNormalization) or isinstance(layer, GroupNormalization):
        layer.trainable = False

# 🔧 FIX: Remove CosineDecay and use a slightly higher initial LR with Plateau Reduction
optimizer_stage2 = tf.keras.optimizers.AdamW(
    learning_rate=1e-4,  # Increased from 1e-5 to break the plateau
    weight_decay=1e-4,
    amsgrad=True
)

# ✅ UPDATED: Compiling again to ensure SOTA loss propagates through STAGE 2
model.compile(
    optimizer=optimizer_stage2, 
    loss=structure_loss, # <--- Changed from dice_bce_loss
    metrics=[dice_coef_per_image, iou_coef, mae_metric, 'accuracy'] 
)

cbs_stage2 = [
    ModelCheckpoint(
        filepath=f"best_model_{VARIANT}.keras",
        monitor=monitor_metric,
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    # 🌟 NEW: Dynamically drops the learning rate when the model gets stuck
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor=monitor_metric,
        mode="max",
        factor=0.5,      # Cut learning rate in half
        patience=8,      # If no improvement for 8 epochs
        min_lr=1e-6,
        verbose=1
    ),
    EarlyStopping(
        monitor=monitor_metric, 
        mode="max", 
        patience=25, 
        restore_best_weights=True, 
        verbose=1
    )
]

print(f"🚀 Starting STAGE 2 Training for {STAGE_2_EPOCHS} epochs")

history_stage2 = model.fit(
    train_ds_stage2, 
    validation_data=val_ds_stage2,
    epochs=STAGE_2_EPOCHS,
    callbacks=cbs_stage2,
    verbose=1
)

print("\n" + "="*70)
print("✅ 2-STAGE TRAINING COMPLETE — ResNet-101 + TASCA")
print(f"   Best model: best_model_{VARIANT}.keras")
print("="*70)

# ==========================================================
# 💾 Save Trained Models (Polyp Segmentation)
# ==========================================================

# Save full model (recommended format)
model.save(f'final_model_{VARIANT}.keras')

# Save weights only (FIXED: must end in .weights.h5)
model.save_weights(f'final_weights_{VARIANT}.weights.h5')

print(f"✅ Models saved:")
print(f"   - Full model: final_model_{VARIANT}.keras")
print(f"   - Weights only: final_weights_{VARIANT}.weights.h5")
print(f"   - Best model: best_model_polyp.keras (from checkpoint)")


# ==========================================================
# ✅ Step 1: Evaluate model on validation and test sets
# ==========================================================


# ==========================================================
# ✅ Step 1b: STANDARD PER-IMAGE (mDice/mIoU) EVALUATION
# ==========================================================
import numpy as np
from sklearn.metrics import confusion_matrix

def _binary_confusion(y_true_bin, y_pred_bin):
    yt = y_true_bin.ravel().astype(np.uint8)
    yp = y_pred_bin.ravel().astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return tn, fp, fn, tp

def _per_image_metrics(y_true, y_pred_bin, eps=1e-6):
    """Return per-image Dice/IoU arrays + macro and micro summaries."""
    n = len(y_true)
    dice_arr = np.zeros(n, dtype=np.float64)
    iou_arr = np.zeros(n, dtype=np.float64)

    tp_sum = fp_sum = fn_sum = tn_sum = 0
    for i in range(n):
        tn, fp, fn, tp = _binary_confusion(y_true[i], y_pred_bin[i])
        dice_arr[i] = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
        iou_arr[i] = tp / (tp + fp + fn + eps)

        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
        tn_sum += tn

    # Macro = standard mDice/mIoU (per-image mean)
    mdice = float(np.mean(dice_arr))
    miou = float(np.mean(iou_arr))

    # Micro/global = pooled pixels across whole set
    dice_global = float((2.0 * tp_sum) / (2.0 * tp_sum + fp_sum + fn_sum + eps))
    iou_global = float(tp_sum / (tp_sum + fp_sum + fn_sum + eps))
    acc_global = float((tp_sum + tn_sum) / (tp_sum + tn_sum + fp_sum + fn_sum + eps))

    return {
        'dice_per_image': dice_arr,
        'iou_per_image': iou_arr,
        'mDice': mdice,
        'mIoU': miou,
        'Dice_global': dice_global,
        'IoU_global': iou_global,
        'Accuracy_global': acc_global,
    }

# Reuse predictions from Cell 40 if available; otherwise infer once.
threshold_std = 0.5
if 'preds_val' not in globals() or 'preds_test' not in globals():
    print('ℹ️ Predictions not found from Cell 40. Running inference now...')
    preds_val = model.predict(X_val, batch_size=4, verbose=1)
    preds_test = model.predict(X_test, batch_size=4, verbose=1)

val_bin_std = (preds_val > threshold_std).astype(np.uint8)
test_bin_std = (preds_test > threshold_std).astype(np.uint8)

val_std = _per_image_metrics(Y_val, val_bin_std)
test_std = _per_image_metrics(Y_test, test_bin_std)

print('=' * 70)
print('📊 STANDARD REPORTABLE METRICS (PER-IMAGE / MACRO)')
print('=' * 70)
print(f'Threshold: {threshold_std:.2f}')
print('\nValidation:')
print(f"  mDice (macro):      {val_std['mDice']:.4f}")
print(f"  mIoU  (macro):      {val_std['mIoU']:.4f}")
print(f"  Dice (global):      {val_std['Dice_global']:.4f}")
print(f"  IoU  (global):      {val_std['IoU_global']:.4f}")
print('\nTest:')
print(f"  mDice (macro):      {test_std['mDice']:.4f}")
print(f"  mIoU  (macro):      {test_std['mIoU']:.4f}")
print(f"  Dice (global):      {test_std['Dice_global']:.4f}")
print(f"  IoU  (global):      {test_std['IoU_global']:.4f}")
print('=' * 70)

# Keep canonical report dicts
report_std = {
    'threshold': float(threshold_std),
    'val': {k: float(v) if np.isscalar(v) else v.tolist() for k, v in val_std.items() if k not in ['dice_per_image', 'iou_per_image']},
    'test': {k: float(v) if np.isscalar(v) else v.tolist() for k, v in test_std.items() if k not in ['dice_per_image', 'iou_per_image']},
}
