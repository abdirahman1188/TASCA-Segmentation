"""Train and evaluate one ResNet-101 U-Net + TASCA model on CVC-ClinicDB."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
from pathlib import Path

os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = next(
    (parent for parent in (SCRIPT_DIR, *SCRIPT_DIR.parents) if (parent / "CVC-ClinicDB").is_dir()),
    SCRIPT_DIR,
)
parser = argparse.ArgumentParser(description="Train one ResNet-101 + TASCA model on CVC-ClinicDB.")
parser.add_argument("--dataset", type=Path, help="CVC-ClinicDB folder containing Original and Ground Truth.")
parser.add_argument("--seed", type=int, default=42, help="Training seed. The frame split always uses 42.")
parser.add_argument("--pipeline", choices=("tf-data", "epoch-seeded"), default="epoch-seeded",
                    help="Choose the CVC shuffle or the MRI-style epoch and frame seeds.")
parser.add_argument("--output-dir", type=Path, help="New directory for this run's checkpoints and reports.")
args = parser.parse_args()
if not 0 <= args.seed < 2**32:
    parser.error("--seed must be in [0, 2**32).")
SEED = args.seed
SPLIT_SEED = 42
RUN_VARIANT = ("resnet101_gn8_epoch_seeded" if args.pipeline == "epoch-seeded"
               else "resnet101_gn8_trainable_fusion")
RUN_DIR = (args.output_dir or PROJECT_ROOT / "CVC_GN8_results" / "single_runs" / RUN_VARIANT / f"seed_{SEED}").resolve()


import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from tensorflow.keras import layers, models
from tensorflow.keras.layers import GroupNormalization


print("TensorFlow version:", tf.__version__)

# ===== File Loading & Validation =====


import os
from pathlib import Path

# Dataset path
DATASET_PATH = str((args.dataset or PROJECT_ROOT / 'CVC-ClinicDB').expanduser().resolve())

# ==========================================================
# 🔧 GLOBAL CONFIGURATION: Set Variant Name for Saving once
# ==========================================================
VARIANT = 'CVC-ResNet101-TASCA-GN8'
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
# Seed Python, NumPy and TensorFlow (including Keras initializers).
tf.keras.utils.set_random_seed(SEED)

print("="*70)
print("⚙️  IMPROVED CONFIGURATION")
print("="*70)
print(f"Image size: {im_height}×{im_width}×{im_chan}")
print(f"Stage 1 batch size: {BATCH_SIZE}")
print(f"Total epoch budget: {EPOCHS}")
print(f"Training seed: {SEED}, split seed: {SPLIT_SEED}")
print(f"Run directory: {RUN_DIR}")
print(f"Dataset path: {DATASET_PATH}")
print("="*70)

# Preserve the NumPy RNG position from the recorded training run.
if len(image_files) >= 3:
    np.random.choice(len(image_files), 3, replace=False)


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
# Training metrics and structure loss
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


@tf.keras.utils.register_keras_serializable(package="CVC")
def hard_dice_per_frame(y_true, y_pred):
    """One raw Dice value per frame so Keras weights the last batch correctly."""
    truth = tf.cast(y_true > 0.5, tf.float32)
    prediction = tf.cast(y_pred > 0.5, tf.float32)
    axes = (1, 2, 3)
    intersection = tf.reduce_sum(truth * prediction, axis=axes)
    denominator = tf.reduce_sum(truth + prediction, axis=axes)
    return 2.0 * intersection / (denominator + 1e-6)

def iou_coef(y_true, y_pred, smooth=1e-6):
    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


def mae_metric(y_true, y_pred):
    """Mean absolute error over pixels."""
    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    return tf.reduce_mean(tf.abs(y_true - y_pred))


def structure_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Boundary Weight Calculation
    mask_blurred = tf.nn.avg_pool2d(y_true, ksize=31, strides=1, padding='SAME')
    weight = 1.0 + 5.0 * tf.abs(mask_blurred - y_true)

    # Use Keras binary cross-entropy for numerical stability.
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
print("Training metrics and structure loss")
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


# Preserve the second NumPy draw made before training in the recorded run.
np.random.choice(len(X), 5, replace=False)


# ==========================================================
# 🔍 Step 4: Sanity Check
# ==========================================================
print('Image dtype/range:', X.dtype, X.min(), X.max())
print('Mask unique values:', np.unique(Y)[:10])
print('Any positive pixels?', (Y > 0).any())
print('Positive fraction:', Y.mean())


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
], is_check_shapes=False, seed=SEED)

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
# ResNet-101 U-Net with TASCA attention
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
    f = layers.GroupNormalization(groups=8)(f)
    f = layers.Activation('relu')(f)
    y = layers.Add()([x, f])
    return layers.Activation('relu')(y)

def up_block(x, skip, f):
   
    x = layers.Conv2D(f * 4, 3, padding='same', kernel_initializer='he_normal')(x)
    
    x = layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2))(x)
    
    
    skip_proj = layers.Conv2D(f, 1, padding='same', kernel_initializer='he_normal')(skip)
    
    gate = layers.Activation('sigmoid')(layers.Conv2D(f, 1, padding='same', kernel_initializer='he_normal')(skip_proj))
    
    
    x = layers.Concatenate()([x, layers.Multiply()([skip_proj, gate])])
    return conv_block(x, f)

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
    
    # Single binary segmentation output.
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
train_indices, temp_indices = train_test_split(
    np.arange(len(X)), test_size=0.3, random_state=SPLIT_SEED
)

# Split temp into: 66.67% val (20% of total) and 33.33% test (10% of total)
val_indices, test_indices = train_test_split(
    temp_indices, test_size=0.3333, random_state=SPLIT_SEED
)
X_train, Y_train = X[train_indices], Y[train_indices]
X_val, Y_val = X[val_indices], Y[val_indices]
X_test, Y_test = X[test_indices], Y[test_indices]
if len(image_files) != len(X):
    raise ValueError("Loaded frame count does not match the image filenames.")
split_manifest = {
    split: [Path(image_files[i]).name for i in indices]
    for split, indices in (("train", train_indices), ("validation", val_indices), ("test", test_indices))
}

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

_AUGMENTATION_LOCK = threading.Lock()


class EpochSeededTrainingDataset(tf.keras.utils.PyDataset):
    """Use the MRI sample-order and RNG formulas with the CVC arrays and transforms."""

    def __init__(self, images, masks, batch_size, seed, first_epoch):
        super().__init__(workers=1, use_multiprocessing=False, max_queue_size=1)
        self.images, self.masks = images, masks
        self.batch_size, self.seed = batch_size, seed
        self.first_epoch = first_epoch
        self.set_epoch(first_epoch)

    def __len__(self):
        return (len(self.images) + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch):
        generator = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 13579]))
        # Use one snapshot so a batch sees the same epoch as its permutation.
        self.order = (epoch, generator.permutation(len(self.images)))

    def __getitem__(self, batch_index):
        if not 0 <= batch_index < len(self):
            raise IndexError(batch_index)
        epoch, order = self.order
        start = batch_index * self.batch_size
        indices = order[start:start + self.batch_size]
        images, masks = [], []
        with _AUGMENTATION_LOCK:
            for index in indices:
                sample_seed = np.random.SeedSequence([self.seed, epoch, int(index), 24680])
                AUG.set_random_seed(int(sample_seed.generate_state(1, dtype=np.uint64)[0]))
                image, mask = process_data(self.images[index], self.masks[index])
                images.append(image)
                masks.append(mask)
        return np.stack(images), np.stack(masks)


class SetTrainingEpoch(tf.keras.callbacks.Callback):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def on_epoch_begin(self, epoch, logs=None):
        self.dataset.set_epoch(self.dataset.first_epoch + epoch)


def make_train_ds(X, Y, batch_size, first_epoch=0):
    if args.pipeline == "epoch-seeded":
        return EpochSeededTrainingDataset(X, Y, batch_size, SEED, first_epoch)
    ds = (tf.data.Dataset.from_tensor_slices((X, Y))
          .shuffle(min(len(X), 4096), seed=SEED, reshuffle_each_iteration=True)
          # The shared Albumentations RNG must advance in shuffled frame order.
          .map(tf_augment, num_parallel_calls=1)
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

RUN_DIR.mkdir(parents=True, exist_ok=False)
shutil.copyfile(__file__, RUN_DIR / 'training_source.py')
manifest_json = json.dumps(split_manifest, indent=2) + '\n'
(RUN_DIR / 'split_manifest.json').write_text(manifest_json)
BEST_MODEL = RUN_DIR / f'best_model_{VARIANT}.keras'
BEST_RAW_WEIGHTS = RUN_DIR / 'best_raw_macro_dice.weights.h5'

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

# Compile the model for stage 1
model.compile(
    optimizer=optimizer_stage1,
    loss=structure_loss,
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

monitor_metric = "val_dice_coef_per_image"
raw_monitor = "val_raw_macro_dice"

protocol = {
    "dataset": "CVC-ClinicDB",
    "model": "ImageNet ResNet-101 + TASCA",
    "fusion_groups": 8,
    "stage2_normalization": "Fusion GN8 scale and offset trainable. Encoder BatchNorm and decoder GroupNorm frozen.",
    "training_seed": SEED,
    "split_seed": SPLIT_SEED,
    "split_type": "frame-level 70/20/10",
    "split_counts": {split: len(names) for split, names in split_manifest.items()},
    "split_manifest_sha256": hashlib.sha256(manifest_json.encode()).hexdigest(),
    "source_sha256": hashlib.sha256((RUN_DIR / "training_source.py").read_bytes()).hexdigest(),
    "input_shape": [im_height, im_width, im_chan],
    "pipeline": args.pipeline,
    "augmentation": ("Original CVC transforms, augmentation seed derived from training seed, epoch and frame index"
                     if args.pipeline == "epoch-seeded" else
                     "Original CVC transforms, seeded Albumentations with serial map"),
    "training_order": ("Epoch-seeded NumPy permutations continued across both training stages"
                       if args.pipeline == "epoch-seeded" else "Seeded tf.data shuffle every iteration"),
    "tensorflow_op_determinism_requested": False,
    "loss": "structure_loss (weighted BCE + weighted IoU)",
    "checkpoint_monitor": raw_monitor,
    "secondary_checkpoint_monitor": monitor_metric,
    "early_stopping_and_lr_monitor": monitor_metric,
    "evaluation": "Evaluate the checkpoint with the highest validation macro Dice "
                  "using raw masks at probability > 0.5.",
    "stages": [
        {"max_epochs": STAGE_1_EPOCHS, "batch_size": BATCH_SIZE, "initial_lr": 1e-3},
        {"max_epochs": STAGE_2_EPOCHS, "batch_size": 4, "initial_lr": 1e-4},
    ],
    "runtime": {
        "python": sys.version,
        "tensorflow": tf.__version__,
        "albumentations": A.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pillow": Image.__version__,
    },
}
(RUN_DIR / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + '\n')

print("="*70)
print("🚀 Starting STAGE 1 Training (Frozen Encoder)")
print("="*70)
print(f"   Epochs:     {STAGE_1_EPOCHS}")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Saves to:   {BEST_MODEL}")
print("="*70)

cbs_stage1 = [
    tf.keras.callbacks.CSVLogger(RUN_DIR / "stage1_history.csv"),
    # It's safer to save best on both stages 
    ModelCheckpoint(
        filepath=BEST_MODEL,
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
if isinstance(train_ds, EpochSeededTrainingDataset):
    cbs_stage1.insert(0, SetTrainingEpoch(train_ds))

history_stage1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE_1_EPOCHS,
    callbacks=cbs_stage1,
    shuffle=False,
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
train_ds_stage2 = make_train_ds(X_train, Y_train, 4, first_epoch=len(history_stage1.epoch))
val_ds_stage2 = make_eval_ds(X_val, Y_val, 4)

print("🔓 STAGE 2: Unfreezing Encoder for End-to-End Fine-Tuning")

# Keep only the four fusion GroupNorm layers trainable among normalization layers.
# The decoder GroupNorm uses one group per channel, distinct from the GN8 fusion.
for layer in model.layers:
    layer.trainable = True
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
    elif isinstance(layer, GroupNormalization):
        layer.trainable = layer.groups == 8

trainable_fusion_layers = [
    layer.name for layer in model.layers
    if isinstance(layer, GroupNormalization) and layer.trainable
]
print("Stage 2 trainable fusion GroupNorm layers:", ", ".join(trainable_fusion_layers))

# Use the stage-2 learning rate with plateau reduction.
optimizer_stage2 = tf.keras.optimizers.AdamW(
    learning_rate=1e-4,  # Increased from 1e-5 to break the plateau
    weight_decay=1e-4,
    amsgrad=True
)

# Compile the model for stage 2
model.compile(
    optimizer=optimizer_stage2, 
    loss=structure_loss,
    metrics=[dice_coef_per_image, iou_coef, mae_metric, 'accuracy',
             tf.keras.metrics.MeanMetricWrapper(hard_dice_per_frame, name="raw_macro_dice")]
)

cbs_stage2 = [
    tf.keras.callbacks.CSVLogger(RUN_DIR / "stage2_history.csv"),
    ModelCheckpoint(
        filepath=BEST_MODEL,
        monitor=monitor_metric,
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    ModelCheckpoint(
        filepath=BEST_RAW_WEIGHTS,
        monitor=raw_monitor,
        mode="max",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    ),
    # Reduce the learning rate when validation Dice plateaus.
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
if isinstance(train_ds_stage2, EpochSeededTrainingDataset):
    cbs_stage2.insert(0, SetTrainingEpoch(train_ds_stage2))

print(f"🚀 Starting STAGE 2 Training for {STAGE_2_EPOCHS} epochs")

history_stage2 = model.fit(
    train_ds_stage2, 
    validation_data=val_ds_stage2,
    epochs=STAGE_2_EPOCHS,
    callbacks=cbs_stage2,
    shuffle=False,
    verbose=1
)

print("\n" + "="*70)
print("✅ 2-STAGE TRAINING COMPLETE — ResNet-101 + TASCA")
print(f"   Soft validation Dice checkpoint: {BEST_MODEL}")
print(f"   Raw macro validation Dice weights: {BEST_RAW_WEIGHTS}")
print("="*70)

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

def overlap_summary(overlap):
    return {key: value for key, value in overlap.items() if np.isscalar(value)}


def predict_frames(images, masks):
    predictions = model.predict(images, batch_size=4, verbose=1)
    if predictions.shape != masks.shape or not np.isfinite(predictions).all():
        raise ValueError("Invalid shape or nonfinite values in model predictions.")
    return predictions


# Evaluate the checkpoint selected by validation macro Dice.
threshold_std = 0.5
raw_scores = history_stage2.history[raw_monitor]
raw_epoch = int(np.argmax(raw_scores))

model.load_weights(BEST_RAW_WEIGHTS)
print(f"Evaluating raw-macro-Dice-best checkpoint at stage 2 epoch {raw_epoch + 1}")
preds_val = predict_frames(X_val, Y_val)
preds_test = predict_frames(X_test, Y_test)

val_bin_std = (preds_val > threshold_std).astype(np.uint8)
test_bin_std = (preds_test > threshold_std).astype(np.uint8)

val_std = _per_image_metrics(Y_val, val_bin_std)
test_std = _per_image_metrics(Y_test, test_bin_std)
if abs(val_std["mDice"] - raw_scores[raw_epoch]) > 1e-4:
    print("Validation Dice differs between checkpoint selection and re-evaluation.")

model.save(RUN_DIR / f'final_model_{VARIANT}.keras')
model.save_weights(RUN_DIR / f'final_weights_{VARIANT}.weights.h5')
print(f"Saved the validation-selected model in {RUN_DIR}")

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
    'val': overlap_summary(val_std),
    'test': overlap_summary(test_std),
    'checkpoint': BEST_RAW_WEIGHTS.name,
    'selected_stage2_epoch': raw_epoch + 1,
    'checkpoint_monitor': raw_monitor,
    'validation_selection_score': float(raw_scores[raw_epoch]),
}


# Boundary metrics on the same thresholded masks as Dice and IoU.
from scipy import ndimage


def boundary_scores(truth, prediction, tolerance=2):
    """Measure 2D contours at the resized image resolution."""
    truth = truth[..., 0].astype(bool)
    prediction = prediction[..., 0].astype(bool)
    if not truth.any() or not prediction.any():
        both_empty = not truth.any() and not prediction.any()
        return {"boundary_f1": float(both_empty), "hd95_pixels": None, "assd_pixels": None}

    structure = ndimage.generate_binary_structure(2, 1)
    true_edge = truth ^ ndimage.binary_erosion(truth, structure=structure)
    pred_edge = prediction ^ ndimage.binary_erosion(prediction, structure=structure)
    pred_to_true = ndimage.distance_transform_edt(~true_edge)[pred_edge]
    true_to_pred = ndimage.distance_transform_edt(~pred_edge)[true_edge]
    precision = np.mean(pred_to_true <= tolerance)
    recall = np.mean(true_to_pred <= tolerance)
    return {
        "boundary_f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "hd95_pixels": float(max(np.percentile(pred_to_true, 95), np.percentile(true_to_pred, 95))),
        "assd_pixels": float((pred_to_true.sum() + true_to_pred.sum()) / (pred_to_true.size + true_to_pred.size)),
    }


for split, short_name, truth, probs, binary, overlap in (
    ("validation", "val", Y_val, preds_val, val_bin_std, val_std),
    ("test", "test", Y_test, preds_test, test_bin_std, test_std),
):
    filenames = split_manifest[split]
    rows = pd.DataFrame([boundary_scores(y, p) for y, p in zip(truth, binary)])
    rows.insert(0, "frame", filenames)
    rows["dice"] = overlap["dice_per_image"]
    rows["iou"] = overlap["iou_per_image"]
    rows.to_csv(RUN_DIR / f"{split}_per_frame.csv", index=False)
    np.savez_compressed(RUN_DIR / f"{split}_predictions.npz",
                        filenames=filenames, probabilities=probs, masks=truth.astype(np.uint8))
    finite_distances = rows["hd95_pixels"].dropna()
    report_std[short_name].update(
        frames=len(rows),
        boundary_f1_at_2px=float(rows["boundary_f1"].mean()),
        hd95_pixels_finite_only=float(finite_distances.mean()) if len(finite_distances) else None,
        assd_pixels_finite_only=float(rows["assd_pixels"].mean()) if len(finite_distances) else None,
        finite_boundary_frames=len(finite_distances),
    )

report_std.update(
    training_seed=SEED,
    split_seed=SPLIT_SEED,
    training_pipeline=args.pipeline,
    aggregation="Macro Dice/IoU average per frame; global Dice/IoU pool pixels.",
    inference="Raw sigmoid probabilities, strict > 0.5; no TTA or post-processing.",
    boundary_convention="Distances in resized pixels; HD95 is max of directed percentiles; "
                        "ASSD pools directed distances. Distance means exclude empty contours. "
                        "Boundary F1 counts a single empty contour as 0 and both empty as 1.",
    epochs_completed=[len(history_stage1.epoch), len(history_stage2.epoch)],
    parameters=int(model.count_params()),
)
(RUN_DIR / "result.json").write_text(json.dumps(report_std, indent=2, allow_nan=False) + '\n')
print("Saved overlap, boundary and per-frame reports in", RUN_DIR)
