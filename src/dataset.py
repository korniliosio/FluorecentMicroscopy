from pathlib import Path
from typing import Any
import numpy as np
import tifffile
import torch

from torch.utils.data import Dataset


# PATCH EXTRACTION

def random_crop(x, y, patch_size):
  # check that images have identical dimensions
  if x.shape != y.shape:
    raise ValueError('Input and Target must have the same size')
  
  h, w = x.shape
  
  # Ensure Patch fits in the image
  if h < patch_size | w < patch_size:
    raise ValueError('Patch Size exceeds image dimensions')
  
  # Select a random top-left corner for the patch
  top = np.random.randint(0, h - patch_size + 1)
  left = np.random.randint(0, w - patch_size + 1)
  
  # select the patch from both input and target 
  x_crop = x[top:top+patch_size, left:left+patch_size]
  y_crop = y[top:top+patch_size, left:left+patch_size]
  
  return x_crop, y_crop

# Center Cropping
def center_crop(x, y, patch_size):
  if x.shape != y.shape:
      raise ValueError('Input and Target must have the same size')
  
  h, w = x.shape
  
  # Ensure Patch fits in the image
  if h < patch_size | w < patch_size:
    raise ValueError('Patch Size exceeds image dimensions')
  
  # Find top-left corner of the centered patch
  top = (h - patch_size) // 2
  left = (w -  patch_size) // 2
  
  # select the patch from both input and target 
  x_crop = x[top:top+patch_size, left:left+patch_size]
  y_crop = y[top:top+patch_size, left:left+patch_size]
  
  return x_crop, y_crop

def nucleus_aware_crop(x, y, patch_size, percentile = 95):
  if x.shape != y.shape:
    raise ValueError('Input and Target must have the same size')
  if x.ndim != 2 or patch_size <= 0:
    raise ValueError('Input and Target must be 2-D images')

  h, w = x.shape
  if h < patch_size or w < patch_size:
    raise ValueError('Patch Size exceeds image dimensions')
  if not 0 <= percentile <= 100:
    raise ValueError('Percentile must be between 0 and 100')

  # Use bright, finite target pixels as possible nucleus locations.
  valid = np.isfinite(y)
  if not np.any(valid):
    return random_crop(x, y, patch_size)
  threshold = np.percentile(y[valid], percentile)
  candidates = np.argwhere(valid & (y >= threshold))
  if len(candidates) == 0:
    return random_crop(x, y, patch_size)

  # Score the complete crop around each candidate, avoiding isolated hot pixels.
  top = np.clip(candidates[:, 0] - patch_size // 2, 0, h - patch_size)
  left = np.clip(candidates[:, 1] - patch_size // 2, 0, w - patch_size)
  signal = np.nan_to_num(y.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
  integral = np.pad(signal, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
  scores = (integral[top + patch_size, left + patch_size]
            - integral[top, left + patch_size]
            - integral[top + patch_size, left]
            + integral[top, left])

  # Randomize among the strongest regions to retain useful augmentation.
  best = np.flatnonzero(scores >= np.percentile(scores, 90))
  selected = best[np.random.randint(len(best))]
  top, left = int(top[selected]), int(left[selected])
  return (x[top:top + patch_size, left:left + patch_size],
          y[top:top + patch_size, left:left + patch_size])


def normalize_percentile(image, stride=8, low=1, high=99):
  image = image.astype(np.float32)
  sampled = image[::stride, ::stride]
  p1, p99 = np.percentile(sampled, [low, high])

  if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
    raise ValueError('Invalid normalization range')

  return np.float32((image - p1) / (p99 - p1))

def normalize_input(x, stride=8):
  return normalize_percentile(x, stride)

def normalize_target(y, target_scale=None, stride=8):
  if target_scale is None:
    # If no target scale is provided, normalize to [0, 1] using percentile normalization
    return normalize_percentile(y, stride)
  y = y.astype(np.float32)
  return y / target_scale 

def denormalize_target(y, target_scale):
  return y * target_scale

def augment_pair(x, y):
  # Apply random image augmentation
  
  # Random horizontal flip
  if np.random.random() < 0.5:
    x = np.fliplr(x)
    y = np.fliplr(y)
    
  # Random vertical flip
  if np.random.random() < 0.5:
    x = np.flipud(x)
    y = np.flipud(y)
  
  # Random rotation of 0, 90, 180, 270 degrees
  k = np.random.randint(0, 4)
  
  x = np.rot90(x, k)
  y = np.rot90(y, k)
  
  # copies ensure the arrays are compatible with torch
  return x.copy(), y.copy()

class MicroscopyDataset(Dataset):
  def __init__(self, pairs, raw_dir, patch_size=256, crop='random', augment=False, target_scale=None):
    
    # Store a copy of the image pairs with sequential indices
    self.pairs = pairs.reset_index(drop=True)
    
    # directory containing the original Study_X folders
    self.raw_dir = Path(raw_dir)
    
    # Normalization stats
    self.patch_size = patch_size
    self.crop = crop
    self.augment = augment
    self.target_scale = target_scale
    
  def __len__(self):
    # Return the number of pairs in the dataset
    return len(self.pairs)
  
  def __getitem__(self, index):
    # Retrieve the metadata for requested image pair
    row = self.pairs.iloc[index]
    
    # Construct file path for selected pair
    
    folder = self.raw_dir / f'Study_{row['study']}'
    
    # Load images
    x = tifffile.imread(folder / row['input_file'])
    y = tifffile.imread(folder / row['target_file'])
    
    # Apply Normalization
    x = normalize_input(x)
    y = normalize_target(y, self.target_scale)
    
    # Apply cropping
    
    if self.crop is not None:
      if self.crop == 'random':
        x, y = random_crop(x, y, self.patch_size)
      elif self.crop == 'center':
        x, y = center_crop(x, y, self.patch_size)
      elif self.crop == 'aware':
        x, y = nucleus_aware_crop(x, y, self.patch_size)
      else:
        raise ValueError(f'Invalid cropping method: {self.crop}')
      
    # Apply Augmentation
    if self.augment:
      x, y = augment_pair(x, y)
      
    # Convert the numpy array into float32 torch tensors
    x = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0)
    y = torch.from_numpy(np.ascontiguousarray(y)).unsqueeze(0)
    
    return x, y
        
    
  
