import json
import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import spconv.pytorch as spconv

class FloorPlanDataset(Dataset):
    """
    Dataset for Floor Plan Segmentation using Sparse Convolutions.
    Maps 10 original classes to 6 target classes (0=Background).
    """
    
    # Updated 7-Class Mapping
    # 0: Background
    # 1: Room + Miscellaneous (Original 1, 2, 5, 6, 10)
    # 2: Wall (Original 7)
    # 3: Door (Original 8)
    # 4: Window (Original 9)
    # 5: Kitchen (Original 3)
    # 6: Bathroom (Original 4)
    CLASS_MAPPING = {
        '1': 1, '2': 1, '10': 1, '5': 1, '6': 1, # Room + Misc -> 1
        '7': 2,                                 # Wall -> 2
        '8': 3,                                 # Door -> 3
        '9': 4,                                 # Window -> 4
        '3': 5,                                 # Kitchen -> 5
        '4': 6                                  # Bathroom -> 6
    }

    def __init__(self, 
                 base_dir='/mnt/deeprecall/vllm_test/test/line_encoder/dataset', 
                 img_size=(512, 512),
                 transform=None):
        self.base_dir = base_dir
        self.img_dir = os.path.join(base_dir, 'images')
        self.mask_dir = os.path.join(base_dir, 'instance_masks')
        self.metadata_path = os.path.join(base_dir, 'instance_metadata.json')
        self.img_size = img_size
        self.transform = transform
        
        # Load all image IDs (assuming .png format)
        all_img_ids = [f.split('.')[0] for f in os.listdir(self.img_dir) if f.endswith('.png')]
        
        # Load metadata
        with open(self.metadata_path, 'r') as f:
            self.metadata = json.load(f)

        # Filter: Only keep images that have both a Kitchen (3) and a Bathroom (4)
        self.img_ids = []
        for img_id in all_img_ids:
            img_filename = f"{img_id}.png"
            img_metadata = self.metadata.get(img_filename, {})
            # Get unique original classes in this image
            orig_classes = set(str(v) for v in img_metadata.values())
            
            if '3' in orig_classes and '4' in orig_classes:
                self.img_ids.append(img_id)
        
        print(f"Dataset Filter: Kept {len(self.img_ids)} samples out of {len(all_img_ids)} (Filtered out {len(all_img_ids) - len(self.img_ids)} missing Kitchen or Bathroom)")

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_filename = f"{img_id}.png"
        
        # Paths
        img_path = os.path.join(self.img_dir, img_filename)
        mask_path = os.path.join(self.mask_dir, img_filename)
        
        # 1. Load Image (Dense RGB for feature extraction)
        img = Image.open(img_path).convert("RGB")
        img = img.resize(self.img_size)
        img_np = np.array(img).astype(np.float32) / 255.0  # Normalize to [0, 1]
        
        # 2. Load Instance Mask
        mask = Image.open(mask_path)
        mask = mask.resize(self.img_size, resample=Image.NEAREST)
        mask_np = np.array(mask)
        
        # 3. Apply Metadata Class Mapping
        # target_mask will store semantic classes (0-5)
        target_mask = np.zeros(self.img_size, dtype=np.int64)
        
        img_metadata = self.metadata.get(img_filename, {})
        for inst_id_str, orig_class in img_metadata.items():
            inst_id = int(inst_id_str)
            target_class = self.CLASS_MAPPING.get(str(orig_class), 0)
            
            if target_class > 0:
                inst_pixels = (mask_np == inst_id)
                target_mask[inst_pixels] = target_class

        # 4. Sparsification
        # Extract non-background pixels
        fg_indices = np.argwhere(target_mask > 0) # [N_fg, 2] -> (y, x)
        bg_indices = np.argwhere(target_mask == 0) # [N_bg, 2] -> (y, x)
        
        # Sample background pixels to teach the model class 0
        # We sample roughly the same amount as foreground to keep it balanced,
        # but capped to avoid memory issues.
        num_fg = len(fg_indices)
        num_bg_to_sample = min(len(bg_indices), max(num_fg, 20000))
        
        if len(bg_indices) > 0:
            sampled_bg_idx = np.random.choice(len(bg_indices), num_bg_to_sample, replace=False)
            sampled_bg_indices = bg_indices[sampled_bg_idx]
            # Combine
            indices = np.concatenate([fg_indices, sampled_bg_indices], axis=0)
        else:
            indices = fg_indices

        if len(indices) == 0:
            # Fallback for empty drawings (unlikely)
            coords = torch.zeros((0, 2), dtype=torch.int32)
            features = torch.zeros((0, 3), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
        else:
            # Features: RGB values at the sparse coordinates
            features = img_np[indices[:, 0], indices[:, 1]]
            
            coords = torch.from_numpy(indices).int()
            features = torch.from_numpy(features).float()
            labels = torch.from_numpy(target_mask[indices[:, 0], indices[:, 1]]).long()

        return {
            'coords': coords,     # [N, 2] (y, x)
            'features': features, # [N, 3] (R, G, B)
            'labels': labels,     # [N] semantic class
            'img_id': img_id
        }

def sparse_collate_fn(batch):
    """
    Collate function to prepare batches for spconv.
    Adds a batch index to coordinates: [batch_idx, y, x]
    """
    batch_coords = []
    batch_features = []
    batch_labels = []
    img_ids = []
    
    for i, item in enumerate(batch):
        coords = item['coords']
        # Add batch index at the beginning: [i, y, x]
        batch_idx = torch.full((coords.size(0), 1), i, dtype=torch.int32)
        coords_with_idx = torch.cat([batch_idx, coords], dim=1)
        
        batch_coords.append(coords_with_idx)
        batch_features.append(item['features'])
        batch_labels.append(item['labels'])
        img_ids.append(item['img_id'])
        
    return {
        'coords': torch.cat(batch_coords, dim=0),
        'features': torch.cat(batch_features, dim=0),
        'labels': torch.cat(batch_labels, dim=0),
        'img_ids': img_ids
    }
