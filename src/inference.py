import torch
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
from data_utils import FloorPlanDataset, sparse_collate_fn
from ssgt_net import SSGTNet

def visualize_inference(checkpoint_path, num_samples=10, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Dataset
    dataset = FloorPlanDataset()
    loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=sparse_collate_fn)

    # 2. Load Model
    # Note: Using out_classes=6 based on CLASS_MAPPING in data_utils.py
    model = SSGTNet(in_channels=3, base_channels=32, out_classes=7).to(device)
    
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        # Handle cases where model is saved as a state_dict or a full checkpoint
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}. Running with random weights.")

    model.eval()

    # Color map for 7 classes
    # 0: Background (Black)
    # 1: Room + Misc (Blue)
    # 2: Wall (White)
    # 3: Door (Green)
    # 4: Window (Cyan)
    # 5: Kitchen (Yellow)
    # 6: Bathroom (Magenta)
    colors = [
        [0, 0, 0],       # 0: Background
        [0, 0, 255],     # 1: Room + Misc
        [255, 255, 255], # 2: Wall
        [0, 255, 0],     # 3: Door
        [0, 255, 255],   # 4: Window
        [255, 255, 0],   # 5: Kitchen
        [255, 0, 255]    # 6: Bathroom
    ]
    colors = np.array(colors)

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= num_samples:
                break

            coords = batch['coords'].to(device)
            features = batch['features'].to(device)
            labels = batch['labels'].to(device)
            img_id = batch['img_ids'][0]
            
            # spatial_shape is (H, W)
            spatial_shape = (512, 512)
            batch_size = 1

            # Forward pass
            final_logits, _ = model(coords, features, spatial_shape, batch_size)
            preds = torch.argmax(final_logits, dim=1)

            # Reconstruct dense masks for visualization
            # Pred mask
            pred_mask = np.zeros((512, 512, 3), dtype=np.uint8)
            # labels/coords are sparse
            coords_np = coords.cpu().numpy()
            preds_np = preds.cpu().numpy()
            labels_np = labels.cpu().numpy()

            # Note: data_utils.py uses (y, x) indices
            # Coords from sparse_collate_fn typically have batch index in column 0
            # coords: [N, 3] -> (batch_idx, y, x)
            for idx in range(len(coords_np)):
                y, x = coords_np[idx, 1], coords_np[idx, 2]
                pred_mask[y, x] = colors[preds_np[idx]]

            # Ground truth mask
            gt_mask = np.zeros((512, 512, 3), dtype=np.uint8)
            for idx in range(len(coords_np)):
                y, x = coords_np[idx, 1], coords_np[idx, 2]
                gt_mask[y, x] = colors[labels_np[idx]]

            # Original Image (from file to get full resolution/colors)
            img_path = os.path.join(dataset.img_dir, f"{img_id}.png")
            img = Image.open(img_path).convert("RGB").resize((512, 512))
            
            # Plotting
            plt.figure(figsize=(15, 5))
            
            plt.subplot(1, 3, 1)
            plt.title(f"Image: {img_id}")
            plt.imshow(img)
            plt.axis('off')
            
            plt.subplot(1, 3, 2)
            plt.title("Ground Truth")
            plt.imshow(gt_mask)
            plt.axis('off')
            
            plt.subplot(1, 3, 3)
            plt.title("Prediction")
            plt.imshow(pred_mask)
            plt.axis('off')
            
            save_path = os.path.join(output_dir, f"inference_{img_id}.png")
            plt.savefig(save_path)
            plt.close()
            print(f"Saved visualization to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Path to checkpoint")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of samples to visualize")
    parser.add_argument("--output_dir", type=str, default="inference_results", help="Where to save images")
    args = parser.parse_args()

    visualize_inference(args.checkpoint, args.num_samples, args.output_dir)
