import torch
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
from data_utils import FloorPlanDataset, sparse_collate_fn
from ssgt_net import SSGTNet
from post_processing import run_post_processing

def visualize_inference_refined(checkpoint_path, num_samples=10, output_dir="inference_results_refined", image_ids=None):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Dataset
    dataset = FloorPlanDataset()
    loader = DataLoader(dataset, batch_size=1, shuffle=(image_ids is None), collate_fn=sparse_collate_fn)

    # 2. Load Model
    model = SSGTNet(in_channels=3, base_channels=32, out_classes=7).to(device)
    
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    model.eval()

    samples_processed = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            img_id = batch['img_ids'][0]
            if image_ids is not None and img_id not in image_ids:
                continue
            
            if image_ids is None and samples_processed >= num_samples:
                break

            coords = batch['coords'].to(device)
            features = batch['features'].to(device)
            spatial_shape = (512, 512)
            batch_size = 1

            # Forward pass
            final_logits, _ = model(coords, features, spatial_shape, batch_size)
            preds = torch.argmax(final_logits, dim=1).cpu().numpy()
            coords_np = coords.cpu().numpy()

            # Prepare dense semantic mask for post-processing
            dense_semantic = np.zeros(spatial_shape, dtype=np.uint8)
            for idx in range(len(coords_np)):
                y, x = coords_np[idx, 1], coords_np[idx, 2]
                dense_semantic[y, x] = preds[idx]

            # Run Post-Processing
            pp_results = run_post_processing(dense_semantic)
            
            # Prepare Ground Truth mask for visualization
            labels_np = batch['labels'].cpu().numpy()
            gt_semantic_dense = np.zeros(spatial_shape, dtype=np.uint8)
            for idx in range(len(coords_np)):
                y, x = coords_np[idx, 1], coords_np[idx, 2]
                gt_semantic_dense[y, x] = labels_np[idx]
            
            # Original Image
            img_path = os.path.join(dataset.img_dir, f"{img_id}.png")
            img = Image.open(img_path).convert("RGB").resize((512, 512))
            
            # Plotting in 2 rows, 4 columns
            fig, axes = plt.subplots(2, 4, figsize=(24, 12))
            from post_processing import FloorPlanPostProcessor
            viz_tool = FloorPlanPostProcessor(spatial_shape)

            # Row 1
            axes[0, 0].set_title(f"Original Image: {img_id}")
            axes[0, 0].imshow(img)
            axes[0, 0].axis('off')
            
            axes[0, 1].set_title("Ground Truth (Semantic)")
            axes[0, 1].imshow(viz_tool.colorize_semantic(gt_semantic_dense))
            axes[0, 1].axis('off')

            axes[0, 2].set_title("Raw Prediction")
            axes[0, 2].imshow(viz_tool.colorize_semantic(dense_semantic))
            axes[0, 2].axis('off')

            axes[0, 3].set_title("Step 1: Denoised")
            axes[0, 3].imshow(pp_results['viz_denoised'])
            axes[0, 3].axis('off')

            # Row 2
            axes[1, 0].set_title("Step 2: Rectangularized")
            axes[1, 0].imshow(pp_results['viz_rect'])
            axes[1, 0].axis('off')
            
            axes[1, 1].set_title("Final Refined Semantic")
            axes[1, 1].imshow(pp_results['viz_semantic'])
            axes[1, 1].axis('off')

            axes[1, 2].set_title(f"Room Instances ({pp_results['num_rooms']})")
            axes[1, 2].imshow(pp_results['viz_instances'])
            axes[1, 2].axis('off')

            axes[1, 3].axis('off')
            
            plt.tight_layout()
            save_path = os.path.join(output_dir, f"refined_v3_{img_id}.png")
            plt.savefig(save_path, bbox_inches='tight')
            plt.close()
            print(f"Saved refined visualization (v3) to {save_path}")
            samples_processed += 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Path to checkpoint")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of samples to visualize")
    parser.add_argument("--output_dir", type=str, default="inference_results_refined", help="Where to save images")
    parser.add_argument("--image_ids", type=str, default=None, help="Comma-separated list of image IDs to visualize")
    args = parser.parse_args()

    ids = None
    if args.image_ids:
        ids = args.image_ids.split(",")

    visualize_inference_refined(args.checkpoint, args.num_samples, args.output_dir, ids)
