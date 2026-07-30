import torch
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from ssgt_net import SSGTNet
from post_processing import run_post_processing, FloorPlanPostProcessor

def run_external_inference(checkpoint_path, input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Model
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

    # 2. Process Images
    img_extensions = ('.png', '.jpg', '.jpeg', '.bmp')
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(img_extensions)]
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return

    spatial_shape = (512, 512)
    
    with torch.no_grad():
        for img_file in image_files:
            img_path = os.path.join(input_dir, img_file)
            print(f"Processing {img_file}...")
            
            # Load and preprocess image
            img_orig = Image.open(img_path).convert("RGB")
            img_resized = img_orig.resize(spatial_shape)
            img_np = np.array(img_resized).astype(np.float32) / 255.0
            
            # Create dense grid of coordinates for inference
            # We treat every pixel as a node to get full coverage
            y, x = np.meshgrid(np.arange(spatial_shape[0]), np.arange(spatial_shape[1]), indexing='ij')
            indices = np.stack([y.flatten(), x.flatten()], axis=1)
            features = img_np[indices[:, 0], indices[:, 1]]
            
            # Prepare for model
            coords = torch.from_numpy(indices).int()
            # Add batch index [batch_idx, y, x]
            batch_idx = torch.zeros((coords.size(0), 1), dtype=torch.int32)
            coords_with_idx = torch.cat([batch_idx, coords], dim=1).to(device)
            features = torch.from_numpy(features).float().to(device)
            
            # Forward pass
            final_logits, _ = model(coords_with_idx, features, spatial_shape, batch_size=1)
            preds = torch.argmax(final_logits, dim=1).cpu().numpy()
            
            # Map back to dense mask
            dense_semantic = np.zeros(spatial_shape, dtype=np.uint8)
            dense_semantic[indices[:, 0], indices[:, 1]] = preds
            
            # Run Post-Processing
            pp_results = run_post_processing(dense_semantic)
            
            # Plotting (No GT available)
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            viz_tool = FloorPlanPostProcessor(spatial_shape)

            # Row 1
            axes[0, 0].set_title(f"Original: {img_file}")
            axes[0, 0].imshow(img_resized)
            axes[0, 0].axis('off')
            
            axes[0, 1].set_title("Raw Prediction")
            axes[0, 1].imshow(viz_tool.colorize_semantic(dense_semantic))
            axes[0, 1].axis('off')

            axes[0, 2].set_title("Step 1: Denoised")
            axes[0, 2].imshow(pp_results['viz_denoised'])
            axes[0, 2].axis('off')

            # Row 2
            axes[1, 0].set_title("Step 2: Orthogonalized")
            axes[1, 0].imshow(pp_results['viz_rect'])
            axes[1, 0].axis('off')
            
            axes[1, 1].set_title("Final Refined Semantic")
            axes[1, 1].imshow(pp_results['viz_semantic'])
            axes[1, 1].axis('off')

            axes[1, 2].set_title(f"Room Instances ({pp_results['num_rooms']})")
            axes[1, 2].imshow(pp_results['viz_instances'])
            axes[1, 2].axis('off')
            
            plt.tight_layout()
            save_path = os.path.join(output_dir, f"external_{os.path.splitext(img_file)[0]}.png")
            plt.savefig(save_path, bbox_inches='tight')
            plt.close()
            print(f"Saved inference to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Path to checkpoint")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory with input images")
    parser.add_argument("--output_dir", type=str, default="inference_results_external", help="Where to save images")
    args = parser.parse_args()

    run_external_inference(args.checkpoint, args.input_dir, args.output_dir)
