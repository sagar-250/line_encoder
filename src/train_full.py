import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from data_utils import FloorPlanDataset, sparse_collate_fn
from ssgt_net import SSGTNet
from loss import SSGTLoss
import time
import os
import argparse
import numpy as np

def calculate_iou(preds, labels, num_classes):
    iou_list = []
    # Ignore background (class 0) for mIoU if desired, but usually included.
    # Here we include all for a complete picture.
    for c in range(num_classes):
        intersection = ((preds == c) & (labels == c)).sum().item()
        union = ((preds == c) | (labels == c)).sum().item()
        if union == 0:
            iou_list.append(float('nan')) # No ground truth or prediction for this class
        else:
            iou_list.append(intersection / union)
    return iou_list

def train():
    parser = argparse.ArgumentParser(description="Full Training Pipeline for Floor Plan Segmentation")
    parser.add_argument("--data_dir", type=str, default="/mnt/deeprecall/vllm_test/test/line_encoder/dataset", help="Path to the dataset directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs to train")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--base_channels", type=int, default=32, help="Base channels for the model")
    parser.add_argument("--val_split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--resume", action="store_true", help="Resume training from best_model.pth in save_dir")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 1. Dataset & Loader
    full_dataset = FloorPlanDataset(base_dir=args.data_dir, img_size=(512, 512))
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              collate_fn=sparse_collate_fn, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                            collate_fn=sparse_collate_fn, num_workers=4)
    
    # 2. Model
    model = SSGTNet(in_channels=3, base_channels=args.base_channels, out_classes=7).to(device)
    
    # 3. Loss & Optimizer
    # Weights for [BG, Room+Misc, Wall, Door, Window, Kitchen, Bathroom]
    weights = torch.tensor([0.1, 1.0, 5.0, 10.0, 10.0, 5.0, 5.0], dtype=torch.float32).to(device)
    criterion = SSGTLoss(class_weights=weights)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    spatial_shape = [512, 512]
    best_val_loss = float('inf')
    start_epoch = 0

    # Resume Logic
    if args.resume:
        checkpoint_path = os.path.join(args.save_dir, "best_model.pth")
        if os.path.exists(checkpoint_path):
            print(f"Resuming from checkpoint: {checkpoint_path}")
            # Use weights_only=False to allow loading full checkpoint dictionaries (required in newer PyTorch)
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            except TypeError:
                # Fallback for older PyTorch versions that don't support weights_only parameter
                checkpoint = torch.load(checkpoint_path, map_location=device)
            
            # Check if it's a full training checkpoint or just a state_dict
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint['epoch'] + 1
                best_val_loss = checkpoint.get('val_loss', float('inf'))
                print(f"Loaded full training checkpoint at epoch {checkpoint['epoch']} with val_loss {best_val_loss:.4f}")
            else:
                # It's likely just a raw state_dict (saved by older script or train_kaggle.py)
                model.load_state_dict(checkpoint)
                print("Loaded model state_dict. Starting from epoch 0 as no training state was found.")
        else:
            print(f"Warning: --resume set but no checkpoint found at {checkpoint_path}. Starting from scratch.")

    print(f"Starting Training: {train_size} training samples, {val_size} validation samples")
    
    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss = 0.0
        start_time = time.time()
        
        for batch_idx, batch in enumerate(train_loader):
            coords = batch['coords'].to(device)
            features = batch['features'].to(device)
            labels = batch['labels'].to(device)
            current_batch_size = len(batch['img_ids'])
            
            optimizer.zero_grad()
            
            # Forward Pass
            final_logits, initial_logits = model(coords, features, spatial_shape, current_batch_size)
            
            # Calculate Loss
            loss, _ = criterion(final_logits, initial_logits, labels)
            
            # Backward Pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}] Batch [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                coords = batch['coords'].to(device)
                features = batch['features'].to(device)
                labels = batch['labels'].to(device)
                current_batch_size = len(batch['img_ids'])
                
                final_logits, initial_logits = model(coords, features, spatial_shape, current_batch_size)
                loss, _ = criterion(final_logits, initial_logits, labels)
                val_loss += loss.item()
                
                preds = torch.argmax(final_logits, dim=-1)
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)
        
        # IoU Calculation
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        ious = calculate_iou(all_preds, all_labels, 7)
        miou = np.nanmean(ious)
        
        epoch_time = time.time() - start_time
        print(f"Epoch [{epoch+1}/{args.epochs}] Train Loss: {avg_train_loss:.4f} Val Loss: {avg_val_loss:.4f} mIoU: {miou:.4f} Time: {epoch_time:.2f}s")
        print(f"Class IoUs: {[f'{iou:.4f}' for iou in ious]}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            checkpoint_path = os.path.join(args.save_dir, "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'miou': miou
            }, checkpoint_path)
            print(f"Saved best model to {checkpoint_path}")

        # Regular checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(args.save_dir, f"model_epoch_{epoch+1}.pth"))

if __name__ == "__main__":
    train()
