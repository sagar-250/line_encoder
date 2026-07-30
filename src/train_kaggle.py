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
    for c in range(num_classes):
        intersection = ((preds == c) & (labels == c)).sum().item()
        union = ((preds == c) | (labels == c)).sum().item()
        if union == 0:
            iou_list.append(float('nan'))
        else:
            iou_list.append(intersection / union)
    return iou_list

def train():
    parser = argparse.ArgumentParser(description="Floor Plan Segmentation Training")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--val_split", type=float, default=0.1, help="Validation split")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Save directory")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 1. Dataset & Loader
    full_dataset = FloorPlanDataset() # Uses default Kaggle path internally
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              collate_fn=sparse_collate_fn, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                            collate_fn=sparse_collate_fn, num_workers=2)
    
    # 2. Model
    model = SSGTNet(in_channels=3, base_channels=32, out_classes=7).to(device)
    
    # 3. Loss & Optimizer
    # Class weights for [BG, Room, Wall, Door, Window, Kitchen, Bathroom]
    weights = torch.tensor([0.1, 1.0, 5.0, 10.0, 10.0, 5.0, 5.0], dtype=torch.float32).to(device)
    criterion = SSGTLoss(class_weights=weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    spatial_shape = [512, 512]
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            coords, features, labels = batch['coords'].to(device), batch['features'].to(device), batch['labels'].to(device)
            bs = len(batch['img_ids'])
            
            optimizer.zero_grad()
            final_logits, initial_logits = model(coords, features, spatial_shape, bs)
            loss, _ = criterion(final_logits, initial_logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                coords, features, labels = batch['coords'].to(device), batch['features'].to(device), batch['labels'].to(device)
                bs = len(batch['img_ids'])
                final_logits, initial_logits = model(coords, features, spatial_shape, bs)
                v_loss, _ = criterion(final_logits, initial_logits, labels)
                val_loss += v_loss.item()
                all_preds.append(torch.argmax(final_logits, dim=-1).cpu())
                all_labels.append(labels.cpu())

        avg_val_loss = val_loss / len(val_loader)
        miou = np.nanmean(calculate_iou(torch.cat(all_preds), torch.cat(all_labels), 7))
        print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {avg_val_loss:.4f} | mIoU: {miou:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pth"))

if __name__ == "__main__":
    train()
