import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from data_utils import FloorPlanDataset, sparse_collate_fn
from ssgt_net import SSGTNet
from loss import SSGTLoss
import time

def train_one_epoch():
    print("Initializing Training Pipeline...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 1. Dataset & Loader
    dataset = FloorPlanDataset()
    # Use a small batch size for the test
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=sparse_collate_fn)
    
    # 2. Model
    model = SSGTNet(in_channels=3, base_channels=16, out_classes=7).to(device)
    model.train()
    
    # 3. Loss & Optimizer
    # Class weights for [BG, Room, Wall, Door, Window, Kitchen, Bathroom]
    weights = torch.tensor([0.1, 1.0, 5.0, 10.0, 10.0, 5.0, 5.0], dtype=torch.float32).to(device)
    criterion = SSGTLoss(class_weights=weights)
    
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    spatial_shape = [512, 512]
    
    print("\nStarting Training Test (Overfitting on 1 batch)...")
    
    # Fetch 1 batch to overfit
    batch = next(iter(loader))
    coords = batch['coords'].to(device)
    features = batch['features'].to(device)
    labels = batch['labels'].to(device)
    batch_size = 2
    
    num_iterations = 5
    start_time = time.time()
    
    for i in range(num_iterations):
        optimizer.zero_grad()
        
        # Forward Pass
        final_logits, initial_logits = model(coords, features, spatial_shape, batch_size)
        
        # Calculate Loss
        loss, loss_dict = criterion(final_logits, initial_logits, labels)
        
        # Backward Pass
        loss.backward()
        
        # Update weights
        optimizer.step()
        
        print(f"Iter {i+1}/{num_iterations} | Total Loss: {loss.item():.4f} | "
              f"Final: {loss_dict['loss_final']:.4f} | "
              f"Init: {loss_dict['loss_initial']:.4f} | "
              f"Overlap: {loss_dict['loss_overlap']:.4f}")

    end_time = time.time()
    print(f"\nTraining Pipeline Verification: SUCCESS (Took {end_time - start_time:.2f}s)")

if __name__ == "__main__":
    train_one_epoch()
