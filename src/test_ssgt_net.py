import torch
from data_utils import FloorPlanDataset, sparse_collate_fn
from torch.utils.data import DataLoader
from ssgt_net import SSGTNet

def test_ssgt_net():
    print("Initializing Data...")
    dataset = FloorPlanDataset()
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=sparse_collate_fn)
    
    batch = next(iter(loader))
    coords = batch['coords']
    features = batch['features']
    labels = batch['labels']
    
    batch_size = 2
    spatial_shape = [512, 512]
    
    print("Initializing SSGT-Net...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = SSGTNet(in_channels=3, base_channels=16, out_classes=6).to(device)
    
    print(f"Input Features Shape: {features.shape}")
    
    print("Forward pass through full SSGT-Net pipeline...")
    final_logits, initial_logits = model(
        coords.to(device), 
        features.to(device), 
        spatial_shape, 
        batch_size
    )
    
    print(f"Final Logits Shape: {final_logits.shape} (Expected: [N, 6])")
    print(f"Initial Logits Shape: {initial_logits.shape} (Expected: [N, 6])")
    print(f"Labels Shape: {labels.shape} (Expected: [N])")
    
    if final_logits.shape[0] == features.shape[0] and final_logits.shape[1] == 6:
        print("\nSSGT-Net Verification: SUCCESS")
    else:
        print("\nSSGT-Net Verification: FAILED (Unexpected output shape)")

if __name__ == "__main__":
    test_ssgt_net()
