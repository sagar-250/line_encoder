import torch
from data_utils import FloorPlanDataset, sparse_collate_fn
from torch.utils.data import DataLoader
from model import SparseUNetStem, create_sparse_tensor

def test_model():
    print("Initializing Data...")
    dataset = FloorPlanDataset()
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=sparse_collate_fn)
    
    batch = next(iter(loader))
    coords = batch['coords']
    features = batch['features']
    
    batch_size = 2
    spatial_shape = [512, 512]
    
    print("Initializing Model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = SparseUNetStem(in_channels=3, base_channels=16).to(device)
    
    # Create SparseConvTensor
    sparse_input = create_sparse_tensor(
        coords.to(device), 
        features.to(device), 
        spatial_shape, 
        batch_size
    )
    
    print(f"Input Sparse Tensor Shape: {sparse_input.features.shape}")
    
    print("Forward pass...")
    out = model(sparse_input)
    
    print(f"Output Sparse Tensor Shape: {out.features.shape}")
    print(f"Output Indices Shape: {out.indices.shape}")
    print(f"Output Spatial Shape: {out.spatial_shape}")
    
    if out.spatial_shape == [512, 512]:
        print("\nModel Verification: SUCCESS")
    else:
        print("\nModel Verification: FAILED (Unexpected spatial shape)")

if __name__ == "__main__":
    test_model()
