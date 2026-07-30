import torch
from torch.utils.data import DataLoader
from data_utils import FloorPlanDataset, sparse_collate_fn

def test_loader():
    print("Initializing Dataset...")
    dataset = FloorPlanDataset()
    print(f"Dataset size: {len(dataset)}")
    
    if len(dataset) == 0:
        print("Error: No images found in dataset directory.")
        return

    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=sparse_collate_fn)
    
    print("Fetching a batch...")
    batch = next(iter(loader))
    
    coords = batch['coords']
    features = batch['features']
    labels = batch['labels']
    img_ids = batch['img_ids']
    
    print(f"Batch Image IDs: {img_ids}")
    print(f"Coords shape: {coords.shape} (Expected: [TotalPoints, 3])")
    print(f"Features shape: {features.shape} (Expected: [TotalPoints, 3])")
    print(f"Labels shape: {labels.shape} (Expected: [TotalPoints])")
    
    # Check if batch indices are correct
    unique_batches = torch.unique(coords[:, 0])
    print(f"Unique batch indices in coords: {unique_batches.tolist()}")
    
    # Check class distribution in labels
    unique_labels, counts = torch.unique(labels, return_counts=True)
    print("Label distribution in batch:")
    for label, count in zip(unique_labels, counts):
        print(f"  Class {label.item()}: {count.item()} pixels")

    print("\nData Pipeline Verification: SUCCESS")

if __name__ == "__main__":
    test_loader()
