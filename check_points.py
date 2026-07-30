from data_utils import FloorPlanDataset
import numpy as np

ds = FloorPlanDataset(base_dir='dataset')
counts = []
for i in range(min(10, len(ds))):
    item = ds[i]
    counts.append(item['coords'].shape[0])

print(f"Average points per image (sample of 10): {np.mean(counts)}")
print(f"Max points in sample: {np.max(counts)}")
print(f"Min points in sample: {np.min(counts)}")
