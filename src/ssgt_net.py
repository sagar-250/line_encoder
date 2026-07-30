import torch
import torch.nn as nn
from model import SparseUNetStem, create_sparse_tensor
from graph_model import DualGraphTransformer

class SSGTNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=32, out_classes=7, max_nodes=40000):
        super().__init__()
        
        # Phase 2: Sparse Convolutional Stem
        self.stem = SparseUNetStem(in_channels=in_channels, base_channels=base_channels)
        
        # Phase 3: Dual-Graph Construction & Transformer Module
        self.graph_transformer = DualGraphTransformer(
            in_channels=base_channels, 
            hidden_channels=base_channels,
            out_classes=out_classes,
            k_neighbors=4,
            max_nodes=max_nodes
        )
        
    def forward(self, coords, features, spatial_shape, batch_size):
        # 1. Create Sparse Tensor
        sparse_input = create_sparse_tensor(coords, features, spatial_shape, batch_size)
        
        # 2. Extract high-resolution sparse features
        sparse_out = self.stem(sparse_input)
        
        # 3. Apply Dual-Graph Transformer
        final_logits, initial_logits = self.graph_transformer(
            sparse_features=sparse_out.features,
            sparse_indices=sparse_out.indices
        )
        
        return final_logits, initial_logits
