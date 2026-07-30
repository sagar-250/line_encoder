import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv, knn_graph

class DualGraphTransformer(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_classes=6, k_neighbors=8, max_nodes=40000):
        super().__init__()
        self.k_neighbors = k_neighbors
        self.max_nodes = max_nodes
        
        self.bottleneck = nn.Linear(in_channels, hidden_channels)
        self.semantic_head = nn.Linear(hidden_channels, out_classes)
        
        self.primal_conv = SAGEConv(hidden_channels, hidden_channels)
        self.dual_conv = SAGEConv(hidden_channels, hidden_channels)
        self.fusion_conv = SAGEConv(hidden_channels * 2, hidden_channels)
        
        self.final_classifier = nn.Linear(hidden_channels, out_classes)
        
    def forward(self, sparse_features, sparse_indices):
        num_total_points = sparse_features.size(0)
        
        # 1. Bottleneck
        x_full = self.bottleneck(sparse_features)
        
        # 2. Point Sampling for Memory Efficiency
        # If we have too many points, sample a subset for the Graph reasoning
        if num_total_points > self.max_nodes:
            sample_idx = torch.randperm(num_total_points, device=sparse_features.device)[:self.max_nodes]
            x_sampled = x_full[sample_idx]
            indices_sampled = sparse_indices[sample_idx]
        else:
            sample_idx = None
            x_sampled = x_full
            indices_sampled = sparse_indices

        batch_idx = indices_sampled[:, 0].long()
        coords = indices_sampled[:, 1:].float()
        
        # 3. Spatial Graph Construction on Sampled Points
        edge_index = knn_graph(coords, k=self.k_neighbors, batch=batch_idx, loop=True)
        
        # 4. Initial Semantic Prediction
        initial_logits_sampled = self.semantic_head(x_sampled)
        probs = torch.softmax(initial_logits_sampled, dim=-1)
        
        primal_prob = probs[:, 2] + probs[:, 3] + probs[:, 4]
        dual_prob = probs[:, 1] + probs[:, 5]
        
        primal_features = x_sampled * primal_prob.unsqueeze(-1)
        dual_features = x_sampled * dual_prob.unsqueeze(-1)
        
        # 5. Graph Processing
        primal_out = self.primal_conv(primal_features, edge_index)
        dual_out = self.dual_conv(dual_features, edge_index)
        
        # 6. Fusion
        fused_features = torch.cat([primal_out, dual_out], dim=-1)
        fused_out = self.fusion_conv(fused_features, edge_index)
        
        # 7. Final Classification & Mapping back to Full Resolution
        if sample_idx is not None:
            # For sampled points, we have refined features
            final_logits_sampled = self.final_classifier(fused_out)
            
            # For the rest of the points, we use the bottleneck features (initial guess)
            # This ensures we have a prediction for EVERY pixel
            final_logits = self.semantic_head(x_full) 
            final_logits[sample_idx] = final_logits_sampled
            
            initial_logits = self.semantic_head(x_full)
        else:
            final_logits = self.final_classifier(fused_out)
            initial_logits = initial_logits_sampled
            
        return final_logits, initial_logits
