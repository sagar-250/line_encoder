import torch
import torch.nn as nn
import spconv.pytorch as spconv

class SparseBasicBlock(spconv.SparseModule):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Standard 3x3
        self.conv1 = spconv.SubMConv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Asymmetric Convolutions for line extraction (Horizontal and Vertical)
        self.conv_h = spconv.SubMConv2d(out_channels, out_channels, kernel_size=(1, 7), padding=(0, 3), bias=False)
        self.conv_v = spconv.SubMConv2d(out_channels, out_channels, kernel_size=(7, 1), padding=(3, 0), bias=False)
        
        # Dilated Convolution for Area/Room extraction (Global Context)
        # Dilation=4 expands the receptive field to "feel" boundaries further away
        self.conv_d = spconv.SubMConv2d(out_channels, out_channels, kernel_size=3, padding=4, dilation=4, bias=False)
        
        self.conv2 = spconv.SubMConv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = spconv.SparseSequential(
                spconv.SubMConv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.relu(out.features))
        
        # Apply specialized kernels: Lines (h,v) + Areas (d)
        out_h = self.conv_h(out)
        out_v = self.conv_v(out)
        out_d = self.conv_d(out)
        
        # Fuse line and area features
        fused_features = out.features + out_h.features + out_v.features + out_d.features
        out = out.replace_feature(fused_features)
        
        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))
        
        if self.downsample is not None:
            identity = self.downsample(identity)
            
        out = out.replace_feature(out.features + identity.features)
        out = out.replace_feature(self.relu(out.features))
        
        return out

class SparseUNetStem(nn.Module):
    def __init__(self, in_channels=3, base_channels=32):
        super().__init__()
        
        self.stem = spconv.SparseSequential(
            spconv.SubMConv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.enc1 = SparseBasicBlock(base_channels, base_channels)
        
        self.down1 = spconv.SparseSequential(
            spconv.SparseConv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1, bias=False, indice_key="down1"),
            nn.BatchNorm1d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        self.enc2 = SparseBasicBlock(base_channels * 2, base_channels * 2)
        
        self.down2 = spconv.SparseSequential(
            spconv.SparseConv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1, bias=False, indice_key="down2"),
            nn.BatchNorm1d(base_channels * 4),
            nn.ReLU(inplace=True)
        )
        self.enc3 = SparseBasicBlock(base_channels * 4, base_channels * 4)
        
        self.down3 = spconv.SparseSequential(
            spconv.SparseConv2d(base_channels * 4, base_channels * 8, kernel_size=3, stride=2, padding=1, bias=False, indice_key="down3"),
            nn.BatchNorm1d(base_channels * 8),
            nn.ReLU(inplace=True)
        )
        self.enc4 = SparseBasicBlock(base_channels * 8, base_channels * 8)
        
        # Decoder (Upsampling) uses Inverse Conv to perfectly recover indices
        self.up4 = spconv.SparseSequential(
            spconv.SparseInverseConv2d(base_channels * 8, base_channels * 4, kernel_size=3, bias=False, indice_key="down3"),
            nn.BatchNorm1d(base_channels * 4),
            nn.ReLU(inplace=True)
        )
        self.dec4 = SparseBasicBlock(base_channels * 8, base_channels * 4)
        
        self.up3 = spconv.SparseSequential(
            spconv.SparseInverseConv2d(base_channels * 4, base_channels * 2, kernel_size=3, bias=False, indice_key="down2"),
            nn.BatchNorm1d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        self.dec3 = SparseBasicBlock(base_channels * 4, base_channels * 2)
        
        self.up2 = spconv.SparseSequential(
            spconv.SparseInverseConv2d(base_channels * 2, base_channels, kernel_size=3, bias=False, indice_key="down1"),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True)
        )
        self.dec2 = SparseBasicBlock(base_channels * 2, base_channels)

    def forward(self, x: spconv.SparseConvTensor):
        # Encoder
        x0 = self.stem(x)
        
        x1 = self.enc1(x0)
        d1 = self.down1(x1)
        
        x2 = self.enc2(d1)
        d2 = self.down2(x2)
        
        x3 = self.enc3(d2)
        d3 = self.down3(x3)
        
        x4 = self.enc4(d3)
        
        # Decoder with skip connections
        u4 = self.up4(x4)
        cat4 = u4.replace_feature(torch.cat([u4.features, x3.features], dim=1))
        out4 = self.dec4(cat4)
        
        u3 = self.up3(out4)
        cat3 = u3.replace_feature(torch.cat([u3.features, x2.features], dim=1))
        out3 = self.dec3(cat3)
        
        u2 = self.up2(out3)
        cat2 = u2.replace_feature(torch.cat([u2.features, x1.features], dim=1))
        out2 = self.dec2(cat2)
        
        return out2

def create_sparse_tensor(coords, features, spatial_shape, batch_size):
    """Utility to create a SparseConvTensor from dataset outputs."""
    return spconv.SparseConvTensor(
        features=features,
        indices=coords,
        spatial_shape=spatial_shape,
        batch_size=batch_size
    )
