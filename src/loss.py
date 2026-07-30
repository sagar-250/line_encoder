import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits shape: [N, C], targets shape: [N]
        probs = torch.softmax(logits, dim=-1)
        
        # Convert targets to one-hot: [N, C]
        targets_one_hot = F.one_hot(targets, num_classes=probs.shape[1]).float()
        
        # Calculate Dice per class (ignore background if desired, but we calculate for all)
        intersection = torch.sum(probs * targets_one_hot, dim=0)
        cardinality = torch.sum(probs + targets_one_hot, dim=0)
        
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        
        # Return 1 - mean(dice_score)
        return 1. - dice_score.mean()

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.alpha = alpha # Tensor of weights per class [C]

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

class SSGTLoss(nn.Module):
    def __init__(self, class_weights=None, lambda_final=1.0, lambda_initial=0.5, lambda_overlap=0.1, lambda_dice=0.5):
        super().__init__()
        self.focal = FocalLoss(alpha=class_weights, gamma=2.0)
        self.dice = DiceLoss()
        self.lambda_final = lambda_final
        self.lambda_initial = lambda_initial
        self.lambda_overlap = lambda_overlap
        self.lambda_dice = lambda_dice
        
    def forward(self, final_logits, initial_logits, targets):
        # 1. Main Focal Loss (on refined features)
        loss_focal_final = self.focal(final_logits, targets)
        
        # 2. Main Dice Loss (forces continuity of shapes like doors/windows)
        loss_dice_final = self.dice(final_logits, targets)
        
        # Combined Final Loss
        loss_final = loss_focal_final + (self.lambda_dice * loss_dice_final)
        
        # 3. Auxiliary Loss (on initial features for soft-assignment)
        loss_initial = self.focal(initial_logits, targets)
        
        # 4. Topological Overlap Penalty
        # Encourage clean separation between Primal (Structural) and Dual (Spatial)
        # 0: BG, 1: Room, 2: Wall, 3: Door, 4: Window, 5: Kitchen, 6: Bathroom
        probs = torch.softmax(initial_logits, dim=-1)
        # Primal: Structural elements (Wall, Door, Window)
        primal_prob = probs[:, 2] + probs[:, 3] + probs[:, 4]
        # Dual: Spatial elements (Room, Kitchen, Bathroom)
        dual_prob = probs[:, 1] + probs[:, 5] + probs[:, 6]
        
        # Minimize intersection of primal and dual probabilities
        loss_overlap = (primal_prob * dual_prob).mean()
        
        total_loss = (self.lambda_final * loss_final) + \
                     (self.lambda_initial * loss_initial) + \
                     (self.lambda_overlap * loss_overlap)
                     
        return total_loss, {
            'loss_final': loss_final.item(),
            'loss_initial': loss_initial.item(),
            'loss_overlap': loss_overlap.item(),
            'loss_dice': loss_dice_final.item()
        }
