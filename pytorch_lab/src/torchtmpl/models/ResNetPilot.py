import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class PilotNetResNet9Ch(nn.Module):
    def __init__(self, pretrained=True):
        super(PilotNetResNet9Ch, self).__init__()
        
        # Feature Extraction (ResNet18)
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        
        # On Modifie la premiere couche pour 9 canaux (3 images * 3 canaux)
        # On remplace directement le conv1 original
        # Pour conserver les connaissances pré-entraînées, nous copions les poids 3 fois (ou les moyennons)

        old_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(9, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Copie des poids
        with torch.no_grad():
            self.backbone.conv1.weight[:, :3] = old_conv.weight
            self.backbone.conv1.weight[:, 3:6] = old_conv.weight
            self.backbone.conv1.weight[:, 6:] = old_conv.weight
            
        # On enleve la couche FC originale
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity() 
        
        # Regression Tete 
        self.regression = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)
        )

    def forward(self, left, center, right):
        # (B, 3, 128, 128) x 3 -> (B, 9, 128, 128)
        x = torch.cat([left, center, right], dim=1)
        
        # CNN Feature Extraction
        features = self.backbone(x) # (B, 512)
        
        # Regression
        output = self.regression(features)
        return output
