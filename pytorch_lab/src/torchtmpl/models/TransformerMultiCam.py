import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


class MultiCameraTransformerModel(nn.Module):
    def __init__(self, d_model=256, nhead=4, num_layers=2, dropout=0.1):
        super(MultiCameraTransformerModel, self).__init__()
        

        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # On retire la tete de classification
        self.backbone.fc = nn.Identity() 
        
        # 2. Camera Tokenization
        # ResNet18 fait sortir 512 dims apres GAP
        self.projection = nn.Linear(512, d_model)
        
        # Positional Embeddings pour les 3 caméras (Left, Center, Right)
        self.camera_embed = nn.Embedding(3, d_model)
        
        # Transformer (Inter-Camera Attention only)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Regression Tete 
        self.regressor = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
    def forward(self, left, center, right):
        B = left.shape[0]
        
        # Combination des images distinctes pour passage dans le backbone
        # Inputs: (B, 3, H, W) chacun
        # Stack: (B, 3, 3, H, W) dim 1 est l'index de la caméra
        # View: (B*3, 3, H, W) on passe dans le CNN
        x = torch.stack([left, center, right], dim=1).view(-1, 3, 128, 128)
        
        # Feature Extraction (B*3, 512)
        features = self.backbone(x)
        
        # Reshape (B, 3, 512)
        features = features.view(B, 3, -1) 
        
        # Projection dans le model (B, 3, 512) to (B, 3, 256) 
        tokens = self.projection(features)
        
        # Ajout des Embeddings de position des cameras
        # Creation indices [0, 1, 2] pour chaque batch
        cam_ids = torch.arange(3, device=left.device).unsqueeze(0).expand(B, -1) # (B, 3)
        tokens = tokens + self.camera_embed(cam_ids)
        
        # Transformer Interaction inter-Camera 
        # (B, 3, 256) -> (B, 3, 256)
        out_trans = self.transformer(tokens) 
        
        # Pooling Moyen 
        out_fused = out_trans.mean(dim=1) # (B, 256)
        
        # Regression
        output = self.regressor(out_fused)
        return output
