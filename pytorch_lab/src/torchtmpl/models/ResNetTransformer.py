import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class PilotNetTransformer(nn.Module):
    def __init__(self, d_model=256, nhead=4, num_layers=2, dropout=0.1):
        super(PilotNetTransformer, self).__init__()
        
        # Feature Extraction (ResNet18)
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        # On Modifie la premiere couche pour 9 canaux (3 images * 3 canaux)
        # On remplace directement le conv1 original
        # Pour conserver les connaissances pré-entraînées, nous copions les poids 3 fois (ou les moyennons)

        resnet.conv1 = nn.Conv2d(9, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # On supprime les dernières couches (fc et avgpool) pour conserver les caractéristiques spatiales
        # Resnet 18 downsamples par 32. 128x128 -> 4x4 feature map
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        # Adaptation Layer (512 -> d_model)
        self.adapter = nn.Conv2d(512, d_model, kernel_size=1) 
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Regression Tete
        self.fc = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, left, center, right):
        # (B, 3, 128, 128) x 3 -> (B, 9, 128, 128)
        x = torch.cat([left, center, right], dim=1) 
        
        # CNN Feature Extraction
        features = self.backbone(x) # (B, 512, 4, 4)
        
        # Adapte la dimension (B, 512, 4, 4) -> (B, 256, 4, 4)
        features = self.adapter(features)
        
        # Flatten spatial dimensions -> Sequence
        B, C, H, W = features.shape
        # (B, 16, 256)
        x_seq = features.view(B, C, -1).permute(0, 2, 1)
               
        # Transformer Encoder
        x_trans = self.transformer_encoder(x_seq) # (B, 16, 256)
        
        # Global Pooling (moyenne) (B, 256)
        x_pool = x_trans.mean(dim=1) 
        
        output = self.fc(x_pool)
        return output


