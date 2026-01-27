# coding: utf-8

# External imports
import torch

# Local imports
# Local imports
from .ResNetPilot import PilotNetResNet9Ch
from .ResNetTransformer import PilotNetTransformer
from .TransformerMultiCam import MultiCameraTransformerModel


def build_model(cfg):
    """
    Construire le Model En se Basant sur le fichier de configuration
    """
    cls_name = cfg['class']
    
    # Regression Models
    if cls_name == "PilotNetResNet9Ch":
        # Options: pretrained
        return PilotNetResNet9Ch(
            pretrained=cfg.get('pretrained', True)
        )
        
    elif cls_name == "PilotNetTransformer":
        # Options: d_model, nhead, num_layers, dropout
        return PilotNetTransformer(
            d_model=cfg.get('d_model', 256),
            nhead=cfg.get('nhead', 4),
            num_layers=cfg.get('num_layers', 2),
            dropout=cfg.get('dropout', 0.1)
        )
        
    elif cls_name == "MultiCameraTransformerModel":
         # Options: d_model, nhead, num_layers, dropout
        return MultiCameraTransformerModel(
            d_model=cfg.get('d_model', 256),
            nhead=cfg.get('nhead', 4),
            num_layers=cfg.get('num_layers', 2),
            dropout=cfg.get('dropout', 0.1)
        )
        
    else:
        # Legacy / Classification Models
        return eval(f"{cls_name}(cfg)")
