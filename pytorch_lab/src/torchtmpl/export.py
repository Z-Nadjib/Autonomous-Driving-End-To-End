# coding: utf-8

# Imports standards
import logging
import sys
import os
import argparse

# Imports externes
import torch
import yaml

# Imports locaux
from . import models

def export_to_onnx(config_path, checkpoint_path, output_path):
    # Chargement de la config
    logging.info(f"Chargement de la configuration depuis {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cpu") # L'export est souvent plus stable sur CPU pour eviter les constantes liees au GPU
    
    # Construction du mdoele
    logging.info(f"Construction du modele : {config['model']['class']}")
    model = models.build_model(config['model'])
    
    # Chargement des poids
    logging.info(f"Chargement des poids depuis {checkpoint_path}")
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        logging.error(f"Fichier de checkpoint introuvable : {checkpoint_path}")
        sys.exit(1)
        
    model.to(device)
    model.eval()
    
    # Creation d'une entree factice (Dummy Input) pour tracer le graphe
    # On prend 128x128 par defaut comme dans data.py
    H, W = 128, 128 
    dummy_input = (
        torch.randn(1, 3, H, W).to(device),
        torch.randn(1, 3, H, W).to(device),
        torch.randn(1, 3, H, W).to(device)
    )
    
    # Export vers ONNX
    logging.info(f"Export en cours vers {output_path}...")
    
    # On nomme les entrees 'left', 'forward', 'right' pour que ca soit clair
    # La signature du forward du modele attend bien (left, center, right)
    
    torch.onnx.export(
        model, 
        dummy_input, 
        output_path,
        input_names=['left', 'forward', 'right'],
        output_names=['steering'],
        opset_version=13,
        dynamic_axes={
            'left': {0: 'batch'}, 
            'forward': {0: 'batch'}, 
            'right': {0: 'batch'},
            'steering': {0: 'batch'}
        }
    )
    
    logging.info("Modele exporte avec succes.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    
    if len(sys.argv) != 4:
        print("Usage: python3 -m src.torchtmpl.export <config.yaml> <checkpoint.pt> <output.onnx>")
        sys.exit(1)
        
    config_path = sys.argv[1]
    checkpoint_path = sys.argv[2]
    output_path = sys.argv[3]
    
    export_to_onnx(config_path, checkpoint_path, output_path)
