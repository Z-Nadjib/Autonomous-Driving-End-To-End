# coding: utf-8

# Standard imports
import logging

# External imports
import torch

# Local imports
from . import build_model



def test_resnet_pilot():
    logging.info("Testing PilotNetResNet9Ch...")
    cfg = {"class": "PilotNetResNet9Ch"}
    # 3 cameras, each (3, 128, 128)
    left = torch.randn(2, 3, 128, 128)
    center = torch.randn(2, 3, 128, 128)
    right = torch.randn(2, 3, 128, 128)
    
    model = build_model(cfg)
    output = model(left, center, right)
    print(f"PilotNetResNet9Ch Output shape: {output.shape}")
    assert output.shape == (2, 1)

def test_resnet_transformer():
    logging.info("Testing PilotNetTransformer...")
    cfg = {"class": "PilotNetTransformer"}
    left = torch.randn(2, 3, 128, 128)
    center = torch.randn(2, 3, 128, 128)
    right = torch.randn(2, 3, 128, 128)
    
    model = build_model(cfg)
    output = model(left, center, right)
    print(f"PilotNetTransformer Output shape: {output.shape}")
    assert output.shape == (2, 1)

def test_multicam_transformer():
    logging.info("Testing MultiCameraTransformerModel...")
    cfg = {"class": "MultiCameraTransformerModel"}
    left = torch.randn(2, 3, 128, 128)
    center = torch.randn(2, 3, 128, 128)
    right = torch.randn(2, 3, 128, 128)
    
    model = build_model(cfg)
    output = model(left, center, right)
    print(f"MultiCameraTransformerModel Output shape: {output.shape}")
    assert output.shape == (2, 1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_resnet_pilot()
    test_resnet_transformer()
    test_multicam_transformer()
