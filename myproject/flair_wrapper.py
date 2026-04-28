"""
FLAIR Vision Model Wrapper
Adds forward_inter() method to extract intermediate features for distillation
"""

import torch
import torch.nn as nn


def add_forward_inter_to_flair(flair_model):
    """
    Monkey-patch FLAIR vision model to add forward_inter() method
    This extracts intermediate layer features for distillation
    
    Args:
        flair_model: FLAIRModel instance
    """
    original_forward = flair_model.vision_model.forward
    
    def forward_inter(self, images):
        """
        Forward pass that returns both final and layer4 intermediate features
        
        Args:
            images: (batch, 3, 512, 512)
        Returns:
            final_features: (batch, 512) - final projected features
            layer4_features: (batch, 2048) - ResNet layer4 features before projection
        """
        # Access the ResNet backbone (FLAIR wraps a ResNet in self.model)
        resnet = self.model
        
        # Forward through ResNet layers
        x = resnet.conv1(images)
        x = resnet.bn1(x)
        x = resnet.relu(x)
        x = resnet.maxpool(x)
        
        x = resnet.layer1(x)
        x = resnet.layer2(x)
        x = resnet.layer3(x)
        x = resnet.layer4(x)  # (batch, 2048, H, W) - This is what we need!
        
        # Pool and flatten to get layer4 features
        layer4_features = resnet.avgpool(x)  # (batch, 2048, 1, 1)
        layer4_features = torch.flatten(layer4_features, 1)  # (batch, 2048)
        
        # Apply FLAIR's projection head to get final features
        final_features = self.projection_head_vision(layer4_features)  # (batch, 512)
        
        return final_features, layer4_features
    
    # Add the method to the vision model
    flair_model.vision_model.forward_inter = forward_inter.__get__(flair_model.vision_model, flair_model.vision_model.__class__)
    
    return flair_model


if __name__ == "__main__":
    from flair import FLAIRModel
    
    print("Testing FLAIR forward_inter wrapper...")
    
    # Create FLAIR model
    flair_model = FLAIRModel(from_checkpoint=True)
    
    # Add forward_inter method
    flair_model = add_forward_inter_to_flair(flair_model)
    
    # Test
    dummy_images = torch.randn(2, 3, 512, 512)
    
    print("\nTesting forward_inter...")
    final_features, layer4_features = flair_model.vision_model.forward_inter(dummy_images)
    
    print(f"✅ forward_inter works!")
    print(f"   Final features: {final_features.shape}")
    print(f"   Layer4 features: {layer4_features.shape}")
    
    # Verify regular forward still works
    print("\nTesting regular forward...")
    regular_features = flair_model.vision_model(dummy_images)
    print(f"✅ Regular forward works!")
    print(f"   Features: {regular_features.shape}")
    
    # Check if they match
    print(f"\n✅ Final features match: {torch.allclose(final_features, regular_features, atol=1e-5)}")
