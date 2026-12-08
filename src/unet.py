from typing import Any

import torch
import torch.nn as nn

class DoubleConv(nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    
    # Two consecutive 3x3 convolutions
    # padding is set to 1 to preserve image dimensions
    self.layers = nn.Sequential(
      nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
      nn.ReLU(inplace=True),
      
      nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
      nn.ReLU(inplace=True),
    )
    
  def forward(self, x):
    # Apply convolutions to the input tensor
    return self.layers(x)
    
class Encoder(nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    
    # Max pooling reduces height and width by a factor of 2
    self.layers = nn.Sequential(
      nn.MaxPool2d(kernel_size=2),
      DoubleConv(in_channels, out_channels)
    )
  
  def forward(self, x):
    return self.layers(x)
  
class Decoder(nn.Module):
  def __init__(self, in_channels, skip_channels, out_channels):
    super().__init__()
    
    # Upsampling doubles the spacial dimensions
    self.upsample = nn.Upsample(
      scale_factor=2,
      mode='bilinear',
      align_corners=False
    )
    
    # After upsampling we concat the decoder features with the features from the encoder
    # we add the channel counts together
    self.conv = DoubleConv(
      in_channels + skip_channels,
      out_channels
    )
    
  def forward(self, x, skip):
    # double the dimensions of the feature map
    x = self.upsample(x)
    
    # skip connection from encoder to decoder
    # combine decoder features with high-res encoder features
    # the concatenation is done along the channel dimension (dim=1)
    x = torch.cat([skip, x], dim=1)
    
    # process combined features using 2 convolutions
    return self.conv(x)
  
  
class UNet(nn.Module):
  def __init__(self, in_channels=1, out_channels=1):
    super().__init__()
    
    # Encoder
    self.inc = DoubleConv(in_channels, 64)
    self.down1 = Encoder(64, 128)
    self.down2 = Encoder(128, 256)
    self.down3 = Encoder(256, 512)
    
    # Bottleneck
    self.down4 = Encoder(512, 1024)
    
    # Decoder
    self.up1 = Decoder(1024, 512, 512)
    self.up2 = Decoder(512, 256, 256)
    self.up3 = Decoder(256, 128, 128)
    self.up4 = Decoder(128, 64, 64)
    
    self.outc = nn.Conv2d(64, out_channels, kernel_size=1)
    
    
  def forward(self, x):
    # Encoder
    x1 = self.inc(x)
    x2 = self.down1(x1)
    x3 = self.down2(x2)
    x4 = self.down3(x3)
    
    # Bottleneck
    x5 = self.down4(x4)
    
    # Decoder
    x = self.up1(x5, x4)
    x = self.up2(x, x3)
    x = self.up3(x, x2)
    x = self.up4(x, x1)
    
    return self.outc(x)