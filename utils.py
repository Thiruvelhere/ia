import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class KolektorDataset(Dataset):
    """
    Dataset class for KolektorSDD2 dataset.
    Loads image pairs: image and corresponding mask (_GT.png).
    """
    def __init__(self, root_dir, image_size=(256, 256)):
        self.root_dir = root_dir
        self.image_size = image_size
        
        # Find all images that are NOT _GT.png
        self.image_paths = sorted([p for p in glob.glob(os.path.join(root_dir, "*.png")) if "_GT" not in p])
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(), # Converts to [0, 1]
        ])
        
        self.mask_transform = transforms.Compose([
            transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # Mask path has _GT
        mask_path = img_path.replace(".png", "_GT.png")
        
        # Open image and convert to RGB
        image = Image.open(img_path).convert("RGB")
        
        # Open mask and convert to grayscale
        mask = Image.open(mask_path).convert("L")
        
        # Apply transforms
        image = self.transform(image)
        mask = self.mask_transform(mask)
        
        # Binarize mask just in case (e.g., from resizing artifacts)
        mask = (mask > 0.5).float()
        
        return image, mask

# Double convolution block for U-Net
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    """
    Standard PyTorch U-Net implementation.
    """
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(UNet, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Down part of UNet
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Up part of UNet
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2)
            )
            self.ups.append(DoubleConv(feature*2, feature))

        self.bottleneck = DoubleConv(features[-1], features[-1]*2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx//2]

            if x.shape != skip_connection.shape:
                import torchvision.transforms.functional as TF
                x = TF.resize(x, size=skip_connection.shape[2:])

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx+1](concat_skip)

        return self.final_conv(x)

def calculate_iou(preds, labels, threshold=0.5):
    """Calculate Intersection over Union (IoU) metric."""
    preds = (torch.sigmoid(preds) > threshold).float()
    intersection = (preds * labels).sum()
    union = preds.sum() + labels.sum() - intersection
    
    if union == 0:
        return torch.tensor(1.0) if preds.sum() == 0 and labels.sum() == 0 else torch.tensor(0.0)
    return intersection / union

def calculate_dice(preds, labels, threshold=0.5):
    """Calculate Dice Coefficient metric."""
    preds = (torch.sigmoid(preds) > threshold).float()
    intersection = (preds * labels).sum()
    
    if preds.sum() + labels.sum() == 0:
        return torch.tensor(1.0)
    return (2. * intersection) / (preds.sum() + labels.sum())
