import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from utils import KolektorDataset, UNet, calculate_iou, calculate_dice

def train():
    # Hyperparameters
    batch_size = 4
    learning_rate = 1e-4
    epochs = 5
    dataset_dir = "train" # the directory containing train images
    image_size = (256, 256)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset & DataLoader
    print("Loading dataset...")
    full_dataset = KolektorDataset(root_dir=dataset_dir, image_size=image_size)
    
    # 80/20 train/val split
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Model, Loss, Optimizer
    model = UNet(in_channels=3, out_channels=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Make models directory if not exists
    os.makedirs("models", exist_ok=True)
    best_val_loss = float('inf')

    # Training Loop
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for images, masks in loop:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward
            predictions = model(images)
            loss = criterion(predictions, masks)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        train_loss /= len(train_loader)
        
        # Validation Loop
        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        val_dice = 0.0
        
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                images = images.to(device)
                masks = masks.to(device)
                
                predictions = model(images)
                loss = criterion(predictions, masks)
                
                val_loss += loss.item()
                val_iou += calculate_iou(predictions, masks).item()
                val_dice += calculate_dice(predictions, masks).item()
                
        val_loss /= len(val_loader)
        val_iou /= len(val_loader)
        val_dice /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f} | Val Dice: {val_dice:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/best_model.pth")
            print("=> Saved new best model")
            
        print("-" * 50)

    print("Training Complete!")

if __name__ == "__main__":
    train()
