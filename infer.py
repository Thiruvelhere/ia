import argparse
import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from utils import UNet

def infer(image_path, model_path="models/best_model.pth", image_size=(256, 256)):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Model
    model = UNet(in_channels=3, out_channels=1).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model from {model_path}. Did you train it first?")
        print(e)
        return

    model.eval()

    # Load and preprocess image
    original_image = Image.open(image_path).convert("RGB")
    original_size = original_image.size # (width, height)
    
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor()
    ])
    
    input_tensor = transform(original_image).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        output = model(input_tensor)
        prob_mask = torch.sigmoid(output).squeeze().cpu().numpy()
        
    # Resize mask back to original image size
    prob_mask_resized = cv2.resize(prob_mask, original_size, interpolation=cv2.INTER_LINEAR)
    
    # Binarize mask
    threshold = 0.5
    binary_mask = (prob_mask_resized > threshold).astype(np.uint8)
    
    # Calculate confidence score (average probability of predicted defect pixels)
    defect_pixels = prob_mask_resized[binary_mask == 1]
    confidence = np.mean(defect_pixels) if len(defect_pixels) > 0 else 0.0
    
    print(f"Defect detected: {'Yes' if len(defect_pixels) > 0 else 'No'}")
    if len(defect_pixels) > 0:
        print(f"Average Confidence on Defect: {confidence:.2f}")

    # Overlay mask on original image (Red color)
    orig_np = np.array(original_image)
    overlay = orig_np.copy()
    
    # Add red to defect regions
    overlay[binary_mask == 1] = [255, 0, 0]
    
    # Blend images
    alpha = 0.5
    blended = cv2.addWeighted(overlay, alpha, orig_np, 1 - alpha, 0)

    # Plot results
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(orig_np)
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("Predicted Mask")
    plt.imshow(prob_mask_resized, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title(f"Overlay (Conf: {confidence:.2f})")
    plt.imshow(blended)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Infer defect mask on a single image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--model", type=str, default="models/best_model.pth", help="Path to trained model")
    args = parser.parse_args()
    
    infer(args.image, args.model)
