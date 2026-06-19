import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from utils import UNet

def run_webcam(model_path="models/best_model.pth", image_size=(256, 256)):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} (Note: CPU is fully supported for webcam mode)")

    # Load Model
    model = UNet(in_channels=3, out_channels=1).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model from {model_path}. Please train the model first.")
        print(e)
        return

    model.eval()

    # Transformation
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor()
    ])

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting webcam... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Convert frame from BGR (OpenCV) to RGB (PIL/PyTorch)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        # Preprocess
        input_tensor = transform(pil_image).unsqueeze(0).to(device)

        # Inference
        with torch.no_grad():
            output = model(input_tensor)
            prob_mask = torch.sigmoid(output).squeeze().cpu().numpy()

        # Resize mask to original frame size
        h, w = frame.shape[:2]
        prob_mask_resized = cv2.resize(prob_mask, (w, h), interpolation=cv2.INTER_LINEAR)

        # Binarize mask
        threshold = 0.5
        binary_mask = (prob_mask_resized > threshold).astype(np.uint8)

        # Overlay mask (Red color)
        overlay = frame.copy()
        overlay[binary_mask == 1] = [0, 0, 255] # BGR format in OpenCV -> [B, G, R] = Red

        # Calculate confidence
        defect_pixels = prob_mask_resized[binary_mask == 1]
        confidence = np.mean(defect_pixels) if len(defect_pixels) > 0 else 0.0

        # Blend
        alpha = 0.6
        blended = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        # Add text for status
        text = f"Defect: {'YES' if len(defect_pixels) > 0 else 'NO'}"
        color = (0, 0, 255) if len(defect_pixels) > 0 else (0, 255, 0) # Red if defect, Green if no defect
        cv2.putText(blended, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        if len(defect_pixels) > 0:
             cv2.putText(blended, f"Conf: {confidence:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # Display
        cv2.imshow('Industrial Defect Detection Demo', blended)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_webcam()
