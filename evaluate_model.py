"""
Evaluation script for the trained baseball model.
This script loads a pre-trained model and can be used to:
- Evaluate performance on new videos
- Make predictions on individual frames
- Visualize detections
"""

import torch
import torch.nn as nn
import cv2
from torchvision import transforms
import os


class SimpleBaseballCNN(nn.Module):
    """Simple CNN for baseball tracking"""
    
    def __init__(self):
        super(SimpleBaseballCNN, self).__init__()
        
        # Feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Bounding box regression head
        self.bbox_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 4)  # Output: x1, y1, x2, y2
        )
        
        # Classification head (ball detection)
        self.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2)  # Output: has_ball, no_ball
        )
    
    def forward(self, x):
        features = self.features(x)
        bbox = self.bbox_head(features)
        classification = self.class_head(features)
        return bbox, classification


def load_model(model_path="baseball_model.pt", device=None):
    """Load the trained model from checkpoint"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading model from {model_path}")
    model = SimpleBaseballCNN().to(device)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model loaded successfully!")
    
    return model, device


def predict_frame(model, frame_bgr, device, transform=None):
    """
    Make prediction on a single frame
    
    Args:
        model: Trained model
        frame_bgr: OpenCV frame (BGR format)
        device: torch device
        transform: Optional transforms to apply
    
    Returns:
        bbox: Predicted bounding box [x1, y1, x2, y2]
        has_ball: Confidence that ball is present
        frame_resized: Resized frame used for prediction
    """
    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    
    # Convert to tensor
    frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float()
    
    # Apply transforms if provided
    if transform:
        frame_tensor = transform(frame_tensor)
    else:
        # Default resize to 224x224
        frame_tensor = torch.nn.functional.interpolate(
            frame_tensor.unsqueeze(0), 
            size=(224, 224), 
            mode='bilinear'
        ).squeeze(0)
    
    # Add batch dimension
    frame_tensor = frame_tensor.unsqueeze(0).to(device)
    
    # Get original dimensions for scaling back
    h, w = frame_bgr.shape[:2]
    
    with torch.no_grad():
        bbox_pred, class_pred = model(frame_tensor)
    
    # Convert to numpy and get predictions
    bbox = bbox_pred[0].cpu().numpy()
    class_probs = torch.softmax(class_pred[0], dim=0).cpu().numpy()
    
    has_ball_confidence = class_probs[1]  # Confidence for "has ball" class
    
    return bbox, has_ball_confidence


def evaluate_video(model, video_path, device, output_path=None, frame_rate=2):
    """
    Run model on entire video and optionally save output
    
    Args:
        model: Trained model
        video_path: Path to video file
        device: torch device
        output_path: Optional path to save annotated video
        frame_rate: Only process every nth frame
    
    Returns:
        predictions: List of predictions for each frame
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Setup video writer if output is requested
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    predictions = []
    frame_count = 0
    processed_count = 0
    
    print(f"Processing video: {video_path}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_rate == 0:
            bbox, confidence = predict_frame(model, frame, device)
            
            predictions.append({
                "frame": frame_count,
                "bbox": bbox,
                "confidence": confidence
            })
            
            # Draw on frame if saving
            if writer:
                frame_copy = frame.copy()
                if confidence > 0.5:  # Only draw if confident
                    # Scale bbox back to original frame size
                    x1 = int(bbox[0] * width / 224)
                    y1 = int(bbox[1] * height / 224)
                    x2 = int(bbox[2] * width / 224)
                    y2 = int(bbox[3] * height / 224)
                    
                    cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame_copy, f"Conf: {confidence:.2f}", 
                               (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.5, (0, 255, 0), 2)
                
                writer.write(frame_copy)
            
            processed_count += 1
            if processed_count % 100 == 0:
                print(f"  Processed {processed_count} frames...")
        
        frame_count += 1
    
    cap.release()
    if writer:
        writer.release()
        print(f"Output video saved to: {output_path}")
    
    print(f"Total frames processed: {processed_count}")
    return predictions


if __name__ == "__main__":
    # Load model
    model, device = load_model("baseball_model.pt")
    
    # Example: Evaluate on a single video
    video_path = r"C:\Users\njrav\Downloads\Baseball Videos\IMG_0085.mov"
    
    # Check if video exists before processing
    if os.path.exists(video_path):
        predictions = evaluate_video(
            model, 
            video_path, 
            device,
            output_path="output_annotated.mp4",
            frame_rate=2
        )
        
        print(f"\nEvaluation complete! Generated {len(predictions)} predictions.")
        print(f"Annotated video saved to: output_annotated.mp4")
    else:
        print(f"Video not found: {video_path}")
        print("Please update the video_path in this script.")
