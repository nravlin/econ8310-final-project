import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import os
import cv2
import xml.etree.ElementTree as ET

class BaseballDataset(Dataset):
    """
    Custom dataset for Assignment 3:
    - Loads frames from videos in a directory
    - Loads XML bounding boxes
    - Returns (image, target) for PyTorch training
    """

    def __init__(self, video_dir, annotation_dir, frame_rate=3, transform=None):
        self.video_dir = video_dir
        self.annotation_dir = annotation_dir
        self.frame_rate = frame_rate
        self.transform = transform

        # Load all videos and annotations
        self.samples = self._load_all_videos()

    def _get_matching_xml(self, video_filename):
        """Find matching XML file for a video"""
        video_base = os.path.splitext(video_filename)[0].lower()
        
        for xml_file in os.listdir(self.annotation_dir):
            if xml_file.lower().endswith('.xml'):
                xml_base = os.path.splitext(xml_file)[0].lower()
                if video_base in xml_base or xml_base in video_base:
                    return os.path.join(self.annotation_dir, xml_file)
        return None

    def _load_all_videos(self):
        """Load all videos and their annotations"""
        samples = []
        
        video_files = [f for f in os.listdir(self.video_dir) 
                      if f.lower().endswith(('.mp4', '.mov', '.avi'))]
        
        for video_file in video_files:
            video_path = os.path.join(self.video_dir, video_file)
            xml_path = self._get_matching_xml(video_file)
            
            if xml_path is None:
                print(f"Warning: No matching XML for {video_file}")
                continue
            
            frames, frame_ids = self._load_frames(video_path)
            boxes_dict = self._load_annotations(xml_path)
            
            # Create samples
            for idx, frame in enumerate(frames):
                real_id = frame_ids[idx]
                boxes = torch.tensor(boxes_dict.get(real_id, []), dtype=torch.float32)
                
                samples.append({
                    "frame": frame,
                    "boxes": boxes,
                    "labels": torch.ones((len(boxes),), dtype=torch.int64)
                })
        
        if len(samples) == 0:
            raise RuntimeError("No samples loaded! Check video and annotation directories.")
        
        return samples

    def _load_frames(self, video_path):
        """Load frames from a video file"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            return [], []
        
        frames = []
        frame_ids = []
        i = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if i % self.frame_rate == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                tensor = torch.tensor(rgb).permute(2, 0, 1).float()
                frames.append(tensor)
                frame_ids.append(i)

            i += 1

        cap.release()
        return frames, frame_ids

    def _load_annotations(self, xml_path):
        """Load bounding boxes from XML file"""
        tree = ET.parse(xml_path)
        root = tree.getroot()

        frame_boxes = {}

        for track in root.findall("track"):
            for box in track.findall("box"):
                frame_id = int(box.attrib["frame"])
                xtl = float(box.attrib["xtl"])
                ytl = float(box.attrib["ytl"])
                xbr = float(box.attrib["xbr"])
                ybr = float(box.attrib["ybr"])

                if frame_id not in frame_boxes:
                    frame_boxes[frame_id] = []

                frame_boxes[frame_id].append([xtl, ytl, xbr, ybr])

        return frame_boxes

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = sample["frame"]

        if self.transform:
            image = self.transform(image)

        target = {
            "boxes": sample["boxes"],
            "labels": sample["labels"]
        }

        return image, target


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


def custom_collate_fn(batch):
    """Custom collate function to handle variable-length bounding boxes"""
    images = []
    targets = []
    
    for item in batch:
        # item is a tuple of (image, target)
        image, target = item
        images.append(image)
        targets.append(target)
    
    # Stack images (they should all be same size after transforms)
    images = torch.stack(images)
    
    return images, targets


def train_model(video_dir, annotation_dir, epochs=5, batch_size=16, learning_rate=0.001):
    """Train the baseball tracking model"""
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
    ])
    
    # Dataset
    print("Loading dataset...")
    dataset = BaseballDataset(video_dir, annotation_dir, frame_rate=2, transform=transform)
    print(f"Loaded {len(dataset)} samples")
    
    # Split into train and validation
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)
    
    # Model
    model = SimpleBaseballCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Loss functions
    bbox_loss = nn.SmoothL1Loss()
    class_loss = nn.CrossEntropyLoss()
    
    # Training loop
    print("Starting training...")
    for epoch in range(epochs):
        # Train
        model.train()
        train_bbox_loss = 0
        train_class_loss = 0
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            
            # Create target tensors
            batch_bboxes = []
            batch_has_ball = []
            
            for target in targets:
                boxes = target["boxes"].to(device)
                if len(boxes) > 0:
                    # Use first box for simplicity
                    batch_bboxes.append(boxes[0])
                    batch_has_ball.append(1)  # Has ball
                else:
                    # No ball detected
                    batch_bboxes.append(torch.zeros(4, device=device))
                    batch_has_ball.append(0)  # No ball
            
            batch_bboxes = torch.stack(batch_bboxes).to(device)
            batch_has_ball = torch.tensor(batch_has_ball, dtype=torch.long).to(device)
            
            optimizer.zero_grad()
            
            pred_bbox, pred_class = model(images)
            
            loss_bbox = bbox_loss(pred_bbox, batch_bboxes)
            loss_class = class_loss(pred_class, batch_has_ball)
            loss = loss_bbox + loss_class
            
            loss.backward()
            optimizer.step()
            
            train_bbox_loss += loss_bbox.item()
            train_class_loss += loss_class.item()
        
        # Validation
        model.eval()
        val_bbox_loss = 0
        val_class_loss = 0
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                
                batch_bboxes = []
                batch_has_ball = []
                
                for target in targets:
                    boxes = target["boxes"].to(device)
                    if len(boxes) > 0:
                        batch_bboxes.append(boxes[0])
                        batch_has_ball.append(1)
                    else:
                        batch_bboxes.append(torch.zeros(4, device=device))
                        batch_has_ball.append(0)
                
                batch_bboxes = torch.stack(batch_bboxes).to(device)
                batch_has_ball = torch.tensor(batch_has_ball, dtype=torch.long).to(device)
                
                pred_bbox, pred_class = model(images)
                
                loss_bbox = bbox_loss(pred_bbox, batch_bboxes)
                loss_class = class_loss(pred_class, batch_has_ball)
                
                val_bbox_loss += loss_bbox.item()
                val_class_loss += loss_class.item()
        
        avg_train_bbox_loss = train_bbox_loss / len(train_loader)
        avg_train_class_loss = train_class_loss / len(train_loader)
        avg_val_bbox_loss = val_bbox_loss / len(val_loader)
        avg_val_class_loss = val_class_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train - BBox Loss: {avg_train_bbox_loss:.4f}, Class Loss: {avg_train_class_loss:.4f}")
        print(f"  Val   - BBox Loss: {avg_val_bbox_loss:.4f}, Class Loss: {avg_val_class_loss:.4f}")
    
    # Save model
    model_path = "baseball_model.pt"
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    
    return model


if __name__ == "__main__":
    video_dir = r"C:\Users\njrav\Downloads\Baseball Videos"
    annotation_dir = r"C:\Users\njrav\Downloads\Baseball Videos"  # Assuming XML files are in same directory
    
    # Train the model
    model = train_model(video_dir, annotation_dir, epochs=5, batch_size=8, learning_rate=0.001)