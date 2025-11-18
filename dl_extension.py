"""
Deep Learning Extension for Solar Panel Defect Detection
Includes implementations for:
1. Transfer Learning with ResNet
2. YOLOv8 for Object Detection
3. U-Net for Semantic Segmentation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, List, Dict
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ==================== 1. TRANSFER LEARNING WITH RESNET ====================

class SolarPanelDataset(Dataset):
    """Custom dataset for solar panel images"""
    
    def __init__(self, image_dir: str, labels_file: str, transform=None):
        """
        Args:
            image_dir: Directory with images
            labels_file: CSV file with labels
            transform: Transformations to apply
        """
        self.image_dir = Path(image_dir)
        self.labels = self._load_labels(labels_file)
        self.transform = transform
        
    def _load_labels(self, labels_file: str) -> Dict:
        """Load labels from CSV"""
        import pandas as pd
        df = pd.read_csv(labels_file)
        labels = {}
        for _, row in df.iterrows():
            # Create multi-label: [normal, crack, dust]
            label = [0, 0, 0]
            if not row['has_crack'] and not row['has_dust']:
                label[0] = 1  # Normal
            if row['has_crack']:
                label[1] = 1  # Crack
            if row['has_dust']:
                label[2] = 1  # Dust
            labels[row['filename']] = label
        return labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        img_name = list(self.labels.keys())[idx]
        img_path = self.image_dir / img_name
        
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        label = torch.FloatTensor(self.labels[img_name])
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class ResNetClassifier(nn.Module):
    """ResNet-based multi-label classifier"""
    
    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super(ResNetClassifier, self).__init__()
        
        # Load pre-trained ResNet50
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Freeze early layers
        for param in list(self.resnet.parameters())[:-30]:
            param.requires_grad = False
        
        # Replace final fully connected layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
            nn.Sigmoid()  # Multi-label classification
        )
    
    def forward(self, x):
        return self.resnet(x)


def train_resnet_model(train_loader, val_loader, num_epochs=50, device='cuda'):
    """
    Train ResNet classifier
    
    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of training epochs
        device: Training device (cuda/cpu)
    """
    # Initialize model
    model = ResNetClassifier(num_classes=3, pretrained=True).to(device)
    
    # Loss and optimizer
    criterion = nn.BCELoss()  # Binary Cross Entropy for multi-label
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                      factor=0.5, patience=5)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # Calculate accuracy (threshold at 0.5)
                predicted = (outputs > 0.5).float()
                correct += (predicted == labels).sum().item()
                total += labels.numel()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        accuracy = correct / total
        
        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {train_loss:.4f}')
        print(f'Val Loss: {val_loss:.4f}, Accuracy: {accuracy:.4f}')
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_resnet_model.pth')
            print('Model saved!')
        
        print('-' * 60)
    
    return model


# ==================== 2. YOLO FOR OBJECT DETECTION ====================

"""
YOLOv8 implementation using Ultralytics library

Installation:
pip install ultralytics

Dataset structure for YOLO:
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/

Label format (one .txt file per image):
class_id center_x center_y width height
Example: 0 0.5 0.5 0.2 0.3
"""

def prepare_yolo_dataset(image_dir: str, annotation_csv: str, output_dir: str):
    """
    Convert dataset to YOLO format
    
    Args:
        image_dir: Directory with images
        annotation_csv: CSV with bounding box annotations
        output_dir: Output directory for YOLO dataset
    """
    import pandas as pd
    import shutil
    from pathlib import Path
    
    df = pd.read_csv(annotation_csv)
    output_path = Path(output_dir)
    
    # Create directories
    for split in ['train', 'val', 'test']:
        (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    # Process annotations
    for _, row in df.iterrows():
        img_name = row['filename']
        split = row['split']  # train/val/test
        
        # Copy image
        src_img = Path(image_dir) / img_name
        dst_img = output_path / 'images' / split / img_name
        shutil.copy(src_img, dst_img)
        
        # Create label file
        label_file = output_path / 'labels' / split / img_name.replace('.jpg', '.txt')
        
        with open(label_file, 'w') as f:
            # If has crack
            if row['has_crack']:
                # Format: class_id center_x center_y width height (normalized 0-1)
                f.write(f"0 {row['crack_x']} {row['crack_y']} {row['crack_w']} {row['crack_h']}\n")
            
            # If has dust
            if row['has_dust']:
                f.write(f"1 {row['dust_x']} {row['dust_y']} {row['dust_w']} {row['dust_h']}\n")


def train_yolo_model():
    """Train YOLOv8 model"""
    from ultralytics import YOLO
    
    # Load pre-trained model
    model = YOLO('yolov8n.pt')  # nano model for faster training
    
    # Train
    results = model.train(
        data='solar_panel.yaml',  # Dataset configuration file
        epochs=100,
        imgsz=640,
        batch=16,
        name='solar_defect_yolo',
        patience=20,
        save=True,
        device=0,  # GPU
        optimizer='AdamW',
        lr0=0.01,
        weight_decay=0.0005,
        augment=True
    )
    
    # Validate
    metrics = model.val()
    
    # Export
    model.export(format='onnx')  # Export to ONNX for deployment
    
    return model, metrics


def inference_yolo(model_path: str, image_path: str):
    """
    Run inference with trained YOLO model
    
    Args:
        model_path: Path to trained model
        image_path: Path to input image
    """
    from ultralytics import YOLO
    
    model = YOLO(model_path)
    
    # Run inference
    results = model.predict(
        source=image_path,
        conf=0.5,  # Confidence threshold
        iou=0.7,   # NMS IoU threshold
        save=True,
        show_labels=True,
        show_conf=True
    )
    
    # Process results
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            coords = box.xyxy[0].tolist()
            
            print(f"Class: {'Crack' if cls == 0 else 'Dust'}")
            print(f"Confidence: {conf:.2f}")
            print(f"Coordinates: {coords}")
    
    return results


# ==================== 3. U-NET FOR SEMANTIC SEGMENTATION ====================

class UNet(nn.Module):
    """U-Net architecture for semantic segmentation"""
    
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()
        
        # Encoder (downsampling)
        self.enc1 = self.conv_block(in_channels, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)
        
        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)
        
        # Decoder (upsampling)
        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = self.conv_block(1024, 512)
        
        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = self.conv_block(512, 256)
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = self.conv_block(128, 64)
        
        # Final output
        self.out = nn.Conv2d(64, out_channels, 1)
        
        self.pool = nn.MaxPool2d(2)
    
    def conv_block(self, in_channels, out_channels):
        """Convolutional block with two conv layers"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        
        # Bottleneck
        bottleneck = self.bottleneck(self.pool(enc4))
        
        # Decoder with skip connections
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.dec4(dec4)
        
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)
        
        return torch.sigmoid(self.out(dec1))


def dice_loss(pred, target, smooth=1.):
    """Dice loss for segmentation"""
    pred = pred.contiguous()
    target = target.contiguous()
    
    intersection = (pred * target).sum(dim=2).sum(dim=2)
    
    dice = (2. * intersection + smooth) / (
        pred.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth
    )
    
    return 1 - dice.mean()


def train_unet_model(train_loader, val_loader, num_epochs=50, device='cuda'):
    """Train U-Net for segmentation"""
    
    model = UNet(in_channels=3, out_channels=1).to(device)
    
    # Combined loss: BCE + Dice
    bce_loss = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # Combined loss
            loss = bce_loss(outputs, masks) + dice_loss(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = bce_loss(outputs, masks) + dice_loss(outputs, masks)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_unet_model.pth')
            print('Model saved!')
    
    return model


# ==================== DATA AUGMENTATION ====================

def get_training_augmentation():
    """Training augmentations using Albumentations"""
    
    transform = A.Compose([
        A.Resize(256, 256),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, 
                          rotate_limit=30, p=0.5),
        A.OneOf([
            A.GaussNoise(p=1),
            A.GaussianBlur(p=1),
            A.MotionBlur(p=1),
        ], p=0.3),
        A.OneOf([
            A.OpticalDistortion(p=1),
            A.GridDistortion(p=1),
        ], p=0.2),
        A.RandomBrightnessContrast(p=0.4),
        A.CLAHE(p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    return transform


def get_validation_augmentation():
    """Validation augmentations"""
    
    transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    return transform


# ==================== MAIN TRAINING SCRIPT ====================

if __name__ == "__main__":
    """
    Example usage for training different models
    """
    
    print("Solar Panel Defect Detection - Deep Learning Extension")
    print("=" * 60)
    
    # Choose which model to train
    model_choice = "resnet"  # Options: "resnet", "yolo", "unet"
    
    if model_choice == "resnet":
        print("Training ResNet classifier...")
        # Setup data loaders
        # train_dataset = SolarPanelDataset('data/train', 'labels.csv', 
        #                                   transform=get_training_augmentation())
        # train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        # val_loader = DataLoader(val_dataset, batch_size=32)
        # model = train_resnet_model(train_loader, val_loader)
    
    elif model_choice == "yolo":
        print("Training YOLO detector...")
        # prepare_yolo_dataset('data/images', 'annotations.csv', 'yolo_dataset')
        # model = train_yolo_model()
    
    elif model_choice == "unet":
        print("Training U-Net segmentation...")
        # model = train_unet_model(train_loader, val_loader)
    
    print("\nTraining complete!")