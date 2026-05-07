# %% [markdown]
# # Advanced Crop Maturity Stages Pipeline
# An extended PyTorch implementation using Transfer Learning (VGG-16) to classify crop growth maturity from field images (e.g., WheatCam dataset).

# %%
import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image, UnidentifiedImageError
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, mean_absolute_error
import seaborn as sns
import matplotlib.pyplot as plt

# %% [markdown]
# ### 1. Advanced Data Engineering Layer
# Expanded augmentations targeting difficult real-world field characteristics such as motion blur from wind, lens glare, and varying sunlight.

import numpy as np
import glob

def load_image_paths(data_dir):
    image_paths = []
    labels = []

    class_folders = sorted([
    folder for folder in os.listdir(data_dir)
    if folder.startswith("stage")
    ][:7])

    for label, class_name in enumerate(class_folders):
        class_path = os.path.join(data_dir, class_name)

        for img_file in glob.glob(os.path.join(class_path, "*.*")):
            image_paths.append(img_file)
            labels.append(label)

    return image_paths, labels
# %%
class CropMaturityDataset(Dataset):
    """
    Robust Dataset class for loading field images with built-in error handling.
    """
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except (UnidentifiedImageError, FileNotFoundError) as e:
            print(f"Warning: Could not process image {img_path}. Error: {e}")
            # Fallback to a zero-tensor image if it fails
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)

def get_transforms(is_train=True):
    """
    Enhanced torchvision transforms for diverse lighting and angles.
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize((256, 256)),               # Resize slightly larger
            transforms.RandomCrop((224, 224)),           # Randomly crop to 224x224
            transforms.RandomHorizontalFlip(p=0.5),      # Left/right camera angles
            transforms.RandomRotation(degrees=15),       # Slanted camera angles
            # Mimic intense field lighting, clouds, and varying saturation
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            # Address potential lens blurry shots
            transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
            transforms.ToTensor(),
            # ImageNet normalization
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

# %% [markdown]
# ### 2. Architecture Layer (The VGG-16 Backbone)
# Implementing a function that clearly sets up Transfer Learning and provides control over which layers are fine-tuned.

# %%
def get_vgg16_model(num_classes=7, fine_tune_layers=True):
    """
    Loads pre-trained VGG-16 and replaces the classifier head.
    
    Args:
        num_classes (int): The 7 maturity stages used in the study.
        fine_tune_layers (bool): If True, allows updating convolution layers. 
                                 If False, strictly freezes earlier layers to just
                                 act as feature extractors.
    """
    model = models.vgg16(weights=None)
    
    # Freeze layers depending on strategy
    if not fine_tune_layers:
        for param in model.features.parameters():
            param.requires_grad = False
    else:
        # Freeze only the first half of the network, tune the final blocks
        for param in model.features[:15].parameters():
            param.requires_grad = False
            
    # Modify classifier head
    in_features = model.classifier[6].in_features
    # We can add some Dropout for regularization before the final layer
    model.classifier[6] = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, num_classes)
    )
    
    return model

# %% [markdown]
# ### 3. Advanced Training Logic
# This includes an Early Stopping mechanism to prevent overfitting, tracking training progress, and saving the best model weights dynamically.

# %%
class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=5, delta=0.0, path='best_crop_model.pth'):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """Saves model when validation loss decrease."""
        torch.save(model.state_dict(), self.path)

def evaluate_metrics(model, dataloader, criterion, device):
    model.eval()
    all_preds, all_labels = [], []
    correct, total, val_loss = 0, 0, 0.0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    accuracy = correct / total
    avg_loss = val_loss / len(dataloader.dataset)
    mae = mean_absolute_error(all_labels, all_preds)
    rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
    
    return avg_loss, accuracy, rmse, mae

def train_model(model, train_loader, val_loader, num_epochs=20, device='cpu'):
    criterion = nn.CrossEntropyLoss()
    # Using small learning rate for fine-tuning
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-5, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    early_stopping = EarlyStopping(patience=7, path='vgg16_crop_maturity.pth')
    
    model.to(device)
    
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_model_wts = copy.deepcopy(model.state_dict())
    
    for epoch in range(num_epochs):    
        model.train()
        running_loss = 0.0
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        val_loss, val_acc, val_rmse, val_mae = evaluate_metrics(model, val_loader, criterion, device)
        
        # Save history for plotting
        history['train_loss'].append(epoch_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        scheduler.step(val_loss)
        
        print(f"Epoch [{epoch+1:02d}/{num_epochs}] | "
              f"Train Loss: {epoch_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | "
              f"Val RMSE: {val_rmse:.4f} | "
              f"Val MAE: {val_mae:.4f}")
              
        # Check early stopping
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered -> Stopping training process.")
            break
            
    # Load the best model weights before returning
    print("Loading best model weights...")
    model.load_state_dict(torch.load('vgg16_crop_maturity.pth'))
    return model, history

# %% [markdown]
# ### 4. Analytics & Evaluation Strategy
# Generating thorough plots for the training curve metrics and confusion matrix.

# %%
def plot_training_history(history):
    """
    Plots the Loss and Accuracy learning curves over epochs.
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss Plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    ax1.plot(epochs, history['val_loss'], 'r--', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # Accuracy Plot
    ax2.plot(epochs, history['val_acc'], 'g-', label='Validation Accuracy')
    ax2.set_title('Validation Accuracy Over Epochs')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

def visualize_reports(model, dataloader, device, class_names):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    print("\n--- Detailed Classification Report ---")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Heatmap Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='flare', 
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    
    ax.set_xlabel('Predicted Stage', fontsize=12, fontweight='bold')
    ax.set_ylabel('Actual Stage', fontsize=12, fontweight='bold')
    ax.set_title('Stage Transitions Confusion Matrix', fontsize=14, pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ### 5. Mobile App Simulation Integration (Future Scope)

# %%
def predict_maturity_app(image_path, model_path, device, class_names):
    """
    Simulates the "WheatCam" mobile-app environment. Loads weights, loads single image, outputs result.
    """
    # Initialize bare architecture and load saved best weights
    model = get_vgg16_model(num_classes=len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    transform = get_transforms(is_train=False)
    
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        return {"error": f"Image Failed: {e}"}
        
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = nn.functional.softmax(outputs[0], dim=0)
        max_prob, predicted_idx = torch.max(probabilities, 0)
        
    return {
        "predicted_stage": class_names[predicted_idx.item()],
        "confidence": f"{max_prob.item() * 100:.2f}%"
    }

# %% [markdown]
# ### Pipeline Execution Dashboard
# %%
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Backend successfully initialized with: {device.type.upper()}")
    
    # 7-Class breakdown grouping into Early, Middle, and Mature stages
    class_names = [
        "Stage 0 (Early-Green)", 
        "Stage 1 (Early-Green)", 
        "Stage 2 (Early-Green)",
        "Stage 3 (Middle-Yellowing)", 
        "Stage 4 (Middle-Yellowing)",
        "Stage 5 (Mature-Harvest Ready)", 
        "Stage 6 (Mature-Harvest Ready)"
    ]
    
    
   
    print("[INFO] Constructing architecture...")
    model = get_vgg16_model(num_classes=len(class_names), fine_tune_layers=True)
    
    print("[INFO] Loading Datasets...")

    train_img_paths, train_class_labels = load_image_paths("dataset/train")

    val_img_paths, val_class_labels = load_image_paths("dataset/val")

    train_dataset = CropMaturityDataset(train_img_paths, train_class_labels, transform=get_transforms(True))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    
    val_dataset = CropMaturityDataset(val_img_paths, val_class_labels, transform=get_transforms(False))
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    print("[INFO] Initiating Training Sequence...")
    #run while training model
    trained_model, training_history = train_model(model, train_loader, val_loader, num_epochs=2, device=device)
    # run only when model is already trained
    # model.load_state_dict(torch.load("vgg16_crop_maturity.pth"))
    # model.eval()
    # trained_model = model
    print("[INFO] Generating Analytics...")
    plot_training_history(training_history)
    visualize_reports(trained_model, val_loader, device, class_names)
    
    print("[INFO] Testing App Endpoint Simulation...")
    sim_result = predict_maturity_app("sample_field_photo.jpg", 'vgg16_crop_maturity.pth', device, class_names)
    print(f"App Output: {sim_result}")
    