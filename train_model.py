# train_model.py

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# -----------------------------
# 1️⃣ Fix cache folder issue
# -----------------------------
cache_dir = r"C:\Users\cosmi\torch_cache"
os.makedirs(cache_dir, exist_ok=True)
os.environ['TORCH_HOME'] = cache_dir

# -----------------------------
# 2️⃣ Dataset paths and classes
# -----------------------------
data_dir = 'Bharatanatyam-Mudra-Dataset-10'
selected_mudras = [
    "Pataka",
    "Tripataka",
    "Ardhachandra",
    "Alapadma",
    "Katakamukha",
    "Anjali",
    "Kapota",
    "Shivalinga",
    "Pushpaputa",
    "Hamsasya"
]
num_classes = len(selected_mudras)

# -----------------------------
# 3️⃣ Image transformations
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet normalization
])

# -----------------------------
# 4️⃣ Load dataset
# -----------------------------
dataset = datasets.ImageFolder(root=data_dir, transform=transform)
train_loader = DataLoader(dataset, batch_size=16, shuffle=True)

# -----------------------------
# 5️⃣ Define model
# -----------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Use ResNet18 pretrained
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
# Replace final fully connected layer
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# -----------------------------
# 6️⃣ Loss function and optimizer
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# 7️⃣ Training loop
# -----------------------------
num_epochs = 5  # You can increase later

for epoch in range(num_epochs):
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")

# -----------------------------
# 8️⃣ Save trained model
# -----------------------------
model_path = "mudra_cnn_model.pth"
torch.save(model.state_dict(), model_path)
print(f"✅ Model saved to {model_path}")
