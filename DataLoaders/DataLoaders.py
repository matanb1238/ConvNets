import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Step 1: Define transform
transform = transforms.ToTensor()

# Step 2: Load dataset
train_data = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

# Step 2: Load dataset
test_data = datasets.FashionMNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)


# Step 3: Create DataLoader
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# Get one batch
images, labels = next(iter(train_loader))

# Show first image in the batch
plt.imshow(images[0].squeeze(), cmap="gray")
plt.title(f"Label: {labels[0]}")
plt.show()