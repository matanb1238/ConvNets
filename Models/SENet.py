import torch.nn as nn
import torch.optim as optim
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
from PIL import Image
# -------------------------------------------------- SENet --------------------------------------------------

class SELayer(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=16):
        super(SELayer, self).__init__()

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Sequential(
            nn.Linear(in_channels, out_channels // reduction, bias=False),
            nn.Linear(out_channels // reduction, in_channels, bias = False),
            nn.ReLU(inplace=True),  
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avgpool(x).view(b,c)
        y = self.fc(y).view(b,c,1,1)

        return x*y.expand_as(x)

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_channels, out_channels, i_downsample=None, stride=1):
        super(BasicBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.se = SELayer(in_channels, out_channels, reduction=16)
        self.i_downsample = i_downsample
        self.stride = stride
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x.clone()

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))

        x = self.se(x)

        if self.i_downsample is not None:
            identity = self.i_downsample(identity)
        
        x += identity
        x = self.relu(x)

        return x


class BottleNeck(nn.Module):
    expansion = 4
    def __init__(self, in_channels, out_channels, i_downsample=None, stride=1):
        super(BottleNeck, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.conv3 = nn.Conv2d(out_channels, out_channels*self.expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels*self.expansion)

        self.se = SELayer(in_channels, out_channels, reduction=16)

        self.i_downsample = i_downsample
        self.stride = stride
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        identity = x.clone()
        
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.conv3(x)
        x = self.bn3(x)

        x = self.se(x)

        if self.i_downsample is not None:
            identity = self.i_downsample(identity)
        
        x += identity
        x = self.relu(x)

        return x

class SENet(nn.Module):
    def __init__(self, Block, layers, num_classes):
        super(SENet, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.relu = nn.ReLU(inplace=True)
        
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        self.layer1 = self._make_layer(Block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(Block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(Block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(Block, 512, layers[3], stride=2)

        self.avgpool = nn.AvgPool2d((1,1))
        self.fc = nn.Linear(512*Block.expansion, num_classes)

    
    def _make_layer(self, Block, out_channels, blocks, stride=1):
        ii_downsample = None
        layers = []

        if stride != 1 or self.in_channels != out_channels*Block.expanstion:
            ii_downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels*Block.expanstion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels*Block.expanstion)
            )

        layers.append(Block(self.in_channels, out_channels*Block.expanstion, i_downsample=ii_downsample, stride=stride))
        self.in_channels = out_channels*Block.expanstion

        for i in range(blocks-1):
            layers.append(Block(self.in_channels, out_channels))

        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x) 
        x = self.layer2(x) 
        x = self.layer3(x) 
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.fc(x)

        return x


def SENet18(num_channels = 3, num_classes=10):
    return SENet(BasicBlock, [2,2,2,2], num_classes, num_channels)

def SENet50(num_channels = 3, num_classes=10):
    return SENet(BottleNeck, [3,4,6,3], num_classes, num_channels)

def SENet101(num_channels = 3, num_classes=10):
    return SENet(BottleNeck, [3,4,23,3], num_classes, num_channels)

def SENet152(num_channels = 3, num_classes=10):
    return SENet(BottleNeck, [3,8,36,3], num_classes, num_channels)


def Train(epoches, dataloader, lr=0.001, mu=0.9):
    model = SENet18()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, mu=mu)

    running_loss = 0.0

    for epoch in range(epoches):
        for i, data in enumerate(dataloader, 0):
            inputs, labels = data
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch - {epoch},  Current loss - {running_loss/len(dataloader)}")
    
    return model

def evaluate(model, dataloader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total
    print(f"Accuracy: {accuracy * 100:.2f}%")

    return accuracy


class CustomDataset(Dataset):
    def __init__(self, labels_file, img_dir, transform=None):
        self.img_labels = pd.read_csv(labels_file)
        self.img_dir = img_dir

        # Augmentation
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor()
        ])
    
    def __len__(self):
        return len(self.img_labels)
    
    def __getitem__(self, idx):
        img_name = self.img_labels.iloc[idx, 0]
        label = int(self.img_labels.iloc[idx, 1])

        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label

