import torch.nn as nn
import torch.optim as optim

# -------------------------------------------------- MyModels --------------------------------------------------

# Basic Block for MyModels 18
class BasicBlock(nn.Module):   
    expansion = 1
    def __init__(self, in_channels, out_channels, i_downsample=None, stride=1):
        super(BasicBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.i_downsample = i_downsample
        self.stride = stride
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x.clone()

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))

        if self.i_downsample is not None:
            identity = self.i_downsample(identity)
        
        x += identity
        x = self.relu(x)

        return x


# BottleNeck Block for MyModels-50 and above
class BottleNeck(nn.Module):
    expansion = 4
    def __init__(self, in_channels, out_channels, i_downsample=None, stride=1):

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.Conv2d(out_channels)

        self.conv3 = nn.Conv2d(out_channels, out_channels*self.expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels*self.expansion)

        self.i_downsample = i_downsample
        self.stride = stride
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x.clone()

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))

        x = self.conv3(x)
        x = self.bn3(x)

        if self.i_downsample is not None:
            identity = self.i_downsample(identity)
        
        x += identity
        x = self.relu(x)

        return x


class ResNet():

    def __init__(self, Block, layers, num_classes=10):
        super(ResNet, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        self.layer1 = self._make_layer(Block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(Block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(Block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(Block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(512*Block.expansion, num_classes)


    def _make_layer(self, Block, out_channels, num_of_blocks, stride=1):
        ii_downsample = None
        layers = []

        if stride != 1 or self.in_channels != out_channels*Block.expansion:
            ii_downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels*Block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels*Block.expansion)
            )
        
        layers.append(Block(self.in_channels, out_channels, i_downsample=ii_downsample, stride=stride))
        self.in_channels = out_channels*Block.expansion

        for i in range(num_of_blocks-1):
            layers.append(Block(self.in_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.bn1(self.conv1(x))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.fc(x)

        return x
    

def ResNet18(num_channels = 3, num_classes=10):
    return ResNet(BasicBlock, [2,2,2,2], num_classes, num_channels)

def ResNet50(num_channels = 3, num_classes=10):
    return ResNet(BottleNeck, [3,4,6,3], num_classes, num_channels)

def ResNet101(num_channels = 3, num_classes=10):
    return ResNet(BottleNeck, [3,4,23,3], num_classes, num_channels)

def ResNet152(num_channels = 3, num_classes=10):
    return ResNet(BottleNeck, [3,8,36,3], num_classes, num_channels)


def Train(dataloader, epochs=1000, lr=0.001, mu=0.9):
    model = ResNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, mu=mu)

    running_loss = 0.0

    for epoch in range(epochs):
        for i, data in enumerate(dataloader, 0):
            inputs, lables = data
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, lables)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch - {epoch} , Current Loss = {running_loss/len(dataloader)}")
    
    return model