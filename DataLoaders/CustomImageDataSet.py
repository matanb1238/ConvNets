import torch
from torch.utils.data import Dataset, DataLoader

# Custom Dataset class
class MyDataset(Dataset):
    def __init__(self):
        self.x = torch.arange(0, 100, dtype=torch.float32).unsqueeze(1)  # shape [100, 1]
        self.y = 2 * self.x + 1                                           # shape [100, 1]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

# Create Dataset and DataLoader
dataset = MyDataset()
loader = DataLoader(dataset, batch_size=10, shuffle=True)

# Preview first batch
for x_batch, y_batch in loader:
    print("x:", x_batch)
    print("y:", y_batch)
    break
