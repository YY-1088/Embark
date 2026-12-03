import torch
from torch import nn
class Network(nn.Module):
    def _init_(self):
        super()._init_()
        self.layer1 = nn.Linear(784,256)
        self.layer2 = nn.Linear(256,10)
    def forward(self,x):
        x = x.view(-1,28 * 28)
        x = self.layer1(x)
        x = torch.relu(x)
        return self.layer2(x)