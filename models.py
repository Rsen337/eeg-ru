"""ChronoNet and CNNTCN exactly as in CNNTCN.ipynb, plus an optional age/sex input.

meta_dim > 0 appends [age/100, is_female] to the final 32-d feature vector
before the output layer (same change for both models, so the comparison stays fair).
"""
import torch
import torch.nn as nn
from pytorch_tcn import TCN


class Block(nn.Module):
    def __init__(self, inplace):
        super().__init__()
        self.conv1 = nn.Conv1d(inplace, 32, kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv1d(inplace, 32, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.Conv1d(inplace, 32, kernel_size=8, stride=2, padding=3)
        self.relu = nn.ReLU()

    def forward(self, x):
        return torch.cat([self.relu(self.conv1(x)), self.relu(self.conv2(x)), self.relu(self.conv3(x))], dim=1)


class ChronoNet(nn.Module):
    def __init__(self, channel=21, n_times=15000, meta_dim=0):
        super().__init__()
        self.block1, self.block2, self.block3 = Block(channel), Block(96), Block(96)
        self.gru1 = nn.GRU(96, 32, batch_first=True)
        self.gru2 = nn.GRU(32, 32, batch_first=True)
        self.gru3 = nn.GRU(64, 32, batch_first=True)
        self.gru4 = nn.GRU(96, 32, batch_first=True)
        self.gru_linear = nn.Linear(n_times // 8, 1)  # 1875 for 15000 samples
        self.flatten = nn.Flatten()
        self.fcl = nn.Linear(32 + meta_dim, 1)
        self.relu = nn.ReLU()

    def forward(self, x, meta=None):
        x = self.block3(self.block2(self.block1(x))).permute(0, 2, 1)
        g1, _ = self.gru1(x)
        g2, _ = self.gru2(g1)
        g3, _ = self.gru3(torch.cat([g1, g2], dim=2))
        g = torch.cat([g1, g2, g3], dim=2)
        lin = self.relu(self.gru_linear(g.permute(0, 2, 1)))
        g4, _ = self.gru4(lin.permute(0, 2, 1))
        f = self.flatten(g4)
        if meta is not None:
            f = torch.cat([f, meta], dim=1)
        return self.fcl(f)


class CNNTCN(nn.Module):
    def __init__(self, channel=21, n_times=15000, meta_dim=0):
        super().__init__()
        self.block1, self.block2, self.block3 = Block(channel), Block(96), Block(96)
        self.tcn1 = TCN(num_inputs=96, num_channels=[32, 32], kernel_size=3, dropout=0.1)
        self.tcn2 = TCN(num_inputs=32, num_channels=[32], kernel_size=3, dropout=0.1)
        self.tcn3 = TCN(num_inputs=64, num_channels=[32], kernel_size=3, dropout=0.1)
        self.tcn4 = TCN(num_inputs=96, num_channels=[32], kernel_size=3, dropout=0.1)
        self.fc1 = nn.Linear(32 + meta_dim, 1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=0.2)
        self.relu = nn.ReLU()

    def forward(self, x, meta=None):
        x = self.block3(self.block2(self.block1(x)))
        x1 = self.dropout(self.tcn1(x))
        x2 = self.dropout(self.tcn2(x1))
        x3 = self.dropout(self.tcn3(torch.cat((x1, x2), dim=1)))
        x4 = self.dropout(self.tcn4(torch.cat((x1, x2, x3), dim=1)))
        f = torch.mean(x4, dim=2)
        if meta is not None:
            f = torch.cat([f, meta], dim=1)
        return self.fc1(f)


MODELS = {"chrononet": ChronoNet, "cnntcn": CNNTCN}
