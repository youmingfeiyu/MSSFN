import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import os
import numpy as np


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            # nn.BatchNorm2d(out_ch),  # relu()
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            # nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Unet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super().__init__()

        # self.WTConv = WTConv2d(in_channels=2, out_channels=1)
        self.downs = nn.ModuleList()
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        self.pool = nn.MaxPool2d(2, 2)

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.ups = nn.ModuleList()
        for feature in features[::-1]:
            self.ups.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        # x = self.WTConv(x)
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]
        for index in range(0, len(self.ups), 2):
            x = self.ups[index](x)
            skip_connection = skip_connections[index // 2]
            if x.shape != skip_connection.shape:
                x = TF.resize(x, skip_connection.shape[2:])
            cat = torch.cat((x, skip_connection), 1)
            x = self.ups[index + 1](cat)
        return self.final_conv(x)

if __name__ == '__main__':
    def test():
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_tensor = np.random.rand(4, 2, 256, 256)
        input_tensor = input_tensor.astype(dtype=np.float32)
        input_tensor = torch.from_numpy(input_tensor)
        if torch.cuda.is_available():
            input_tensor = input_tensor.to(device)
            model1 = Unet(in_channels=3, out_channels=1)
            model1.to(device)
        output_tensor_G1 = model1(input_tensor)
        print(output_tensor_G1.shape)

    # test()
