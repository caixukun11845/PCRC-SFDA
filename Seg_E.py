from torch import nn
from res import Res


class SEG_E(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(SEG_E, self).__init__()

        # 定义下采样时的卷积层
        self.down_1 = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channel,
                out_channels=out_channel,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel,
                out_channels=out_channel,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel,
                out_channels=out_channel * 2,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel * 2),
            nn.ReLU(),
        )

        self.down_2 = nn.Sequential(
            nn.Conv2d(
                in_channels=out_channel * 2,
                out_channels=out_channel * 2,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel * 2),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel * 2,
                out_channels=out_channel * 2,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel * 2),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel * 2,
                out_channels=out_channel * 4,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel * 4),
            nn.ReLU(),
        )
        self.down_3 = nn.Sequential(
            nn.Conv2d(
                in_channels=out_channel * 4,
                out_channels=out_channel * 4,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel * 4),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel * 4,
                out_channels=out_channel * 4,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel * 4),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel * 4,
                out_channels=out_channel * 8,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel * 8),
            nn.ReLU(),
        )

        # 定义残差快
        self.residual = Res(in_channel=out_channel * 8, out_channel=out_channel * 8)
        # 定义实例归一化层
        self.IN = nn.InstanceNorm2d(
            out_channel * 8, affine=False, track_running_stats=False
        )
        self.relu = nn.ReLU()

    def forward(self, input):

        x1 = self.down_1(input)

        x2 = self.down_2(x1)

        x3 = self.down_3(x2)

        x4 = self.residual(x3)

        x5 = self.IN(x4)

        x6 = self.relu(x5)

        output = x6

        return output
