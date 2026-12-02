from torch import nn
from res import Res


class SEG_D(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(SEG_D, self).__init__()

        # 定义上采样的残差块
        self.residual = Res(in_channel=in_channel, out_channel=out_channel)

        # 定义上采样的卷积层
        self.up_1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=out_channel,
                out_channels=out_channel // 2,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel // 2),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel // 2,
                out_channels=out_channel // 2,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel // 2),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel // 2,
                out_channels=out_channel // 2,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel // 2),
            nn.ReLU(),
        )

        self.up_2 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=out_channel // 2,
                out_channels=out_channel // 4,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel // 4),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel // 4,
                out_channels=out_channel // 4,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel // 4),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel // 4,
                out_channels=out_channel // 4,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel // 4),
            nn.ReLU(),
        )

        self.up_3 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=out_channel // 4,
                out_channels=out_channel // 8,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel // 8),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel // 8,
                out_channels=out_channel // 8,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel // 8),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channel // 8,
                out_channels=out_channel // 8,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel // 8),
            nn.ReLU(),
        )

        # 最后一层，输出层
        self.last_conv = nn.Conv2d(
            in_channels=out_channel // 8,
            out_channels=14 * 3,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        # softmax激活层
        self.softmax = nn.Softmax(dim=1)

    def forward(self, input):

        # 先经过三层残差块
        x1 = self.residual(input)

        # 进行上采样
        x2 = self.up_1(x1)

        x3 = self.up_2(x2)

        x4 = self.up_3(x3)

        x5 = self.last_conv(x4)

        # if self.training:
        #     x6 = x5.reshape(4, 14, 3, 240, 320)
        #
        # if not self.training:
        #     x6 = x5.reshape(1, 14, 3, 240, 320)
        #     x6 = self.softmax(x6)
        #
        # output = x6

        batch_size = x5.shape[0]
        x6 = x5.reshape(batch_size, 14, 3, 240, 320)

        # 只有在测试模式下再做 softmax
        if not self.training:
            if batch_size == 1:
                x6 = self.softmax(x6)

        return x6
