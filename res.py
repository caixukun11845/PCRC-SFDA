import torch.nn as nn


# 将三个残差块定义在一个class中，其中激活函数为  nn.Relu
class Res(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Res, self).__init__()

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
            # nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=3, stride=1, padding=1),
            # nn.GroupNorm(num_groups=32, num_channels=out_channel),
            # nn.LeakyReLU(negative_slope=0.2)
            nn.Conv2d(
                in_channels=out_channel,
                out_channels=out_channel,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel),
        )
        self.down_2 = nn.Sequential(
            nn.Conv2d(
                in_channels=out_channel,
                out_channels=out_channel,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel),
            nn.ReLU(),
            # nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=3, stride=1, padding=1),
            # nn.GroupNorm(num_groups=32, num_channels=out_channel),
            # nn.LeakyReLU(negative_slope=0.2)
            nn.Conv2d(
                in_channels=out_channel,
                out_channels=out_channel,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel),
        )
        self.down_3 = nn.Sequential(
            nn.Conv2d(
                in_channels=out_channel,
                out_channels=out_channel,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel),
            nn.ReLU(),
            # nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1),
            # nn.GroupNorm(num_groups=32, num_channels=out_channels),
            # nn.LeakyReLU(negative_slope=0.2)
            nn.Conv2d(
                in_channels=out_channel,
                out_channels=out_channel,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GroupNorm(num_groups=32, num_channels=out_channel),
        )
        # self.downsample_1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=1, stride=1)
        self.relu = nn.ReLU()

    def forward(self, input):

        # 输入经过第一个残差块
        identity_1 = input  # 保留原始输入数据
        # if self.downsample_1 is not None:
        #     identity_1 = self.downsample_1(input)
        x1 = self.down_1(input)
        # 将输入x（identity）与卷积输出相加，实现跳跃连接
        x2 = identity_1 + x1
        x2_output = self.relu(x2)

        # 进入第二个残差块
        identity_2 = x2_output

        x3 = self.down_2(x2_output)
        x4 = identity_2 + x3
        x4_output = self.relu(x4)

        # 进入第三个残差块
        identity_3 = x4_output

        x5 = self.down_3(x4_output)
        x6 = identity_3 + x5
        x6_output = self.relu(x6)

        output = x6_output

        return output
