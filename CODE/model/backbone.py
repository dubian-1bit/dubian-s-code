# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.utils.model_zoo as model_zoo
# import math
#
#
# def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
#     """3x3 convolution with padding"""
#     return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
#                      padding=dilation, groups=groups, bias=False, dilation=dilation)
#
# model_urls = {
#     'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
#     'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
#     'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
#     'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
#     'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
# }
#
# def ResNet34(output_stride, BatchNorm=nn.BatchNorm2d, pretrained=True, in_c=3):
#     """
#     output, low_level_feat:
#     512, 64
#     """
#     print(in_c)
#     model = ResNet(BasicBlock, [3, 4, 6, 3], output_stride, BatchNorm, in_c=in_c)
#     if in_c != 3:
#         pretrained = False
#     if pretrained:
#         model._load_pretrained_model(model_urls['resnet34'])
#     return model
#
#
# def ResNet18(output_stride, BatchNorm=nn.BatchNorm2d, pretrained=True, in_c=3):
#     """
#     output, low_level_feat:
#     512, 256, 128, 64, 64
#     """
#     model = ResNet(BasicBlock, [2, 2, 2, 2], output_stride, BatchNorm, in_c=in_c)
#     if in_c !=3:
#         pretrained=False
#     if pretrained:
#         model._load_pretrained_model(model_urls['resnet18'])
#     return model
#
#
# def ResNet50(output_stride, BatchNorm=nn.BatchNorm2d, pretrained=True, in_c=3):
#     """
#     output, low_level_feat:
#     2048, 256
#     """
#     model = ResNet(Bottleneck, [3, 4, 6, 3], output_stride, BatchNorm, in_c=in_c)
#     if in_c !=3:
#         pretrained=False
#     if pretrained:
#         model._load_pretrained_model(model_urls['resnet50'])
#     return model
#
#
# class BasicBlock(nn.Module):
#     expansion = 1
#
#     def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None, BatchNorm=None):
#         super(BasicBlock, self).__init__()
#
#         self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride,
#                                dilation=dilation, padding=dilation, bias=False)
#         self.bn1 = BatchNorm(planes)
#         self.relu = nn.ReLU(inplace=True)
#         # self.do1 = nn.Dropout2d(p=0.2)
#
#         self.conv2 = conv3x3(planes, planes)
#         self.bn2 = BatchNorm(planes)
#         self.downsample = downsample
#         self.stride = stride
#
#     def forward(self, x):
#         identity = x
#
#         out = self.conv1(x)
#         out = self.bn1(out)
#         out = self.relu(out)
#
#         out = self.conv2(out)
#         out = self.bn2(out)
#
#         if self.downsample is not None:
#             identity = self.downsample(x)
#
#         out += identity
#         out = self.relu(out)
#
#         return out
#
# class SELayer(nn.Module):
#     def __init__(self, channel, reduction=16):
#         super(SELayer, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.fc = nn.Sequential(
#             nn.Linear(channel, channel // reduction, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(channel // reduction, channel, bias=False),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         b, c, _, _ = x.size()
#         y = self.avg_pool(x).view(b, c)
#         y = self.fc(y).view(b, c, 1, 1)
#         return x * y.expand_as(x)
#
# class Bottleneck(nn.Module):
#     expansion = 4
#
#     def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None, BatchNorm=None):
#         super(Bottleneck, self).__init__()
#         self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
#         self.bn1 = BatchNorm(planes)
#         self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
#                                dilation=dilation, padding=dilation, bias=False)
#         self.bn2 = BatchNorm(planes)
#         self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
#         self.bn3 = BatchNorm(planes * 4)
#         self.relu = nn.ReLU()
#         self.downsample = downsample
#         self.stride = stride
#         self.dilation = dilation
#
#
#
#     def forward(self, x):
#         residual = x
#
#         out = self.conv1(x)
#         out = self.bn1(out)
#         out = self.relu(out)
#
#         out = self.conv2(out)
#         out = self.bn2(out)
#         out = self.relu(out)
#
#         out = self.conv3(out)
#         out = self.bn3(out)
#
#         if self.downsample is not None:
#             residual = self.downsample(x)
#
#         out += residual
#         out = self.relu(out)
#
#         return out
#
# class PA(nn.Module):
#     def __init__(self, inchan = 512, out_chan = 32):
#         super().__init__()
#         self.conv = nn.Conv2d(inchan, out_chan, kernel_size=3, padding=1, bias=False)
#         self.bn = nn.BatchNorm2d(out_chan)
#         self.re = nn.ReLU()
#         self.do = nn.Dropout2d(0.2)
#
#         self.pa_conv = nn.Conv2d(out_chan, out_chan, kernel_size=1, padding=0, groups=out_chan)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         x0 = self.conv(x)
#         x = self.do(self.re(self.bn(x0)))
#         return x0 *self.sigmoid(self.pa_conv(x))
#
#
# class ResNet(nn.Module):
#
#     def __init__(self,  block, layers, output_stride, BatchNorm, pretrained=True, in_c=3):
#
#         self.inplanes = 64
#         self.in_c = in_c
#         print('in_c: ',self.in_c)
#         super(ResNet, self).__init__()
#         blocks = [1, 2, 4]
#         if output_stride == 32:
#             strides = [1, 2, 2, 2]
#             dilations = [1, 1, 1, 1]
#         elif output_stride == 16:
#             strides = [1, 2, 2, 1]
#             dilations = [1, 1, 1, 2]
#         elif output_stride == 8:
#             strides = [1, 2, 1, 1]
#             dilations = [1, 1, 2, 4]
#         elif output_stride == 4:
#             strides = [1, 1, 1, 1]
#             dilations = [1, 2, 4, 8]
#         else:
#             raise NotImplementedError
#
#         # Modules
#         self.conv1 = nn.Conv2d(self.in_c, 64, kernel_size=7, stride=2, padding=3,
#                                 bias=False)
#         self.bn1 = BatchNorm(64)
#         self.relu = nn.ReLU(inplace=True)
#         self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
#         self.layer1 = self._make_layer(block, 64, layers[0], stride=strides[0], dilation=dilations[0], BatchNorm=BatchNorm)
#         self.layer2 = self._make_layer(block, 128, layers[1], stride=strides[1], dilation=dilations[1], BatchNorm=BatchNorm)
#         self.layer3 = self._make_layer(block, 256, layers[2], stride=strides[2], dilation=dilations[2], BatchNorm=BatchNorm)
#         self.layer4 = self._make_MG_unit(block, 512, blocks=blocks, stride=strides[3], dilation=dilations[3], BatchNorm=BatchNorm)
#         self._init_weight()
#
#         self.pos_s16 = PA(512, 32)
#         self.pos_s8 = PA(128, 32)
#         self.pos_s4 = PA(64, 32)
#
#
#     def _make_layer(self, block, planes, blocks, stride=1, dilation=1, BatchNorm=None):
#         downsample = None
#         if stride != 1 or self.inplanes != planes * block.expansion:
#             downsample = nn.Sequential(
#                 nn.Conv2d(self.inplanes, planes * block.expansion,
#                           kernel_size=1, stride=stride, bias=False),
#                 BatchNorm(planes * block.expansion),
#             )
#
#         layers = []
#         layers.append(block(self.inplanes, planes, stride, dilation, downsample, BatchNorm))
#         self.inplanes = planes * block.expansion
#         for i in range(1, blocks):
#             layers.append(block(self.inplanes, planes, dilation=dilation, BatchNorm=BatchNorm))
#
#         return nn.Sequential(*layers)
#
#     def _make_MG_unit(self, block, planes, blocks, stride=1, dilation=1, BatchNorm=None):
#         downsample = None
#         if stride != 1 or self.inplanes != planes * block.expansion:
#             downsample = nn.Sequential(
#                 nn.Conv2d(self.inplanes, planes * block.expansion,
#                           kernel_size=1, stride=stride, bias=False),
#                 BatchNorm(planes * block.expansion),
#             )
#
#         layers = []
#         layers.append(block(self.inplanes, planes, stride, dilation=blocks[0]*dilation,
#                             downsample=downsample, BatchNorm=BatchNorm))
#         self.inplanes = planes * block.expansion
#         for i in range(1, len(blocks)):
#             layers.append(block(self.inplanes, planes, stride=1,
#                                 dilation=blocks[i]*dilation, BatchNorm=BatchNorm))
#
#         return nn.Sequential(*layers)
#
#     def forward(self, input):
#         x = self.conv1(input)
#         x = self.bn1(x)
#         x = self.relu(x)
#         x = self.maxpool(x)   # | 4
#
#
#         x = self.layer1(x)  # | 4
#         low_level_feat2 = x
#
#         x = self.layer2(x)  # | 8
#         low_level_feat3 = x
#
#         x = self.layer3(x)  # | 16
#         x = self.layer4(x)  # | 16
#
#         out_s16, out_s8, out_s4 = self.pos_s16(x), self.pos_s8(low_level_feat3), self.pos_s4(low_level_feat2)
#         return out_s16, out_s8, out_s4
#
#
#     def _init_weight(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
#                 m.weight.data.normal_(0, math.sqrt(2. / n))
#             elif isinstance(m, nn.BatchNorm2d):
#                 m.weight.data.fill_(1)
#                 m.bias.data.zero_()
#
#     def _load_pretrained_model(self, model_path):
#         pretrain_dict = model_zoo.load_url(model_path)
#         model_dict = {}
#         state_dict = self.state_dict()
#         for k, v in pretrain_dict.items():
#             if k in state_dict:
#                 model_dict[k] = v
#         state_dict.update(model_dict)
#         self.load_state_dict(state_dict)
#
# def build_backbone(backbone, output_stride, BatchNorm, in_c=3):
#     if backbone == 'resnet50':
#         return ResNet50(output_stride, BatchNorm, in_c=in_c)
#     elif backbone == 'resnet34':
#         return ResNet34(output_stride, BatchNorm, in_c=in_c)
#     elif backbone == 'resnet18':
#         return ResNet18(output_stride, BatchNorm, in_c=in_c)
#     else:
#         raise NotImplementedError
#

from turtledemo.sorting_animate import Block

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo
import math


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):#输入通道数、输出通道数、步长、组数、膨胀率
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)#创建并返回一个 3x3 的卷积层

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}#定义了一个名为model_urls的字典（dict），字典中存储了不同 ResNet 模型的预训练权重文件的下载链接

def ResNet34(output_stride, BatchNorm=nn.BatchNorm2d, pretrained=True, in_c=3):#输出步长、二批量归一化层
    """
    output, low_level_feat:
    512, 64
    """
    print(in_c)
    model = ResNet(BasicBlock0, [3, 4, 6, 3], output_stride, BatchNorm, in_c=in_c)#3463代表4个残差块
    if in_c != 3:
        pretrained = False
    if pretrained:
        model._load_pretrained_model(model_urls['resnet34'])#加载resnet34的预训练权重
    return model


def ResNet18(output_stride, BatchNorm=nn.BatchNorm2d, pretrained=True, in_c=3):
    """
    output, low_level_feat:
    512, 256, 128, 64, 64
    """
    Block=[BasicBlock0,BasicBlock1]
    model = ResNet(Block, [2, 2, 2, 2], output_stride, BatchNorm, in_c=in_c)
    if in_c !=3:
        pretrained=False
    if pretrained:
        model._load_pretrained_model(model_urls['resnet18'])
    return model


def ResNet50(output_stride, BatchNorm=nn.BatchNorm2d, pretrained=True, in_c=3):
    """
    output, low_level_feat:
    2048, 256
    """
    model = ResNet(Bottleneck, [3, 4, 6, 3], output_stride, BatchNorm, in_c=in_c)
    if in_c !=3:
        pretrained=False
    if pretrained:
        model._load_pretrained_model(model_urls['resnet50'])
    return model


class CBAM(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 16, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 16, in_channels, 1),
            nn.Sigmoid()
        ).to("cuda")
        self.spatial_att = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, in_channels, 1),
            nn.Sigmoid()
        ).to("cuda")

    def forward(self, x):
        c_att = self.channel_att(x)
        s_att = self.spatial_att(x)
        return x * c_att * s_att

class BasicBlock1(nn.Module):
    expansion = 1#expansion 是一个类属性，用于表示输出通道数相对于输入通道数的扩展倍数。
    # 在 BasicBlock 中，这个值为 1，意味着输出通道数和输入通道数经过该残差块后通常保持一致（除非有下采样操作）

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None, BatchNorm=None):#输入、中间层和输出，batchsample批量归一化函数
        super(BasicBlock1, self).__init__()

        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride,
                               dilation=dilation, padding=dilation, bias=False)
        self.bn1 = BatchNorm(planes)#第一个批量归一化层，对 self.conv1 的输出进行归一化
        self.relu = nn.ReLU(inplace=True)#ReLU 激活函数，引入非线性
        # self.do1 = nn.Dropout2d(p=0.2)

        self.conv2 = conv3x3(planes, planes)
        self.bn2 = BatchNorm(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x #保存输入特征图 x 作为残差分支，后续会将其与卷积输出相加

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)#此时的out为中间输出

        out = self.conv2(out)
        out = self.bn2(out)
        out = CBAM(in_channels=out.size(1))(out)

        if self.downsample is not None:
            identity = self.downsample(x)#如果 self.downsample 不为空，
            # 说明输入和输出的尺寸或通道数不一致，需要对输入 x 进行下采样处理，得到新的 identity。

        out += identity#残差连接
        out = self.relu(out)

        return out
class BasicBlock0(nn.Module):
    expansion = 1#expansion 是一个类属性，用于表示输出通道数相对于输入通道数的扩展倍数。
    # 在 BasicBlock 中，这个值为 1，意味着输出通道数和输入通道数经过该残差块后通常保持一致（除非有下采样操作）

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None, BatchNorm=None):#输入、中间层和输出，batchsample批量归一化函数
        super(BasicBlock0, self).__init__()

        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride,
                               dilation=dilation, padding=dilation, bias=False)
        self.bn1 = BatchNorm(planes)#第一个批量归一化层，对 self.conv1 的输出进行归一化
        self.relu = nn.ReLU(inplace=True)#ReLU 激活函数，引入非线性
        # self.do1 = nn.Dropout2d(p=0.2)

        self.conv2 = conv3x3(planes, planes)
        self.bn2 = BatchNorm(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x #保存输入特征图 x 作为残差分支，后续会将其与卷积输出相加

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)#此时的out为中间输出

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)#如果 self.downsample 不为空，
            # 说明输入和输出的尺寸或通道数不一致，需要对输入 x 进行下采样处理，得到新的 identity。

        out += identity#残差连接
        out = self.relu(out)

        return out

class SELayer(nn.Module):#特征图的通道进行自适应的权重调整，增强重要通道的特征响应，抑制不重要通道的特征响应，从而提高模型对特征的表达能力
    def __init__(self, channel, reduction=16):#输入特征图的通道数、缩减比例
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)#一个自适应平均池化层 nn.AdaptiveAvgPool2d(1)，
        # 将输入特征图在空间维度上进行平均池化，将每个通道的特征图压缩为一个标量
        self.fc = nn.Sequential(#一个由多个全连接层和激活函数组成的序列模块
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()#输入的批量大小和通道数
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None, BatchNorm=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = BatchNorm(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               dilation=dilation, padding=dilation, bias=False)
        self.bn2 = BatchNorm(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = BatchNorm(planes * 4)
        self.relu = nn.ReLU()
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation



    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class PA(nn.Module):#获取重要特征
    def __init__(self, inchan = 512, out_chan = 32):
        super().__init__()
        self.conv = nn.Conv2d(inchan, out_chan, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_chan)
        self.re = nn.ReLU()
        self.do = nn.Dropout2d(0.2)#Dropout2d 层，以 0.2 的概率随机丢弃一些特征，防止过拟合

        self.pa_conv = nn.Conv2d(out_chan, out_chan, kernel_size=1, padding=0, groups=out_chan)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x0 = self.conv(x)
        x = self.do(self.re(self.bn(x0)))
        return x0 *self.sigmoid(self.pa_conv(x))


class ResNet(nn.Module):

    def __init__(self,  block,layers, output_stride, BatchNorm, pretrained=True, in_c=3):#layers一个列表，指定每个阶段的残差块数量

        self.inplanes = 64
        self.in_c = in_c
        print('in_c: ',self.in_c)
        super(ResNet, self).__init__()
        blocks = [1, 2, 4]
        if output_stride == 32:
            strides = [1, 2, 2, 2]
            dilations = [1, 1, 1, 1]
        elif output_stride == 16:
            strides = [1, 2, 2, 1]
            dilations = [1, 1, 1, 2]
        elif output_stride == 8:
            strides = [1, 2, 1, 1]
            dilations = [1, 1, 2, 4]
        elif output_stride == 4:
            strides = [1, 1, 1, 1]
            dilations = [1, 2, 4, 8]
        else:
            raise NotImplementedError

        # Modules
        self.conv1 = nn.Conv2d(self.in_c, 64, kernel_size=7, stride=2, padding=3,
                                bias=False)
        self.bn1 = BatchNorm(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block[0], 64, layers[0], stride=strides[0], dilation=dilations[0], BatchNorm=BatchNorm)
        self.layer2 = self._make_layer(block[0], 128, layers[1], stride=strides[1], dilation=dilations[1], BatchNorm=BatchNorm)
        self.layer3 = self._make_layer(block[1], 256, layers[2], stride=strides[2], dilation=dilations[2], BatchNorm=BatchNorm)
        self.layer4 = self._make_MG_unit(block[0], 512, blocks=blocks, stride=strides[3], dilation=dilations[3], BatchNorm=BatchNorm)
        self._init_weight()

        self.pos_s16 = PA(512, 32)
        self.pos_s8 = PA(128, 32)
        self.pos_s4 = PA(64, 32)


    def _make_layer(self, block, planes, blocks, stride=1, dilation=1, BatchNorm=None):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                BatchNorm(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, dilation, downsample, BatchNorm))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation, BatchNorm=BatchNorm))

        return nn.Sequential(*layers)#将 layers 列表中的所有残差块组合成一个顺序模块

    def _make_MG_unit(self, block, planes, blocks, stride=1, dilation=1, BatchNorm=None):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                BatchNorm(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, dilation=blocks[0]*dilation,
                            downsample=downsample, BatchNorm=BatchNorm))
        self.inplanes = planes * block.expansion
        for i in range(1, len(blocks)):
            layers.append(block(self.inplanes, planes, stride=1,
                                dilation=blocks[i]*dilation, BatchNorm=BatchNorm))

        return nn.Sequential(*layers)

    def forward(self, input):
        x = self.conv1(input)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)   # | 4


        x = self.layer1(x)  # | 4
        low_level_feat2 = x

        x = self.layer2(x)  # | 8
        low_level_feat3 = x

        x = self.layer3(x)  # | 16
        x = self.layer4(x)  # | 16

        out_s16, out_s8, out_s4 = self.pos_s16(x), self.pos_s8(low_level_feat3), self.pos_s4(low_level_feat2)
        return out_s16, out_s8, out_s4


    def _init_weight(self):#通过遍历模型的所有子模块，对卷积层采用 Kaiming 初始化方式初始化权重，对批归一化层将权重初始化为 1，偏置初始化为 0
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _load_pretrained_model(self, model_path):#从指定的路径加载预训练模型的权重，并将这些权重应用到当前模型中
        pretrain_dict = model_zoo.load_url(model_path)
        model_dict = {}
        state_dict = self.state_dict()
        for k, v in pretrain_dict.items():
            if k in state_dict:
                model_dict[k] = v
        state_dict.update(model_dict)
        self.load_state_dict(state_dict)

def build_backbone(backbone, output_stride, BatchNorm, in_c=3):
    if backbone == 'resnet50':
        return ResNet50(output_stride, BatchNorm, in_c=in_c)
    elif backbone == 'resnet34':
        return ResNet34(output_stride, BatchNorm, in_c=in_c)
    elif backbone == 'resnet18':
        return ResNet18(output_stride, BatchNorm, in_c=in_c)
    else:
        raise NotImplementedError