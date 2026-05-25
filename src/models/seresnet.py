import torch.nn as nn
import torch
from ..utils import set_seed

# inplace ReLUs break Opacus backwards hooks,
# at least when following BN replaced by Identity
RELU_INPLACE = False

class SELayer(nn.Module):
    ''' Squeeze-and-Excitation block'''
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=RELU_INPLACE),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


def conv3x1(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv1d(in_planes, out_planes, kernel_size=7, stride=stride,
                     padding=3, bias=False)

def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv1d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class BasicBlock(nn.Module):
    '''The convolutional block implementation for Resnet 
    as its architecture uses the CNN blocks multiple times
    '''
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x1(inplanes, planes, stride) # 3x3 padding
        self.bn1 = nn.Identity() # 
        self.relu = nn.ReLU(inplace=RELU_INPLACE)
        self.conv2 = conv3x1(planes, planes)
        self.bn2 = nn.Identity()
        self.se = SELayer(planes)
        self.downsample = downsample
        self.stride = stride
        self.dropout = nn.Dropout(.2)
        
    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet(nn.Module):
    '''Class for implementing the ResNet architecture
    
    "The improved ResNet can be decomposed into....
     1) Feature extraction: 1 convolutional layers followed by a batch normalization layer, 
                            a ReLU activation function, a max pooling layer, 
                            N=8 residual blocks (= 2 convolutional layers, an SE block and an average pooling layer)
     2) Feature fusion: concatenates deep features from the previous part and 
                        the additional age and gender information
     3) Classifier: constitutes a fully connected layer and Sigmoid layer, 
                    outputs of the probabilities of belonging to a disease class" 
     (Zhao et al. 2022)

    Modified for differentially private training @UTU Health Tech group (Orabe et al. 2015)
    
    This version has feature fusion stripped out, ECG waveform only
    '''

    def __init__(self, planes, layers, in_channel=1, out_channel=10, zero_init_residual=False):
        super(ResNet, self).__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv1d(in_channel, 64, kernel_size=15, stride=2, padding=7, bias=False)
        self.bn1 = nn.Identity()
        self.relu = nn.ReLU(inplace=RELU_INPLACE)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(BasicBlock, planes[0], layers[0]) 
        self.layer2 = self._make_layer(BasicBlock, planes[1], layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock, planes[2], layers[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock, planes[3], layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(planes[3] * BasicBlock.expansion, out_channel)

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.Identity(),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x) # Input layer, convolution operation
        x = self.bn1(x) # Applies Batch Normalization over a 2D or 3D input
        x = self.relu(x) # Applies the rectified linear unit function element-wise
        x = self.maxpool(x) # Applies 1D max pooling over an input signal composed of several input planes

        x = self.layer1(x) # 2nd convolution layer -> output size 56x56 ()
        x = self.layer2(x) # 3rd convolution layer -> output size 28x28
        x = self.layer3(x) # 4th convolution layer -> output size 14x14
        x = self.layer4(x) # 5th convolution layer -> output size 7x7

        x = self.avgpool(x) # Applies a 1D adaptive average pooling over an input signal composed of several input planes
        x = x.view(x.size(0), -1)
        x = self.fc(x) # Fully connected layers, outputs

        return x

ARCH_PLANES = {
    "v1": [64, 128, 256, 512],
    "v2": [32, 64, 128, 256],
    "v3": [16, 32, 64, 128],
    "v4": [8, 16, 32, 64]
}

def resnet18(seed, arch="v4", **kwargs):
    """Constructing a ResNet-18 model.
    """
    set_seed(seed)
    model = ResNet(ARCH_PLANES[arch], [2, 2, 2, 2], **kwargs)
    return model

