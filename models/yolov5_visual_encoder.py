# coding=utf-8

import numpy as np
import torch
import torch.nn as nn
import pdb
import cv2
import pkg_resources as pkg
import argparse
import os
import matplotlib.pyplot as plt

## nms
import torchvision
import time


def box_iou(box1, box2, eps=1e-7):
    # https://github.com/pytorch/vision/blob/master/torchvision/ops/boxes.py
    """
    Return intersection-over-union (Jaccard index) of boxes.

    Both sets of boxes are expected to be in (x1, y1, x2, y2) format.

    Arguments:
        box1 (Tensor[N, 4])
        box2 (Tensor[M, 4])

    Returns:
        iou (Tensor[N, M]): the NxM matrix containing the pairwise
            IoU values for every element in boxes1 and boxes2
    """
    # inter(N,M) = (rb(N,M,2) - lt(N,M,2)).clamp(0).prod(2)
    (a1, a2), (b1, b2) = box1.unsqueeze(1).chunk(2, 2), box2.unsqueeze(0).chunk(2, 2)
    inter = (torch.min(a2, b2) - torch.max(a1, b1)).clamp(0).prod(2)

    # IoU = inter / (area1 + area2 - inter)
    return inter / ((a2 - a1).prod(2) + (b2 - b1).prod(2) - inter + eps)



def xywh2xyxy(x):
    """Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right."""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y


def autopad(k, p=None, d=1):
    """
    Pads kernel to 'same' output shape, adjusting for optional dilation; returns padding size.

    `k`: kernel, `p`: padding, `d`: dilation.
    """
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


def check_version(current="0.0.0", minimum="0.0.0", name="version ", pinned=False, hard=False, verbose=False):
    """Checks if the current version meets the minimum required version, exits or warns based on parameters."""
    current, minimum = (pkg.parse_version(x) for x in (current, minimum))
    result = (current == minimum) if pinned else (current >= minimum)  # bool
    s = f"WARNING ⚠️ {name}{minimum} is required by YOLOv5, but {name}{current} is currently installed"  # string
    if hard:
        assert result, emojis(s)  # assert min requirements met
    if verbose and not result:
        print(f"In check_version, warning:{s}")
    return result
    

class Conv(nn.Module):
    """Applies a convolution, batch normalization, and activation function to an input tensor in a neural network."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, in_ch, out_ch, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initializes a standard convolution layer with optional batch normalization and activation."""
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Applies a convolution followed by batch normalization and an activation function to the input tensor `x`."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Applies a fused convolution and activation function to the input tensor `x`."""
        return self.act(self.conv(x))
    

class Bottleneck(nn.Module):
    """Standard bottleneck"""
    def __init__(self, in_ch, out_ch, shortcut=True, g=1):
        super(Bottleneck, self).__init__()
        self.cv1 = Conv(in_ch, out_ch, k=1, s=1)
        self.cv2 = Conv(out_ch, out_ch, k=3, s=1, p=1)
        self.add = shortcut and in_ch == out_ch

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions"""
    def __init__(self, in_ch, out_ch, n=1, shortcut=True):
        super(C3, self).__init__()
        hidden_ch = out_ch // 2
        self.cv1 = Conv(in_ch, hidden_ch, k=1)
        self.cv2 = Conv(in_ch, hidden_ch, k=1)
        self.cv3 = Conv(2 * hidden_ch, out_ch, k=1)
        self.m = nn.Sequential(*[Bottleneck(hidden_ch, hidden_ch, shortcut=shortcut) for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))

class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast"""
    def __init__(self, in_ch, out_ch, k=5):
        super(SPPF, self).__init__()
        hidden_ch = in_ch // 2
        self.cv1 = Conv(in_ch, hidden_ch, k=1)
        self.cv2 = Conv(hidden_ch * 4, out_ch, k=1)
        self.max_pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.max_pool(x)
        y2 = self.max_pool(y1)
        y3 = self.max_pool(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))

## v1
class Proto(nn.Module):
    def __init__(self, in_ch, hidden_ch=320, nm=32):
        super(Proto, self).__init__()
        self.cv1 = Conv(in_ch, hidden_ch, k=3, s=1, p=1)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(hidden_ch, hidden_ch, k=3, s=1, p=1)
        self.cv3 = Conv(hidden_ch, nm, k=1, s=1, p=0)

    def forward(self, x):
        x = self.cv1(x)
        x = self.up(x)
        x = self.cv2(x)
        return self.cv3(x)



class Detect(nn.Module):
    """YOLOv5 Detect head for processing input tensors and generating detection outputs in object detection models."""

    stride = None  # strides computed during build
    dynamic = False  # force grid reconstruction
    export = False  # export mode

    def __init__(self, num_classes=80, anchors=(), ch=(), inplace=True):
        """Initializes YOLOv5 detection layer with specified classes, anchors, channels, and inplace operations."""
        super().__init__()
        self.num_classes = num_classes  # number of classes
        self.no = num_classes + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [torch.empty(0) for _ in range(self.nl)]  # init grid
        self.anchor_grid = [torch.empty(0) for _ in range(self.nl)]  # init anchor grid
        self.register_buffer("anchors", torch.tensor(anchors).float().view(self.nl, -1, 2))  # shape(nl,na,2)
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)  # output conv
        self.inplace = inplace  # use inplace ops (e.g. slice assignment)
        self.stride = [8,16,32]

    def forward(self, x):
        """
        x: list of feature maps, each shape [B, C, H, W]
        训练/推理时：features始终为head输入的原始特征图list
        """
        print("In Detect:")
        z = []  # inference output  ### 这是展平后的结果
        pred_new = []   ### 这是包含空间结构的信息，用于可视化

        for i in range(self.nl):
            print(f'i:{i}, x[i].shape:{x[i].shape}')
            # x[0]: torch.Size([1, 320, 52, 52])->torch.Size([1, 351, 52, 52])->torch.Size([1, 3, 52, 52, 117])
            #### [torch.Size([1, 3, 52, 52, 117]), torch.Size([1, 3, 26, 26, 117]), torch.Size([1, 3, 13, 13, 117])]
            x[i] = self.m[i](x[i])  # conv
            bs, _, ny, nx = x[i].shape  # x(bs,255,20,20) to x(bs,3,20,20,85)
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

            if self.dynamic or self.grid[i].shape[2:4] != x[i].shape[2:4]:
                self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)
            # decode predictions
            if isinstance(self, Yolov5SegHead):
                xy, wh, conf, mask = x[i].split((2, 2, self.num_classes + 1, self.no - self.num_classes - 5), 4)
                xy = (xy.sigmoid() * 2 + self.grid[i]) * self.stride[i]
                wh = (wh.sigmoid() * 2) ** 2 * self.anchor_grid[i]
                y = torch.cat((xy, wh, conf.sigmoid(), mask), 4)
                print("there there there")
            else:
                xy, wh, conf = x[i].sigmoid().split((2, 2, self.num_classes + 1), 4)
                xy = (xy * 2 + self.grid[i]) * self.stride[i]
                wh = (wh * 2) ** 2 * self.anchor_grid[i]
                y = torch.cat((xy, wh, conf), 4)
            z.append(y.view(bs, self.na * nx * ny, self.no))
            print(f"{i}, z[i].shape:{z[i].shape}")
            # pred_new.append(y.view(bs, nx*ny, self.na, self.no))
        ### z: [torch.Size([1, 8112, 117]), torch.Size([1, 2028, 117]), torch.Size([1, 507, 117])]
        ### 117 = 5(xywh,confidence) + 80(class) + 32(mask)

        # 原官方版本
        # return x if self.training else (torch.cat(z, 1),) if self.export else (torch.cat(z, 1), x)
        # return z, pred_new
        return torch.cat(z, 1), x

    def _make_grid(self, nx=20, ny=20, i=0, torch_1_10=check_version(torch.__version__, "1.10.0")):
        """Generates a mesh grid for anchor boxes with optional compatibility for torch versions < 1.10."""
        # 创建坐标网格 grid， 里面包括每个网格重心的位置
        # 创建锚框尺寸网格 anchor_grid， 锚框尺寸是每个位置的预设框大小
        d = self.anchors[i].device
        t = self.anchors[i].dtype
        shape = 1, self.na, ny, nx, 2  # grid shape
        y, x = torch.arange(ny, device=d, dtype=t), torch.arange(nx, device=d, dtype=t)
        yv, xv = torch.meshgrid(y, x, indexing="ij") if torch_1_10 else torch.meshgrid(y, x)  # torch>=0.7 compatibility
        grid = torch.stack((xv, yv), 2).expand(shape) - 0.5  # add grid offset, i.e. y = 2.0 * x - 0.5
        anchor_grid = (self.anchors[i] * self.stride[i]).view((1, self.na, 1, 1, 2)).expand(shape)
        return grid, anchor_grid


class Yolov5SegHead(Detect):
    def __init__(self, ch=[320, 640, 1280], num_classes=80, nm=32, anchors=None, training=False, inplace=True):
        super().__init__(num_classes, anchors, ch, inplace)
        if anchors is None:
            # 如下三行分别为 P3-anchor， P4-anchor, P5-anchor，每层都是3个anchor；
            # anchor的宽高为 (10,13), (16,30), (33,23) ...
            anchors = [[10, 13, 16, 30, 33, 23],
                       [30, 61, 62, 45, 59, 119],
                       [116, 90, 156, 198, 373, 326]]
        self.register_buffer("anchors", torch.tensor(anchors).float().view(len(ch), -1, 2))
        self.nm = nm
        self.num_classes = num_classes
        self.no = num_classes + nm + 5
        self.na = 3
        self.m = nn.ModuleList([nn.Conv2d(x, self.no*self.na, 1) for x in ch])
        self.proto = Proto(ch[0], nm=nm)
        self.training = training
        self.grid = [torch.empty(0) for _ in range(len(ch))]
        self.anchor_grid = [torch.empty(0) for _ in range(len(ch))]
        self.export = False
        self.detect = Detect.forward
        self.stride = [8, 16, 32]

    def forward(self, x):
        """
        x: list of 3 feature maps [B, C, H, W]
        (Pdb) p x[0].shape
        torch.Size([1, 320, 52, 52])
        (Pdb) p x[1].shape
        torch.Size([1, 640, 26, 26])
        (Pdb) p x[2].shape
        torch.Size([1, 1280, 13, 13])

        返回 (predictions, features, proto_mask, boxes_output)
        features为head输入的原始特征图list
        """
        print("In Segment")
        print(f"Begin -- len(x):{len(x)}, x[0].shape:{x[0].shape}, x[1].shape:{x[1].shape}, x[2].shape:{x[2].shape}")
        proto_mask = self.proto(x[0])  # [B, nm, H, W] = torch.Size([1, 32, 104, 104])
        # output, boxes_output = self.detect(self, x)
        # return proto_mask, output, boxes_output
        cat_z, new_x = self.detect(self, x)
        print(f"End -- x[0].shape:{cat_z.shape}, len(x[1]):{len(new_x)}, x[1][0].shape:{new_x[0].shape}, x[1][1].shape:{new_x[1].shape}, x[1][2].shape:{new_x[2].shape}, p.shape:{proto_mask.shape}")
        print()
        return proto_mask, cat_z, new_x



class Concat(nn.Module):
    def __init__(self, dimension=1):
        super(Concat, self).__init__()
        self.d = dimension

    def forward(self, x):
        return torch.cat(x, self.d)

    

class YOLOv5Seg(nn.Module):
    """Complete YOLOv5-seg model implementation"""
    def __init__(self, num_classes, training=False):
        super(YOLOv5Seg, self).__init__()
        self.model = create_yolov5x_seg_model()  # 返回一个nn.ModuleList
        self.training = training
    
    def forward(self, x, targets=None, epoch=0):
        """
        YOLOv5-seg forward pass，输出风格与YOLOv3一致：
        返回：
            detections: 检测头输出（拼接后）
            features: 三个检测头的特征图list
            proto_mask: 分割原型掩码
        """
        feature_output = []  # 存储三个检测头的特征图
        route_layers = []    # 存储路由层特征用于特征融合
        # 遍历所有模块
        for i, module in enumerate(self.model):
            # 处理特征融合点
            if i == 12:  # Concat(P4 + upsampled P5)
                # print(f"In [{i}], x.shape:{x.shape}, route_layers[1].shape:{route_layers[1].shape}")
                x = torch.cat([x, route_layers[1]], dim=1)  # 使用索引1的特征图
            elif i == 16:  # Concat(P3 + upsampled P4)
                #print(f"In [{i}], x.shape:{x.shape}, route_layers[0].shape:{route_layers[0].shape}")
                x = torch.cat([x, route_layers[0]], dim=1)  # 使用索引0的特征图
            elif i == 19:  # Concat(P4 + downsampled P3)
                #print(f"In [{i}], x.shape:{x.shape}, route_layers[3].shape:{route_layers[3].shape}")
                x = torch.cat([x, route_layers[3]], dim=1)  # 使用索引3的特征图
                #print(f"after: x.shape:{x.shape}")
            elif i == 22:  # Concat(P5 + downsampled P4)
                #print(f"In [{i}], x.shape:{x.shape}, route_layers[2].shape:{route_layers[2].shape}")
                x = torch.cat([x, route_layers[2]], dim=1)  # 使用索引4的特征图
                #print(f"after: x.shape:{x.shape}")
            elif i==24:
                break
            else:
                x = module(x)
            
            # if i in [4, 6, 10, 14, 17, 20, 23]:  # 关键路由点
            if i in [4, 6, 10, 14, 17, 20, 23]:  # 0721
                route_layers.append(x)
            
            # 保存用于分割头的特征图
            if i in [17, 20, 23]:  # 三个不同尺度的特征图
                feature_output.append(x)
        '''
        In [12], x.shape:torch.Size([1, 640, 40, 40]), route_layers[1].shape:torch.Size([1, 640, 40, 40])
        In [16], x.shape:torch.Size([1, 320, 80, 80]), route_layers[0].shape:torch.Size([1, 320, 80, 80])
        In [19], x.shape:torch.Size([1, 320, 40, 40]), route_layers[3].shape:torch.Size([1, 320, 40, 40])
        after: x.shape:torch.Size([1, 640, 40, 40])
        In [22], x.shape:torch.Size([1, 640, 20, 20]), route_layers[2].shape:torch.Size([1, 640, 20, 20])
        after: x.shape:torch.Size([1, 1280, 20, 20])
        '''
        # print("1"*20)
        # print(f"feature_output[0].shape:{feature_output[0].shape}")
        # print(f"feature_output[1].shape:{feature_output[1].shape}")
        # print(f"feature_output[2].shape:{feature_output[2].shape}")
        '''
        feature_output[0].shape:torch.Size([1, 320, 52, 52])
        feature_output[1].shape:torch.Size([1, 640, 26, 26])
        feature_output[2].shape:torch.Size([1, 1280, 13, 13])
        '''
   
        # 处理分割头 (索引24)
        # 创建深拷贝，避免被Detect.forward修改
        out_feature_output = [feat.clone() for feat in feature_output]
        seg_module = self.model[24]
        assert isinstance(seg_module, Yolov5SegHead), "Error: YOLOv5Seg module[24] is not a Yolov5SegHead Class."
        proto_mask, output, boxes_output = seg_module(feature_output)
        # print("2"*20)
        # print(f"feature_output[0].shape:{feature_output[0].shape}")
        # print(f"feature_output[1].shape:{feature_output[1].shape}")
        # print(f"feature_output[2].shape:{feature_output[2].shape}")
        return out_feature_output, proto_mask, output, boxes_output
        # 模型的输出其实是，模型获取的特征、mask结果、box和置信度结果（多个锚框多尺度下的）
        
        
        # seg_output, proto = seg_module(feature_output)  ### feature_output是一个列表
        # ### seg_output是list,[[4,13,13,351],[4,26,26,351],[4,52,52,351]]
        # ### p3是低级特征，尺寸较大，p5是高级特征，尺寸较小
        # seg_output_flat = torch.cat([o.view(o.shape[0], -1, o.shape[-1]) for o in seg_output], dim=1)
        # # return seg_output, seg_output_flat, feature_output, boxes_output, proto
        # boxes_all = seg_output_flat
        # x_ = feature_output
        # boxes_sml = [seg_output[0], seg_output[1], seg_output[2]]
        # return boxes_all, x_, boxes_sml, proto

        # # 将每个尺度的结果展平后拼接起来, seg_output_flat的大小变为[B,N,D]=torch.Size([4, 3549, 351])
        #     seg_output_flat = torch.cat([o.view(o.shape[0], -1, o.shape[-1]) for o in seg_output], dim=1)
        # torch.cat(output,1)

        # detections.shape=torch.Size([1, 8400, 351])
        # feature_output[0].shape=torch.Size([1, 320, 80, 80]), torch.Size([1, 640, 40, 40]), torch.Size([1, 1280, 20, 20])
        # boxes_output = []
        # proto.shape = torch.Size([1, 32, 160, 160])


def create_yolov5x_seg_model():
    mlist = nn.ModuleList()
    # 1.Backbone（CSPDarknet）
    # 0: Stem Layer
    mlist.append(Conv(in_ch=3, out_ch=80, k=6, s=2, p=2))  # Conv(3, 80, 6, 2, 2)
    # 1: Downsample Layer 1
    mlist.append(Conv(in_ch=80, out_ch=160, k=3, s=2, p=1))  # Conv(80, 160, 3, 2, 1)
    # 2: C3 Block (Stage 1)
    mlist.append(C3(in_ch=160, out_ch=160, n=4, shortcut=True))  # C3(160, 160, 4)
    # 3: Downsample Layer 2
    mlist.append(Conv(in_ch=160, out_ch=320, k=3, s=2, p=1))  # Conv(160, 320, 3, 2, 1)
    # 4: C3 Block (Stage 2)
    mlist.append(C3(in_ch=320, out_ch=320, n=8, shortcut=True))  # C3(320, 320, 12)
    # 5: Downsample Layer 3
    mlist.append(Conv(in_ch=320, out_ch=640, k=3, s=2, p=1))  # Conv(320, 640, 3, 2, 1)
    # 6: C3 Block (Stage 3)
    mlist.append(C3(in_ch=640, out_ch=640, n=12, shortcut=True))  # C3(640, 640, 12)
    # 7: Downsample Layer 4
    mlist.append(Conv(in_ch=640, out_ch=1280, k=3, s=2, p=1))  # Conv(640, 1280, 3, 2, 1)
    # 8: C3 Block (Stage 4)
    mlist.append(C3(in_ch=1280, out_ch=1280, n=4, shortcut=True))  # C3(1280, 1280, 4)

    # 2.Neck(FPN+PAN)
    # 9: SPPF Layer
    mlist.append(SPPF(in_ch=1280, out_ch=1280, k=5))  # SPPF(1280, 1280)
    # 10: Feature Reduction
    mlist.append(Conv(in_ch=1280, out_ch=640, k=1, s=1))  # Conv(1280, 640, 1)
    # 11: Upsample (P5 -> P4)
    mlist.append(nn.Upsample(scale_factor=2, mode='nearest'))  # Upsample
    # 12: Concat (P4 + upsampled P5)
    mlist.append(Concat(dimension=1))  # Concat(dim=1)
    # 13: C3 Block (Top-down path 1)
    mlist.append(C3(in_ch=1280, out_ch=640, n=4, shortcut=False))  # C3(1280, 640, 4, False)
    # 14: Feature Reduction
    mlist.append(Conv(in_ch=640, out_ch=320, k=1, s=1))  # Conv(640, 320, 1)
    # 15: Upsample (P4 -> P3)
    mlist.append(nn.Upsample(scale_factor=2, mode='nearest'))
    # 16: Concat (P3 + upsampled P4)
    mlist.append(Concat(dimension=1))  # Concat(dim=1)
    # 17: C3 Block (Top-down path 2)
    mlist.append(C3(in_ch=640, out_ch=320, n=4, shortcut=False))  # C3(640, 320, 4, False)
    # 18: Downsample (P3 -> P4)
    mlist.append(Conv(in_ch=320, out_ch=320, k=3, s=2, p=1))  # Conv(320, 320, 3, 2, 1)
    # 19: Concat (P4 + downsampled P3)
    mlist.append(Concat(dimension=1))  # Concat(dim=1)
    # 20: C3 Block (Bottom-up path 1)
    mlist.append(C3(in_ch=640, out_ch=640, n=4, shortcut=False))  # C3(640, 640, 4, False)
    # 21: Downsample (P4 -> P5)
    mlist.append(Conv(in_ch=640, out_ch=640, k=3, s=2, p=1))  # Conv(640, 640, 3, 2, 1)
    # 22: Concat (P5 + downsampled P4)
    mlist.append(Concat(dimension=1))  # Concat(dim=1)
    # 23: C3 Block (Bottom-up path 2)
    mlist.append(C3(in_ch=1280, out_ch=1280, n=4, shortcut=False))  # C3(1280, 1280, 4, False)
    # 24: Yolov5SegHead Head
    anchors = [[10, 13, 16, 30, 33, 23],
                       [30, 61, 62, 45, 59, 119],
                       [116, 90, 156, 198, 373, 326]]

    mlist.append(Yolov5SegHead(ch=[320, 640, 1280], num_classes=80, nm=32, anchors=anchors))  # Yolov5SegHead head
    return mlist


def preprocess_image(img_path, device, img_size=640):
    """Preprocess image for YOLOv5 input"""
    # Read image
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Failed to read image: {img_path}")
    
    # Convert color space
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize and pad
    h, w = img.shape[:2]
    scale = min(img_size / w, img_size / h)
    nw, nh = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (nw, nh))
    
    # Pad to square
    dw, dh = (img_size - nw) // 2, (img_size - nh) // 2
    img_padded = cv2.copyMakeBorder(
        img_resized, dh, img_size-nh-dh, dw, img_size-nw-dw,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    
    # Convert to tensor
    tensor = torch.from_numpy(img_padded).permute(2, 0, 1)
    tensor = tensor.float().div(255).unsqueeze(0)
    
    # Normalize (YOLOv5 parameters)
    tensor = (tensor - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / \
             torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    
    return tensor.to(device)



def process_mask(protos, masks_in, bboxes, shape, upsample=True):
    """
    protos: [32, H, W]
    masks_in: [n, 32]
    bboxes: [n, 4]
    shape: (h, w)
    """
    c, mh, mw = protos.shape
    ih, iw = shape
    masks = (masks_in @ protos.reshape(c, -1)).sigmoid().reshape(-1, mh, mw)
    # 这里不做box裁剪，直接上采样
    if upsample:
        masks = torch.nn.functional.interpolate(masks.unsqueeze(0), size=shape, mode='bilinear', align_corners=False)[0]
    return masks


# if __name__=="__main__":
#     parser = argparse.ArgumentParser(description="YOLOv5分割推理可视化")
#     parser.add_argument('--img', type=str, required=True, help='输入图片路径')
#     parser.add_argument('--out', type=str, default='output_mask.jpg', help='输出图片路径')
#     parser.add_argument('--device', type=str, default='cuda', help='推理设备')
#     parser.add_argument('--img_size', type=int, default=640, help='输入图片尺寸')
#     parser.add_argument('--conf_thres', type=float, default=0.25, help='置信度阈值')
#     args = parser.parse_args()

#     # 1. 预处理图片
#     img_tensor = preprocess_image(args.img, args.device, img_size=args.img_size)
#     img_raw = cv2.imread(args.img)
#     img_raw = cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB)
#     h, w = img_raw.shape[:2]

#     # 2. 加载模型
#     model = YOLOv5Seg(num_classes=80, training=False).to(args.device)
#     model.eval()
#     num_classes=80
#     with torch.no_grad():
#         feature_output, proto_mask, output, boxes_output = model(img_tensor)
#         pred = torch.cat(output, dim=1) # [1,10647,117]
#         pred = pred[0] # [10647,117]
#         boxes = pred[:, 0:4]
#         objectness = pred[:, 4]
#         class_probs = pred[:, 5:5+num_classes]
#         class_conf, class_pred = class_probs.max(1)
#         conf = objectness * class_conf
#         # 只保留 conf > conf_thres 的目标
#         # --- 热力图可视化 ---
#         # output[0]: [1, 8112, 117] -> 52x52x3 anchors
#         # output[1]: [1, 2028, 117] -> 26x26x3
#         # output[2]: [1, 507, 117]  -> 13x13x3
#         for i, o in enumerate(output):
#             o = o[0]  # [N, 117]
#             obj = o[:, 4]
#             cls = o[:, 5:5+num_classes]
#             cls_conf, _ = cls.max(1)
#             conf_map = (obj * cls_conf).cpu().numpy()
#             # reshape为[anchor, h, w]，再max-pool到[h, w]
#             if i == 0:
#                 h, w = 52, 52
#             elif i == 1:
#                 h, w = 26, 26
#             else:
#                 h, w = 13, 13
#             conf_map = conf_map.reshape(3, h, w)
#             conf_map_max = conf_map.max(axis=0)  # [h, w]

#             # plt.figure(figsize=(6, 6))
#             # plt.title(f"Heatmap S{i+1} ({h}x{w})")
#             # plt.imshow(conf_map_max, cmap='hot', interpolation='nearest')
#             # plt.colorbar()
#             # --- 新增：插值到原图大小 ---
#             conf_map_resized = cv2.resize(conf_map_max, (img_raw.shape[1], img_raw.shape[0]), interpolation=cv2.INTER_LINEAR)
#             # 1. 保存单独热力图
#             plt.figure(figsize=(8, 8))
#             plt.title(f"Heatmap S{i+1} (upsampled)")
#             im = plt.imshow(conf_map_resized, cmap='hot', interpolation='nearest')
#             plt.colorbar(im)
#             plt.savefig(f"/data2/lv/DViN/predict/yolo/new_heatmap_s{i+1}.png")
#             plt.close()
#             # 2. 叠加到原图
#         #     norm_map = (conf_map_resized - conf_map_resized.min()) / (conf_map_resized.ptp() + 1e-6)
#         #     heatmap_uint8 = np.uint8(norm_map * 255)
#         #     heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
#         #     overlay = cv2.addWeighted(img_raw, 0.6, heatmap_color, 0.4, 0)
#         #     overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
#         #     cv2.imwrite(f"/data2/lv/DViN/predict/yolo/new_heatmap_overlay_s{i+1}.png", overlay_bgr)
#         # # --- 继续原有mask流程 ---
#         keep = conf > args.conf_thres
#         pred = pred[keep]
#         # 后续NMS和mask生成
#         if keep.sum() == 0:
#             print("未检测到目标，未生成分割掩码.")
#             exit(0)
#         mask_coef = pred[keep, 85:117]  # [n, 32]
#         boxes = pred[keep, :4]          # [n, 4]
#         # 2. 生成所有目标的mask
#         masks = process_mask(proto_mask[0], mask_coef, boxes, (img_raw.shape[0], img_raw.shape[1]), upsample=True)  # [n, h, w]
#         # masks = (masks.cpu().numpy() > 0.5).astype(np.uint8)  # [n, h, w]
#         # # 3. 合并所有目标mask
#         # mask = np.any(masks, axis=0).astype(np.uint8) * 255
#         masks_np = masks.cpu().numpy()
#         mask_mean = masks_np.mean(axis=0)  # [h, w]
#         plt.figure(figsize=(8, 8))
#         plt.title("All Masks Mean Heatmap")
#         im = plt.imshow(mask_mean, cmap='hot', interpolation='nearest')
#         plt.colorbar(im)
#         plt.savefig("/data2/lv/DViN/predict/yolo/mask_heatmap_mean.png")
#         plt.close()
#     # 4. 可视化叠加
#     color_mask = np.zeros_like(img_raw)
#     color_mask[:, :, 0] = 255  # 红色
#     alpha = 0.5
#     img_vis = img_raw.copy()
#     img_vis[mask == 255] = cv2.addWeighted(img_raw, 1 - alpha, color_mask, alpha, 0)[mask == 255]

#     # 5. 保存结果
#     os.makedirs(os.path.dirname(args.out), exist_ok=True)
#     img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)
#     cv2.imwrite(args.out, img_vis)
#     print(f"可视化结果已保存到: {args.out}")

# '''
#     (Pdb) p feature_output[0].shape
#     torch.Size([1, 320, 52, 52])
#     (Pdb) p feature_output[1].shape
#     torch.Size([1, 640, 26, 26])
#     (Pdb) p feature_output[2].shape
#     torch.Size([1, 1280, 13, 13])

#     (Pdb) proto_mask.shape
#     torch.Size([1, 32, 104, 104])

#     (Pdb) p output[0].shape
#     torch.Size([1, 8112, 117])
#     (Pdb) p output[1].shape
#     torch.Size([1, 2028, 117])
#     (Pdb) p output[2].shape
#     torch.Size([1, 507, 117])
#     feature_output, proto_mask, output, boxes_output = model(img_tensor)
# '''


def non_max_suppression(
    prediction,
    conf_thres=0.25,
    iou_thres=0.45,
    classes=None,
    agnostic=False,
    multi_label=False,
    labels=(),
    max_det=300,
    nm=0,  # number of masks
):
    assert 0 <= conf_thres <= 1, f"Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0"
    assert 0 <= iou_thres <= 1, f"Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0"
    if isinstance(prediction, (list, tuple)):  # YOLOv5 model in validation model, output = (inference_out, loss_out)
        prediction = prediction[0]  # select only inference output

    device = prediction.device
    mps = "mps" in device.type  # Apple MPS
    if mps:  # MPS not fully supported yet, convert tensors to CPU before NMS
        prediction = prediction.cpu()
    bs = prediction.shape[0]  # batch size
    nc = prediction.shape[2] - nm - 5  # number of classes
    xc = prediction[..., 4] > conf_thres  # candidates

    max_wh = 7680  # (pixels) maximum box width and height
    max_nms = 30000  # maximum number of boxes into torchvision.ops.nms()
    time_limit = 0.5 + 0.05 * bs  # seconds to quit after
    redundant = True  # require redundant detections
    multi_label &= nc > 1  # multiple labels per box
    merge = False  # use merge-NMS

    t = time.time()
    mi = 5 + nc  # mask start index
    output = [torch.zeros((0, 6 + nm), device=prediction.device)] * bs

    for xi, x in enumerate(prediction):  # image index, image inference
        x = x[xc[xi]]  # confidence

        # Cat apriori labels if autolabelling
        if labels and len(labels[xi]):
            lb = labels[xi]
            v = torch.zeros((len(lb), nc + nm + 5), device=x.device)
            v[:, :4] = lb[:, 1:5]  # box
            v[:, 4] = 1.0  # conf
            v[range(len(lb)), lb[:, 0].long() + 5] = 1.0  # cls
            x = torch.cat((x, v), 0)

        # If none remain process next image
        if not x.shape[0]:
            continue

        # Compute conf
        x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

        # Box/Mask
        box = xywh2xyxy(x[:, :4])  # center_x, center_y, width, height) to (x1, y1, x2, y2)
        mask = x[:, mi:]  # zero columns if no masks

        # Detections matrix nx6 (xyxy, conf, cls)
        if multi_label:
            i, j = (x[:, 5:mi] > conf_thres).nonzero(as_tuple=False).T
            x = torch.cat((box[i], x[i, 5 + j, None], j[:, None].float(), mask[i]), 1)
        else:  # best class only
            conf, j = x[:, 5:mi].max(1, keepdim=True)
            x = torch.cat((box, conf, j.float(), mask), 1)[conf.view(-1) > conf_thres]

        # Filter by class
        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
        x = x[x[:, 4].argsort(descending=True)[:max_nms]]  # sort by confidence and remove excess boxes

        # Batched NMS
        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores

        # 执行NMS
        i = ops.nms(boxes, scores, iou_thres)
        i = i[:max_det]  # limit detections

        # 合并NMS（可选）
        if merge and (1 < n < 3e3):  # Merge NMS (boxes merged using weighted mean)
            iou = box_iou(boxes[i], boxes) > iou_thres  # iou matrix
            weights = iou * scores[None]  # box weights
            x[i, :4] = torch.mm(weights, x[:, :4]).float() / weights.sum(1, keepdim=True)  # merged boxes
            if redundant:
                i = i[iou.sum(1) > 1]  # require redundancy

        output[xi] = x[i]
        if mps:
            output[xi] = output[xi].to(device)
        if (time.time() - t) > time_limit:
            print(f"WARNING ⚠️ NMS time limit {time_limit:.3f}s exceeded")
            break  # time limit exceeded

    return output


def process_mask(protos, masks_in, bboxes, shape, upsample=False):
    """
    YOLOv5官方掩码处理函数
    protos: [mask_dim, mask_h, mask_w] 原型掩码
    masks_in: [n, mask_dim] 掩码系数
    bboxes: [n, 4] 边界框 (xyxy格式)
    shape: 原始图像尺寸 (h, w)
    upsample: 是否上采样到原始尺寸
    """
    c, mh, mw = protos.shape
    ih, iw = shape
    
    # 1. 组合原型掩码生成基础掩码
    masks = (masks_in @ protos.float().view(c, -1)).sigmoid().view(-1, mh, mw)
    
    # 2. 计算特征图空间中的边界框
    downsampled_bboxes = bboxes.clone()
    downsampled_bboxes[:, 0] *= mw / iw  # x1
    downsampled_bboxes[:, 1] *= mh / ih  # y1
    downsampled_bboxes[:, 2] *= mw / iw  # x2
    downsampled_bboxes[:, 3] *= mh / ih  # y2
    
    # 3. 裁剪掩码
    masks = crop_mask(masks, downsampled_bboxes)
    
    # 4. 上采样到原始尺寸
    if upsample:
        masks = F.interpolate(masks[None], shape, mode="bilinear", align_corners=False)[0]
    
    # 5. 二值化处理
    return masks.gt_(0.5)


def crop_mask(masks, boxes):
    """
    根据边界框裁剪掩码
    masks: [n, h, w] 输入掩码
    boxes: [n, 4] 边界框 (xyxy格式)
    """
    n, h, w = masks.shape
    x1, y1, x2, y2 = torch.chunk(boxes[:, :, None], 4, 1)  # x1 shape (n,1,1)
    r = torch.arange(w, device=masks.device, dtype=x1.dtype)[None, None, :]  # rows shape (1,1,w)
    c = torch.arange(h, device=masks.device, dtype=x1.dtype)[None, :, None]  # cols shape (1,h,1)
    return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="YOLOv5分割推理可视化")
    parser.add_argument('--img', type=str, required=True, help='输入图片路径')
    parser.add_argument('--out', type=str, default='output_mask.jpg', help='输出图片路径')
    parser.add_argument('--device', type=str, default='cuda', help='推理设备')
    parser.add_argument('--img_size', type=int, default=416, help='输入图片尺寸')
    parser.add_argument('--conf_thres', type=float, default=0.25, help='置信度阈值')
    args = parser.parse_args()

    # 1. 预处理图片
    img_tensor = preprocess_image(args.img, args.device, img_size=args.img_size)
    img_raw = cv2.imread(args.img)
    img_raw = cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB)
    h, w = img_raw.shape[:2]

    # 2. 加载模型
    model = YOLOv5Seg(num_classes=80, training=False).to(args.device)
    model.eval()
    num_classes=80
    conf_thres = 0.25
    iou_thres = 0.25
    import torchvision.ops as ops
    import torch.nn.functional as F
    # non_max_suppression函数期望的输入是一个形状为(batch_size, num_anchors, num_classes+5+nm)的张量。
    with torch.no_grad():
        # 模型前向传播
        feature_output, proto_mask, output, boxes_output = model(img_tensor)
        pred = torch.cat(output, dim=1)  # [1, 10647, 117]
        print(f"before nms, pred:{pred.shape}")
        nms_results=non_max_suppression(prediction=pred, conf_thres=conf_thres, iou_thres=iou_thres, classes=None, agnostic=False, multi_label=False, labels=(), max_det=300, nm=32)
        detections = nms_results[0]
        final_boxes = detections[:, :4]         # [n, 4]
        final_conf = detections[:, 4]           # [n]
        final_class_ids = detections[:, 5]      # [n] (整数)
        final_mask_coeff = detections[:, 6:38]  # [n, 32]

        orig_h, orig_w = img_tensor.shape[2:]
        protos = proto_mask.squeeze(0)  # [32, 104, 104]
        instance_masks = process_mask(
            protos=protos,
            masks_in=final_mask_coeff,
            bboxes=final_boxes,
            shape=(orig_h, orig_w),
            upsample=True)
        
        print(f"after nms: {len(final_boxes)}")
       
        results = {
            "boxes": final_boxes,        # 边界框 (xyxy格式)
            "confidences": final_conf,    # 置信度分数
            "class_ids": final_class_ids, # 类别ID
            "masks": instance_masks,  # 实例掩码 [n, H, W]
            "proto_mask": proto_mask      # 原始原型掩码
        }
        print("111")

# # python yolov5_visual_encoder.py --img /data/lv/expr/TRIS/figs/demo.png --out /data2/lv/DViN/predict/yolo/0721.jpg --device cuda --img_size 416 --conf_thres 0.2
