import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import pdb

def extract_position(sent):
    return (0,0)

def gen_dir_mask(sentences,h,w,device):  # 获取空间矩阵
    B=len(sentences)
    
    # 确保device是字符串形式
    if isinstance(device, torch.device):
        device = str(device)

    # 生成坐标网格（只需要生成一次）
    x = torch.linspace(0, 1, w, device=device)
    y = torch.linspace(0, 1, h, device=device)
    grid_y, grid_x = torch.meshgrid(y, x)
    # 初始化batch mask
    masks = torch.zeros((B, h, w), device=device)
    # 获取每个句子的方位
    positions = [extract_position(sent) for sent in sentences]

    position_map = {
        (0, 0): "top_left",
        (1, 0): "top",
        (2, 0): "top_right",
        (0, 1): "left",
        (1, 1): "middle",
        (2, 1): "right",
        (0, 2): "bottom_left",
        (1, 2): "bottom",
        (2, 2): "bottom_right"
    }
   
    for b, pos in enumerate(positions):
        direction = position_map[pos['x'], pos['y']]
         # 根据不同方位生成渐变mask
        if direction == "left":
            masks[b] = 1 - grid_x
        elif direction == "right":
            masks[b] = grid_x
        elif direction == "top":
            masks[b] = 1 - grid_y
        elif direction == "bottom":
            masks[b] = grid_y
        elif direction == "middle":
            center_x, center_y = 0.5, 0.5
            dist_from_center = torch.sqrt((grid_x - center_x)**2 + (grid_y - center_y)**2)
            masks[b] = 1 - torch.clamp(dist_from_center * 2, 0, 1)
        elif direction == "top_left":
            masks[b] = (1 - grid_x) * (1 - grid_y)
        elif direction == "top_right":
            masks[b] = grid_x * (1 - grid_y)
        elif direction == "bottom_left":
            masks[b] = (1 - grid_x) * grid_y
        elif direction == "bottom_right":
            masks[b] = grid_x * grid_y
        else:
            # 默认为中心渐变
            center_x, center_y = 0.5, 0.5
            dist_from_center = torch.sqrt((grid_x - center_x)**2 + (grid_y - center_y)**2)
            masks[b] = 1 - torch.clamp(dist_from_center * 2, 0, 1)

    # 使用sigmoid函数使渐变更平滑
    masks = torch.sigmoid(masks * 10 - 5)
    
    return masks


def getContrast(vis_emb, lan_emb):
    # print('vis_emb', vis_emb.cpu())
    # print('lan_emb', lan_emb.cpu())
    # print('vis_emb.isnan()', torch.isnan(vis_emb.cpu()).any())
    # print('lan_emb.isnan()', torch.isnan(lan_emb.cpu()).any())
    # print('vis_emb.isinf()', torch.isinf(vis_emb.cpu()).any())
    # print('lan_emb.isinf()', torch.isinf(lan_emb.cpu()).any())
    # print('vis_emb.dtype', vis_emb.dtype)
    # print('lan_emb.dtype', lan_emb.dtype)
    # pdb.set_trace()
    # sim_map = torch.einsum('bkd, byd -> byk', vis_emb, lan_emb)
    sim_map = torch.bmm(lan_emb, vis_emb.transpose(1,2))
    batchsize = sim_map.shape[0]
    max_sims,_ = sim_map.topk(k=2, dim=-1, largest=True, sorted=True)   # (b,a,q,v)->(b,a,q,2)
    max_sims = max_sims.squeeze(2) # 保证q为1，(b,a,q,2)->(b,a,2)

    # Negative Anchor Augmentation
    max_sim_0,max_sim_1 = max_sims[...,0],max_sims[...,1]   # 选sim_0为正样本，sim_1为负样本
    max_sim_1 = max_sim_1.masked_select(~torch.eye(batchsize).bool().to(max_sim_1.device)).contiguous().view(batchsize,batchsize-1)
    new_logits = torch.cat([max_sim_0,max_sim_1],dim=1)

    target = torch.eye(batchsize).to(vis_emb.device)
    target_pred = torch.argmax(target, dim=1)
    loss = nn.CrossEntropyLoss(reduction="mean")(new_logits, target_pred)
    return loss

def getPrediction(vis_emb, lan_emb):
    sim_map = torch.einsum('bkd, byd -> byk', vis_emb, lan_emb) # torch.Size([1, 1, 17])
    maxval, v = sim_map.max(dim=2, keepdim=True) # maxval=tensor([[[2.0529]]], device='cuda:0'), v=tensor([[[10]]], device='cuda:0')
    predictions = torch.zeros_like(sim_map).to(sim_map.device).scatter(2, v.expand(sim_map.shape), 1).bool()
    return predictions

class WeakREShead(nn.Module):
    def __init__(self, __C):
        super(WeakREShead, self).__init__()

    def forward(self, vis_fs, lan_fs, masks=None):
        if self.training:
            loss = getContrast(vis_fs, lan_fs)
            return loss
        else:
            # vis_fs.shape=torch.Size([1, 17, 512]), lan_fs.shape=torch.Size([1, 1, 512])
            predictions = getPrediction(vis_fs, lan_fs)
            return predictions