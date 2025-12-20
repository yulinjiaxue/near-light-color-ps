import torch
import torch.nn.functional as F
from sutils import diff_operators
import numpy as np
L1_loss = torch.nn.L1Loss()
L2_loss = torch.nn.MSELoss()
import torch
from handle_d import handle
import tqdm 
import os
import torch.nn as nn

class PhiNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PhiNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def myloss(model_output,point_set_np,led_q,normal_dir_np,L,output_zz,gt,total_steps,obj_class):

    L=L.detach()
    led_q=led_q.detach()
    gt_m=gt["img"].squeeze(0).to("cuda")
    albedo=model_output.reshape(gt_m.shape).to("cuda")
    m = torch.zeros_like(gt_m)

    attach_shadow = torch.nn.ReLU()
    input_dim = 3  # 输入特征维度（方向向量）
    hidden_dim = 64
    output_dim = 1  # 输出辐射强度 Phi
    phi_net = PhiNet(input_dim, hidden_dim, output_dim).to("cuda")
    for i in range(led_q.shape[0]):  

        # 使用 torch.norm 计算 L 的范数
        lights=led_q[i] - point_set_np
        L_norm = torch.norm(lights, p=2, dim=1).unsqueeze(1)
        light_dir=((lights+1e-7) / (L_norm+1e-7))
        # light_dir_copy = light_dir.float()  # 将 light_dir 转换为 Float 类型
        # phi = phi_net(light_dir_copy)
        # 计算 light_falloff
        light_falloff=torch.pow(L_norm, -2)

        shading=torch.sum(light_dir*normal_dir_np,dim=1, keepdims=True)

        img =light_falloff * shading
        m[:,i] = img.squeeze(1)

    m=attach_shadow(m)
    image=m*albedo
    train_loss = L1_loss(gt_m,image)
    normal_clone=normal_dir_np.clone().detach().to("cpu")
    if gt["normal_gt"] is not None:
        gt_normal=gt["normal_gt"].reshape(-1,3).to("cpu")
        normal_loss=L1_loss(gt_normal,normal_clone)
    if gt["depth_gt"] is not None:
        depth=output_zz["model_out"].reshape(-1,1).clone().detach().to("cpu")
        gt_depth=gt["depth_gt"].reshape(-1,1).to("cpu")
        depth_loss=L1_loss(100*gt_depth,depth)
    
    if gt["normal_gt"] is not None and gt["depth_gt"] is not None:
        return train_loss,normal_loss,depth_loss
    else:
        return train_loss

