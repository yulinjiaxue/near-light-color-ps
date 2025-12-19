import torch
import math

# def vector_to_spherical(v, n=torch.tensor([0, 0, 1]), t=torch.tensor([1, 0, 0])):
#     v = normalize(v)
#     n = normalize(n)
#     t = normalize(t)
#     # b = torch.cross(n, t)
#     theta = torch.acos(torch.sum(n * v, dim=-1))
#     v_proj = v - torch.sum(n * v, dim=-1).unsqueeze(-1) * n
#     v_proj = normalize(v_proj)
#     cos_phi = torch.zeros((n.shape[0], 1), dtype=float).to("cuda")
#     for i in range(len(n[0])+1):
#         cos_phi[i] = torch.sum(v_proj[i] * t[i])
#     phi = torch.acos(cos_phi)
#     return theta, phi

# # def vector_to_spherical_h(v, n=torch.tensor([0, 0, 1]), t=torch.tensor([1, 0, 0])):
# #     v = normalize(v)
# #     n=n.float()
# #     n = normalize(n)
# #     # n=n.repeat(v.shape[0],1)
# #     # t = normalize(t)
# #     # b = torch.cross(n, t)
# #     theta = torch.zeros((v.shape[0], 1), dtype=float).to("cuda")
# #     # v_proj = torch.zeros((v.shape[0], 3), dtype=float).to("cuda")
# #     # cos_phi = torch.zeros((v.shape[0], 1), dtype=float).to("cuda")
# #     for i in range(len(v[0])+1):
# #         theta[i] = torch.acos((n[i] * v[i])[2])
# #     #     v_proj[i] = v[i] - (n[i] * v[i])[2].unsqueeze(-1) * n[i]
# #     #     v_proj[i] = normalize(v_proj[i])
# #     #     cos_phi[i] = torch.sum(v_proj[i] * t[i])
# #     # phi = torch.acos(cos_phi)
# #     # return theta, phi
# #     return theta

# def normalize(v):
#     return v / torch.norm(v, dim=-1, keepdim=True)

# def to_rusinkiewicz_coords(l, v, n=torch.tensor([0, 0, 1])):
#     '''
#     n:表面法线
#     t:表面切线
#     b:表面副法线（n x t）
#     在这个函数里面：l：入射光方向 v:出射光方向
#     h:出入射光夹角角平分线方向，
#     '''
#     l=l.float()
#     v=v.float()
#     v=v.repeat(l.shape[0],1)
#     n=n.float()
#     l = normalize(l)
#     v = normalize(v)
#     n = normalize(n)
#     t = torch.zeros_like(l).to("cuda")
#     t[:, :2] = l[:, :2]#t应该是光方向l在xy平面上的方向向量，对于每一个像素点而言
#     t = normalize(t)

#     b = torch.cross(n, t)#得到与法线和入射光垂直的向量（就是在xy平面上与t垂直的向量）

#     h = normalize(l + v)#这里相加再归一化的操作，可以得到入射光方向和出射光方向向量的夹角的角平分线向量
#     # a = normalize(torch.cross(h, n))
#     # b = normalize(torch.cross(h, v))
#     b1 = normalize(torch.cross(n, h)) 
#     t1 = normalize(torch.cross(b1, h))
#     theta_d, phi_d = vector_to_spherical(v, n=h, t=t1)

    
#     # phi_d=torch.squeeze(phi_d)
#     theta_d=theta_d.unsqueeze(1)
#     d = torch.cat((theta_d, phi_d), dim=-1)

#     # n1 = torch.tile(torch.tensor([0, 0, 1]), (len(h[0])+1, 1))
#     # theta_h, phi_h = vector_to_spherical_h(h,n,t=t)
#     theta_h,_= vector_to_spherical(h,n,t=t)
#     # h1 = torch.cat((theta_h_2, phi_h_2), dim=-1)
#     h1 = theta_h
#     return theta_h, theta_d, phi_d


def normalize(v):
    v_norm = torch.norm(v, p=2,dim=1, keepdim=True)
    epsilon = 1e-5
    # v_norm = torch.clamp(v_norm, min=epsilon)  # 防止除以零
    return (v+epsilon )/ (v_norm+epsilon)

def vector_to_spherical(v, n, t):
    # v = normalize(v)
    # n = normalize(n)
    # t = normalize(t)
    theta = torch.acos(torch.sum(n * v, dim=1))
    v_proj = v - torch.sum(n * v, dim=1).unsqueeze(-1) * n
    v_proj = normalize(v_proj)
    # cos_phi = torch.zeros((n.shape[0], 1), dtype=float).to("cuda")
    cos_phi = torch.sum(v_proj*t, dim=1).reshape(-1,1)
    phi = torch.acos(torch.clamp(cos_phi, -1.0, 1.0))  # 截断以防止数值问题
    return theta, phi

def to_rusinkiewicz_coords(l, v, n):
    l=l.clone().detach()
    n=n.clone().detach()
    v=v.clone().detach()
    # v=v.repeat(l.shape[0],1)
    l = normalize(l)
    v = normalize(v)
    n = normalize(n)
    t = torch.zeros_like(l).to("cuda")
    t[:, :2] = l[:, :2]
    t = normalize(t)

    b = torch.cross(n, t)
    h = normalize(l + v)
    b1 = normalize(torch.cross(n, h))
    t1 = normalize(torch.cross(b1, h))
    theta_d, phi_d = vector_to_spherical(v, n=h, t=t1)
    

    theta_h, _ = vector_to_spherical(h, n, t=t)

    theta_d=theta_d.reshape(phi_d.shape)
    theta_h=theta_h.reshape(phi_d.shape)
    return theta_h, theta_d, phi_d