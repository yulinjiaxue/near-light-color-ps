import numpy as np 
from sutils import diff_operators
import torch
from rusinkiewicz import to_rusinkiewicz_coords
import math



def handle(output_death,gt):
    gradients = diff_operators.gradient(output_death['model_out'], output_death['model_in'])
    
    xx, yy = output_death['model_in'][:, :, 0], output_death['model_in'][:, :, 1]
    dx, dy = gradients[:, :, 0], gradients[:, :, 1]
    zz = output_death['model_out']


    du = dx.unsqueeze(2)
    dv = dy.unsqueeze(2)
    dz = torch.ones_like(du)
    focal_len, fx, fy, cx, cy, img_h, img_w=gt['cam_para'][0]

    #Modify according to requirements
    # focal_len, fx, fy, cx, cy, img_h, img_w=100,1422.22,1422.22,0,0,512,512
    # m2pix_x = (fx / focal_len) * 1e3  # number of pixel per meter 
    # m2pix_y = (fy / focal_len) * 1e3
    m2pix_x=(fx / focal_len)*100
    m2pix_y=(fx / focal_len)*100
    focal_len = focal_len / 100 # mm -> dm




    sensor_xx, sensor_yy = -(img_w / 2 * xx.unsqueeze(2) + cx) / m2pix_x,  -(img_h / 2 * yy.unsqueeze(2) + cy) / m2pix_y  # the coordinate in mm in the sensor
    dZ_sensor_x, dZ_sensor_y = -du * 2 * m2pix_x / img_w, -dv * m2pix_y * 2 / img_h # dz/d_sensor_x = dz / d(sensor_width / 2 * xx) = 2 / sensor_width * dz / dxx
    nxp = dZ_sensor_x * focal_len
    nyp = dZ_sensor_y * focal_len
    nzp = - (zz + sensor_xx*dZ_sensor_x + sensor_yy * dZ_sensor_y)
    normal_set = torch.stack([nxp, nyp, nzp], dim=2).squeeze(3)
    point_set = torch.stack([sensor_xx * zz / focal_len,
                                sensor_yy * zz / focal_len,
                                zz], dim=2).squeeze(3)


    N_norm = torch.norm(normal_set, p=2, dim=2)
    normal_dir = (normal_set+1e-5) / (N_norm.unsqueeze(2)+1e-5)

    point_set = torch.squeeze(point_set)
    normal_dir = torch.squeeze(normal_dir)
    
    
    led_q=gt["led_loc"].squeeze(0).to("cuda")
    L = torch.zeros((led_q.shape[0], point_set.shape[0], 3)).to("cuda")
    for i in range(led_q.shape[0]):
        tmp = led_q[i] - point_set
        L[i, :] = (tmp+1e-5) / (torch.norm(tmp, p=2,dim=1, keepdim=True)+1e-5)
    v = torch.tensor([[0, 0, -1.]]).to("cuda")

    # v=-point_set
    p = torch.zeros((L.shape[0], L.shape[1], 3)).to("cuda")

    for j in range(led_q.shape[0]):
        L_row = L[j, :, :]
        theta_h, theta_d, phi_d = to_rusinkiewicz_coords(L_row, v, normal_dir)
        p[j, :, :] = torch.cat((theta_h, theta_d, phi_d), dim=1)

    return p,point_set,led_q,normal_dir,L


