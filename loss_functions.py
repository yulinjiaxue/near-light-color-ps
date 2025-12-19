import torch
import torch.nn.functional as F
from sutils import diff_operators
import numpy as np
L1_loss = torch.nn.L1Loss()
L2_loss = torch.nn.MSELoss()
import torch
from handle_d import handle2
import tqdm 
import os
def myloss2(model_output,point_set_np,led_q,normal_dir_np,L,output_zz,gt,total_steps,obj_class):

    mask=gt["mask"].squeeze(0)
    # gt_normal=gt_normal[mask==1]
    # gt_depth=gt_depth[mask==1]

    # gt_normal = torch.from_numpy(gt_normal).to("cuda").reshape(-1,3)
    # gt_depth = torch.from_numpy(gt_depth).to("cuda").reshape(-1,1)

    # gt_albedo=np.load("./mydata/monster_color/albedo.npy")
    # gt_albedo=torch.from_numpy(gt_albedo).to("cuda")
    # gt_albedo=gt_albedo[mask]
    # gt_albedo[gt_albedo<0.1]=1
    
    
    # depth_loss=
    
    L=L.detach()
    # point_set_np=point_set_np.detach()
    # normal_dir_np=normal_dir_np.detach()
    led_q=led_q.detach()
    gt_m=gt["img"].squeeze(0).to("cuda")
    # gt_img=np.load("./mydata/monster_color2/gt_img.npy")
    # gt_img=torch.from_numpy(gt_img).to("cuda")
    albedo=model_output.reshape(gt_m.shape).to("cuda")
    m = torch.zeros_like(gt_m)

    attach_shadow = torch.nn.ReLU()

    for i in range(led_q.shape[0]):  

        # 使用 torch.norm 计算 L 的范数
        lights=led_q[i] - point_set_np
        L_norm = torch.norm(lights, p=2, dim=1).unsqueeze(1)
        light_dir=((lights+1e-7) / (L_norm+1e-7))

        # 计算 light_falloff
        light_falloff=torch.pow(L_norm, -2)

        shading=torch.sum(light_dir*normal_dir_np,dim=1, keepdims=True)

        img = light_falloff * shading
        m[:,i] = img.squeeze(1)

    mask_cast_shadow = gt['cast_shadow_mask'].squeeze(0)
    # m[mask_cast_shadow] = 0
    # albedo=(gt_m*m).sum(dim=1)/(m*m).sum(dim=1)
    # albedo=albedo.reshape(-1,1)
    m=attach_shadow(m)
    image=m*albedo
    if not total_steps % 500:
        # a=image.clone().detach().cpu().numpy()
        # obj_name="rebuild_img_"+str(total_steps)+".npy"
        a=point_set_np.clone().detach().cpu().numpy()
        obj_name="point_set_np.npy"
        exp_path=os.path.join("exp_result/real_data",obj_class)
        if not os.path.exists(exp_path):
            os.makedirs(exp_path)
        save_path=os.path.join(exp_path,obj_name)
        np.save(save_path,a)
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

def depth_loss(model_output):
    mask=np.load("./mydata/mask.npy")
    gt_depth=np.load("./mydata/depth.npy")

    gt_depth=gt_depth[mask==1]
    gt_depth=torch.from_numpy(gt_depth).to("cuda")


    
    loss=L1_loss(gt_depth,model_output['model_out'])

    return loss


def myloss3(model_output):
    with open("model_output.txt", "w") as file:
        # 写入模型输出
        file.write("model_output"+str(model_output)+'\n')
    gt_m=0.5*torch.ones_like(model_output)
    img_loss_all = L1_loss(gt_m,model_output)
    if img_loss_all < 1e-5:
        print('Convergent to {} at iteration {}'.format(img_loss_all, total_steps))
        img_loss_all = torch.tensor(-1.0)
        # return { 'img_loss': img_loss_all}
        return img_loss_all
    else:
        # return { 'img_loss': img_loss_all}
        return img_loss_all

def albedo_loss(model_output):
    gt_albedo=np.load("./mydata/monster_color/albedo.npy")
    mask=np.load("./mydata/monster_color/mask.npy")
    gt_albedo=gt_albedo[mask==1]
    model_output=model_output.reshape(-1,3)

    gt_albedo=torch.from_numpy(gt_albedo).to("cuda")

    loss=L1_loss(gt_albedo,model_output)
    return loss

def model1_image_loss(output_death,gt):
    mask=np.load("./mydata/owlgreen/mask.npy")
    gt_img=np.load("./mydata/owlgreen/gt_img.npy")
    gt_img=torch.from_numpy(gt_img).to("cuda")

    gradients = diff_operators.gradient(output_death['model_out'], output_death['model_in'])
    
    xx, yy = output_death['model_in'][:, :, 0], output_death['model_in'][:, :, 1]
    dx, dy = gradients[:, :, 0], gradients[:, :, 1]
    zz = output_death['model_out']

    du = dx.unsqueeze(2)
    dv = dy.unsqueeze(2)
    dz = torch.ones_like(du)
    focal_len, fx, fy, cx, cy, img_h, img_w=100.0,1422.22,1422.22,0,0,512,512
    m2pix_x = (fx / focal_len) * 1e3  # number of pixel per meter 
    m2pix_y = (fy / focal_len) * 1e3
    focal_len = focal_len / 1000 # mm -> m
    sensor_xx, sensor_yy = -(img_w / 2 * xx.unsqueeze(2) + cx) / m2pix_x,  -(img_h / 2 * yy.unsqueeze(2) + cy) / m2pix_y  # the coordinate in mm in the sensor
    dZ_sensor_x, dZ_sensor_y = -du * 2 * m2pix_x / img_w, -dv * m2pix_y * 2 / img_h # dz/d_sensor_x = dz / d(sensor_width / 2 * xx) = 2 / sensor_width * dz / dxx
    nxp = (dZ_sensor_x * focal_len).squeeze(0)
    nyp = (dZ_sensor_y * focal_len).squeeze(0)
    nzp = - (zz + sensor_xx*dZ_sensor_x + sensor_yy * dZ_sensor_y).squeeze(0)
    sensor_xx=sensor_xx.squeeze(0)
    sensor_yy=sensor_yy.squeeze(0)
    zz=zz.squeeze(0)
    normal_set = torch.stack([nxp, nyp, nzp], dim=1).squeeze(2)
    point_set = torch.stack([sensor_xx * zz / focal_len,
                                sensor_yy * zz / focal_len,
                                zz], dim=1).squeeze(2)
    

    N_norm = torch.norm(normal_set, p=2,dim=1)
    normal_dir = normal_set / N_norm.unsqueeze(1)

    # point_set = torch.squeeze(point_set)
    # normal_dir = torch.squeeze(normal_dir)

    n=normal_dir.clone().detach().cpu().numpy()
    np.save("normal.npy",n)
    # led_q = torch.tensor([[2, 0, 2],[0,2,2],[0,-2,2],[2, 2, 2],[-2, 2, 2],[0,-2,2]]).to("cuda")
    # led_q = torch.tensor([[1, 0, 1],[0,1,1],[0,-1,1]]).to("cuda")
    led_q = torch.tensor([[21.5, 0, 11],[21.5,0,11],[-21.5,0,11]]).to("cuda")
    m = torch.zeros_like(gt_img, dtype=torch.float)
    attach_shadow = torch.nn.ReLU()
    for i in range(led_q.shape[0]):
        lights = led_q[i] - point_set
        L_norm = torch.norm(lights, p=2, dim=1).unsqueeze(1)
        light_dir=(lights / L_norm)
        light_falloff=torch.pow(L_norm, -2)

        shading=torch.sum(light_dir*normal_dir,dim=1, keepdims=True)
        img = light_falloff * shading
        m[:,i] = img.squeeze(1)
    shading_set = attach_shadow(m)
    # mask_cast_shadow = gt['cast_shadow_mask'].squeeze(0)
    # shading_set[mask_cast_shadow] = 0

    # gt_m=np.load("./mydata/image.npy")
    # gt_m=gt_m[mask==1]
    # gt_m=torch.from_numpy(gt_m).to("cuda")

    # albedo=(gt_m*m).sum(dim=1)/(m*m).sum(dim=1)
    # albedo=albedo.reshape(-1,1)
    # img=m*albedo
    gt_normal=gt["normal_gt"]
    mask=gt["mask"]
    gt_depth=gt["depth_gt"]
    # gt_normal=np.load("./mydata/normal.npy")
    # mask=np.load("./mydata/mask.npy")
    # gt_depth=np.load("./mydata/depth.npy")
    # gt_normal=gt_normal[mask==1]
    # gt_depth=gt_depth[mask==1]

    # gt_normal = torch.from_numpy(gt_normal).to("cuda").reshape(-1,3)
    # gt_n=gt_normal.clone().detach().cpu().numpy()
    # np.save("gt_normal.npy",gt_n)
    # gt_depth = torch.from_numpy(gt_depth).to("cuda").reshape(-1,1)

    # loss=L1_loss(gt_img[~mask_cast_shadow],shading_set[~mask_cast_shadow])
    loss=L1_loss(gt_img,shading_set)
    normal_loss=L1_loss(gt_normal,normal_dir)
    depth_loss=L1_loss(gt_depth,zz)

    return loss,normal_loss,depth_loss

# def albedo_loss(output_p):
#     mask=np.load("./mydata/mask.npy")
#     gt_albedo=np.load("./mydata/albedo.npy")
#     gt_albedo=gt_albedo[mask==1]
#     gt_albedo=torch.from_numpy(gt_albedo).to("cuda")
#     output_p=output_p.reshape(-1,3)
#     # test=torch.ones_like(output_p)
#     loss=L1_loss(gt_albedo,output_p)
#     return loss