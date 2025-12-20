import torch
import utils
from torch.utils.tensorboard import SummaryWriter
from tqdm.autonotebook import tqdm
import time
import numpy as np
import os
import shutil
import loss_functions
from handle_d import handle


# 使用set_layer函数
def set_layer(layer: torch.nn.Module, freeze: bool):
    if freeze:
        for param in layer.parameters():
            param.requires_grad = False
    else:
        for param in layer.parameters():
            param.requires_grad = True

           


def train(model, train_dataloader, epochs, lr, steps_til_summary, epochs_til_checkpoint, model_dir,
          summary_fn, obj_class,val_dataloader=None, double_precision=False, clip_grad=False, use_lbfgs=False, loss_schedules=None,
          save_state_path = None, kwargs=None, device=None):
    model.train()
    optim= torch.optim.Adam(lr=1e-4, params=model.parameters())

 
    numOfStage = 5
    milestones = np.linspace(0, epochs, numOfStage + 2)[1:-1].astype(np.int)
    # # milestones = np.linspace(0, epochs, numOfStage + 2)[1:-1].astype(int)
    milestones = milestones.tolist()

    if save_state_path is not None:
        utils.loadCheckpoint(save_state_path, model)
 
 
    if os.path.exists(model_dir):
        val = input("The model directory %s exists. Overwrite? (y/n)"%model_dir)
        if val == 'y':
            shutil.rmtree(model_dir)
 
    os.makedirs(model_dir)
 
    summaries_dir = os.path.join(model_dir, 'summaries')
    utils.cond_mkdir(summaries_dir)
 
    checkpoints_dir = os.path.join(model_dir, 'checkpoints')
    utils.cond_mkdir(checkpoints_dir)
 
    writer = SummaryWriter(summaries_dir)
 
    change_steps=0
    total_steps = 0
    model_input = None; gt = None
    for input, gt_input in train_dataloader:
        model_input = input
        gt = gt_input
 
    model_input = {key: value.to(device) for key, value in model_input.items()}
    # gt = {key: value.to(device) for key, value in gt.items()}
    
    Finish_iter_flag = False
    with tqdm(total = epochs) as pbar:
        train_losses = []
        for epoch in range(epochs):

    
            start_time = time.time()

            output_p,output_zz,point_set_np,led_q,normal_dir_np,L=model(model_input)
            train_loss,normal_loss,depth_loss=loss_functions.myloss(output_p,point_set_np,led_q,normal_dir_np,L,output_zz,gt,total_steps,obj_class)

            if not total_steps % 1000:
                summary_fn(model, model_input,gt, output_zz, writer, total_steps, loss_val = train_loss.detach().cpu().numpy(), kwargs=kwargs)

            optim.zero_grad()
            # optim2.zero_grad()
            train_loss.backward()
            # optim2.step()
            optim.step()

        
            pbar.set_postfix({
                "Epoch": epoch,
                "Train Loss": f"{train_loss.item():.6f}",
                "Normal Loss": f"{normal_loss.item():.6f}" if normal_loss is not None else "N/A",
                "Depth Loss": f"{depth_loss.item():.6f}" if depth_loss is not None else "N/A",
                "Time": f"{time.time() - start_time:.2f}s"
            })
            pbar.update(1)  # 更新进度条

            change_steps+=1
            total_steps += 1
