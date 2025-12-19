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
from handle_d import handle2
from handle_d import handle3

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
    # optim1= torch.optim.Adam(lr=1e-5, params=model.model1.parameters())
    # optim2 = torch.optim.Adam(lr=1e-5, params=model.model2.parameters())
    # for name, param in model.named_parameters(prefix='', recurse=True):
    #     print('参数名字是:', name, '参数形状是:', param.shape)
    
 
    numOfStage = 5
    milestones = np.linspace(0, epochs, numOfStage + 2)[1:-1].astype(np.int)
    # # milestones = np.linspace(0, epochs, numOfStage + 2)[1:-1].astype(int)
    milestones = milestones.tolist()
    # scheduler = torch.optim.lr_scheduler.MultiStepLR(optim, milestones=milestones, gamma=0.5)
    # scheduler2 = torch.optim.lr_scheduler.MultiStepLR(optim2, milestones=milestones, gamma=0.5)
    # scheduler = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=lr, steps_per_epoch=2000, epochs=int(epochs/2000))
 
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
        # set_layer(model.model1,1)
        # set_layer(model.model2,0)
        for epoch in range(epochs):
            # if not epoch % epochs_til_checkpoint and epoch:
            #     torch.save({"model":model.state_dict()},
            #                os.path.join(checkpoints_dir, 'model_epoch_%04d.pth' % epoch))
            #     np.savetxt(os.path.join(checkpoints_dir, 'train_losses_epoch_%04d.txt' % epoch),
            #                np.array(train_losses))
 
            
            start_time = time.time()

            output_p,output_zz,point_set_np,led_q,normal_dir_np,L=model(model_input)
            train_loss,normal_loss,depth_loss=loss_functions.myloss2(output_p,point_set_np,led_q,normal_dir_np,L,output_zz,gt,total_steps,obj_class)
            # train_loss=myloss.albedo_loss(output_p)
            # output_zz=model.model1(model_input)
            # train_loss,normal_loss,depth_loss=myloss.model1_image_loss(output_zz,gt)


            # p,point_set_np,led_q,normal_dir_np,L=handle2(model_input)
            # output_p=model.model2(p)
            # train_loss=myloss.albedo_loss(output_p)
            # if total_steps==3000:
            #     torch.save(model.model2.state_dict(),"albedo_model.pth")
            # train_loss=myloss.myloss2(output_p,point_set_np,led_q,normal_dir_np,L,gt)

            # output_p,point_set_np,led_q,normal_dir_np,L=model(model_input)
            # train_loss=myloss.myloss3(output_p)
            # output_p,output_zz,point_set_np,led_q,normal_dir_np,L=model(model_input)
            # train_loss=myloss.albedo_loss(output_p)
            if not total_steps % 500:
                summary_fn(model, model_input,gt, output_zz, writer, total_steps, loss_val = train_loss.detach().cpu().numpy(), kwargs=kwargs)

            optim.zero_grad()
            # optim2.zero_grad()
            train_loss.backward()
            # optim2.step()
            optim.step()

            
            # if total_steps<50:
            #     # set_layer(model.model1,1)
            #     # set_layer(model.model2,0)
            #     optim2.step()
            #     change_steps=0
            # else:
            #     optim.step()
            # else:
            #     optim1.step()
            #     optim2.step()
            
            # scheduler.step()
            if not total_steps % 1:
                # tqdm.write("Epoch %d, model loss %0.6f, iteration time %0.6f,normal_loss %0.6f , depth_loss %0.6f" % (epoch, train_loss, time.time() - start_time,normal_loss,depth_loss))
                tqdm.write("Epoch %d, model loss %0.6f, iteration time %0.6f" % (epoch, train_loss, time.time() - start_time))
                # with open("./chack/output_zz.txt", "a") as file:
                #     # 写入模型输出
                #     file.write("total_steps"+str(total_steps)+"output_p"+str(output_zz)+"\n")
                # with open("./chack/output_p.txt", "a") as file:
                #     # 写入模型输出
                #     file.write("total_steps"+str(total_steps)+"output_p"+str(output_p)+"\n")
                # for name,param in model.named_parameters():
                #     # if param.grad is not None and torch.norm(param.grad)!= 0:
                #     with open("./chack/param.txt", "a") as file:
                #         # 写入模型输出
                #         file.write("total_steps:"+str(total_steps)+"\n"+"param: " + str(name) +"\n"+str(param)+"\n"+str(param.grad)+"\n")
                # summary_fn(model, model_input, gt, output_zz, writer, total_steps, loss_val = train_loss.detach().cpu().numpy(), kwargs=kwargs)
            # if total_steps<500:
            #     # set_layer(model.model1,1)
            #     # set_layer(model.model2,0)
            #     optim2.step()
            #     change_steps=0

            # if change_steps<900 and change_steps>0:
            #     # set_layer(model.model1,0)
            #     # set_layer(model.model2,1)
            #     optim1.step()
            # if change_steps >900:
            #     # set_layer(model.model1,0)
            #     # set_layer(model.model2,0)
            #     optim2.step()
            # # if change_steps>1800:
            # #     set_layer(model.model1,0)
            # #     set_layer(model.model2,0)
            # if change_steps==1000:
            #     change_steps=1
            change_steps+=1
            total_steps += 1
    # torch.save(model.model2.state_dict(), 'checkpoint.pth')


            # for loss_name, loss in losses.items():
            #     single_loss = loss.mean()
            #     if single_loss < 0:
            #         torch.save(model.state_dict(),
            #                    os.path.join(checkpoints_dir, 'model_best.pth'))
            #         print('===================================\n==> Save best model parameters at {}'
            #               .format(os.path.join(checkpoints_dir, 'model_best.pth')))
 
            #         summary_fn(model, model_input, gt, output_p, writer, total_steps,
            #                    loss_val=0.0, kwargs=kwargs)
            #         print('==> Save best shape recovery result at {} at iteration {}\n===================================\n'
            #               .format(kwargs['save_folder'], total_steps))
            #         Finish_iter_flag = True
            #         break
 
            #     if loss_schedules is not None and loss_name in loss_schedules:
            #         writer.add_scalar(loss_name + "_weight", loss_schedules[loss_name](total_steps), total_steps)
            #         single_loss = single_loss*loss_schedules[loss_name](total_steps)
 
            #     writer.add_scalar(loss_name, single_loss, total_steps)
            #     train_loss = train_loss+single_loss
 
            # if Finish_iter_flag:
            #     break
 
            # train_losses.append(train_loss.item())
            # writer.add_scalar("total_train_loss", train_loss, total_steps)
 
            # if not total_steps % steps_til_summary:
            #     torch.save({"model":model.state_dict()},
            #                os.path.join(checkpoints_dir, 'model_current.pth'))
 
                # summary_fn(model, model_input, gt, output_p, writer, total_steps, loss_val = train_loss.detach().cpu().numpy(), kwargs=kwargs)
 
#             if not use_lbfgs:
#                 optim.zero_grad()
                
#                 # torch.autograd.set_detect_anomaly(True)  # 后添加
                
#                 # if(total_steps<=1000):
#                 #     set_layer(model.model1,freeze=True)
#                 # elif(total_steps>=1001):
#                 #     set_layer(model.model1,freeze=False)

#                 train_loss.backward()

#                 # parameters = list(filter(lambda p: p.requires_grad, model.parameters()))
#                 # clip_value = 1.0  # 例如，裁剪到绝对值不超过1.0
#                 # for p in parameters:
#                 #     p.grad.data.clamp_(-clip_value, clip_value)

#                 optim.step()
#                 scheduler.step()
#                 # if total_steps // 100 ==0:
#                 for name,param in model.named_parameters():
#                     # if param.grad is not None and torch.norm(param.grad)!= 0:
#                     with open("param.txt", "a") as file:
#                             # 写入模型输出
#                             file.write("total_steps:"+str(total_steps)+"\n"+"param: " + str(name) +"\n"+ str(param)+"\n"+str(param.grad)+"\n")
                


#                 # scheduler2.step()
 
#             pbar.update(1)
 
#             if not total_steps % steps_til_summary:
#                 # tqdm.write("Epoch %d, model1 loss %0.6f, iteration time %0.6f" % (epoch, loss1, time.time() - start_time))
#                 tqdm.write("Epoch %d, model loss %0.6f, iteration time %0.6f" % (epoch, train_loss, time.time() - start_time))
 
# #                 if val_dataloader is not None:
# #                     print("Running validation set...")
# #                     model.train()
# #                     with torch.no_grad():
# #                         val_losses = []
# #                         for (model_input, gt) in val_dataloader:
# #                             model_output = model(model_input)
# #                             val_loss = loss_fn(model_output, gt)
# #                             val_losses.append(val_loss)
 
# #                         writer.add_scalar("val_loss", np.mean(val_losses), total_steps)
# #                     # model.train()
 
#             total_steps += 1
 
#         torch.save({"model":model.state_dict()},
#                    os.path.join(checkpoints_dir, 'model_final.pth'))
#         np.savetxt(os.path.join(checkpoints_dir, 'train_losses_final.txt'),
#                    np.array(train_losses))
 