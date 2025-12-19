import os

gpu_id = 1
epoch_num=1
def run():
 
    folder_paths = "./mydata"
    # focus=["coin1_back","owl","coin1_notlam","monster_notlam","monster_notlamandcolor"]
    # focus=["zi","English","pattern"]
    focus=["owl_color"]
    
    commit_id = 'syndata'
    need_gt_normal=True
    for name in os.listdir(folder_paths):
        # print(name)
        if name in focus:
            os.system("python ./train_NearLightTactile_linux.py --data_folder {} --gpu_id {} --code_id {} --custom_depth_offset 3.0 --img_name img_sv_albedo.npy --num_epochs {} --obj_class {} --root_dir {} --need_gt_normal {}".format(
                "./chack", gpu_id, commit_id,epoch_num,name,folder_paths,need_gt_normal))


if __name__ == '__main__':

    gpu_id = 0
    run()