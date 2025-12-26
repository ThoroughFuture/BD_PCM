import sys

import os
import torch
import torch.nn as nn
import argparse
import torch.distributed as dist
import torch.utils.data.distributed
import sys
import warnings
from torch.utils.data import DataLoader
from tqdm import tqdm
import cv2 as cv
from camel.dataload.DataLoad_inference import data_load_inference
from camel.utils import slice_image


warnings.simplefilter("ignore")
sys.setrecursionlimit(10000000)


def main(model,save_path,data_dir,BatchSize,half=False,label=None,num_work=8):
    
    model.eval()
    if half:
        model = model.half()

    path_dir = os.listdir(data_dir)
    num = len(path_dir)

    if os.path.exists(save_path):
        print('')
    else:
        os.mkdir(save_path)
        os.mkdir(save_path+'/feature')
        os.mkdir(save_path+'/sm_camel')
        os.mkdir(save_path+'/sm_class')
        print('')

    if label is None:
        if 'pos' in data_dir:
            label = 1
        elif 'neg' in data_dir:
            label = 0
        else:
            sys.exit('')

    
    for i in range(0,num): 
        print(f'{i+1}/{num},{data_dir+path_dir[i]}')

        img_dir = os.listdir(data_dir+path_dir[i])
        num2 = len(img_dir)

        image_path=[]

        for k in range(0, num2):  
            
            image_path.append(data_dir+path_dir[i]+'/'+img_dir[k])

        name = path_dir[i]

        dataset = data_load_inference(image_path,name)
        inference_data = DataLoader(
            dataset=dataset,
            batch_size=BatchSize,
            shuffle=False,  
            num_workers=num_work,
            pin_memory=True,
            drop_last=False)  
        
        feature_save = []
        sm_save = []
        for i, data in enumerate(tqdm(inference_data, 0, leave=False, ncols=70)):

            name = data[1][0]

            if half:
                In = data[0].half().cuda() 
            else:
                In = data[0].cuda()  
            
            with torch.no_grad():
                In = slice_image(In)
                out,feature = model(In)
                
                sm = torch.softmax(out, dim=-1)
            
            sm_save.append(sm[:,1].detach().cpu())

            feature_save.append(feature[4].detach().cpu())


        sm_result = torch.cat(sm_save,dim=0)
        feature_result = torch.cat(feature_save,dim=0)

        torch.save(sm_result, f'{save_path}/sm_camel/{label}_{name}.pt')
        torch.save(feature_result, f'{save_path}/feature/{label}_{name}.pt')



if __name__ == '__main__':
    

    torch.cuda.set_device(0)
    
    dist.init_process_group(backend='nccl')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)

    model = 
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)  
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)

    save_path = ''

    data_dir = f''   

    main(model,save_path,data_dir,BatchSize=2,half=False,label=None,num_work=8)  