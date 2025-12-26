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
import torchvision
import numpy as np
from tqdm import tqdm
import cv2 as cv
import numpy as np
from camel.dataload.DataLoad_inference import data_load_feature_sm
from camel.model.Moe import MoE

warnings.simplefilter("ignore")
sys.setrecursionlimit(10000000)




def main(model,data_path,save_path,BatchSize,half=False,label=None,num_work=8):
    
   
    pt_path = os.listdir(data_path)
    num = len(pt_path)

    model.eval()

    for i in tqdm(range(0, num), 0, leave=False, ncols=70):
        sm_save = []
        camel_result = []
        #camel_sm = torch.load(f'{data_path}{pt_path[i]}',map_location=torch.device('cpu')).view(-1,1536,1,1)
        camel_sm =torch.cat(torch.load(f'{data_path}{pt_path[i]}',map_location=torch.device('cpu'))).view(-1,1310,1,1)

        for kk in range(0,camel_sm.shape[0]):
            camel_result.append(camel_sm[kk])

    
        dataset = data_load_feature_sm(camel_result)
        inference_data = DataLoader(
                                    dataset=dataset,
                                    batch_size=BatchSize,
                                    shuffle=False, 
                                    num_workers=num_work,
                                    pin_memory=True,
                                    drop_last=False)  
    
        for k, data in enumerate(tqdm(inference_data, 0, leave=False, ncols=70)):
            
            In = data.cuda()
            
            out,_ = model(In)
            
            sm = torch.softmax(out, dim=-1)
            
            sm_save.append(sm[:,1].detach().cpu())

        sm_result = torch.cat(sm_save,dim=0)

        
        torch.save(sm_result, f'{save_path}{pt_path[i]}')
        


if __name__ == '__main__':
    

    torch.cuda.set_device(0)
    
    dist.init_process_group(backend='nccl')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.random.manual_seed(3047)

    model = 
    model.load_state_dict(torch.load("", map_location=torch.device('cpu')))

    data_path = f''
    save_path = f''
    main(model,data_path,save_path,BatchSize=32,num_work=8)
       
