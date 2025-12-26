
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

from camel.dataload.DataLoad_camel import data_load_inference
from camel.distributed import get_ddp_generator
from camel.eval import camel_relabel

warnings.simplefilter("ignore")
sys.setrecursionlimit(10000000)


def main(model,args,data,save,pos_or_neg):

    rank = int(os.environ['LOCAL_RANK'])

    train_dataset = data_load_inference(pos_dir=data['image_dir'])
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)  
    train_data = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True,
        sampler=train_sampler,
        drop_last=True,
        generator=get_ddp_generator(args))  



    camel_relabel(model,train_data, save['logging_path'], half=False,threshold=0.3,pos_or_neg=pos_or_neg)

def txt(pos_image, neg_image, relabel_path, save_path):
    with open(pos_image, 'r', encoding='utf_8_sig') as file:
        pos = file.read().split('\n')
    with open(neg_image, 'r', encoding='utf_8_sig') as file:
        neg = file.read().split('\n')
    

    with open(f'{save_path}image_path.txt', mode='w') as f1:
        for i in range(len(pos)-1):
            f1.write(pos[i] + '\n')
        for i in range(len(neg)-2):
            f1.write(neg[i] + '\n')
        f1.write(neg[i+1])

    with open(f'{save_path}label_path.txt', mode='w') as f1:
        for i in range(len(pos)-1):
            f1.write(f'{relabel_path}pos_label/{pos[i].split("/")[-1]}\n')
        for i in range(len(neg)-2):
            f1.write(f'{relabel_path}neg_label/{neg[i].split("/")[-1]}\n')
        f1.write(f'{relabel_path}neg_label/{neg[i+1].split("/")[-1]}')



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-b', '--batch_size', type=int, default=2)
    parser.add_argument('-n', '--num_workers', type=int, default=8)
    parser.add_argument('-seed', '--seed', type=int, default=3047)


    args = parser.parse_args()
    dist.init_process_group(backend='nccl')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)



    data = {'image_dir': '',
            }

    save = {'logging_path': '',
            }
    
    model = 

    model = nn.SyncBatchNorm.convert_sync_batchnorm(model) 
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)
    model.load_state_dict(torch.load('', map_location=torch.device('cpu')))

    main(model,args,data,save,pos_or_neg='pos')

    txt(pos_image='',
        neg_image='',
        relabel_path='',
        save_path='')