import sys
import os
import torch
import torch.nn as nn
import argparse
import torch.distributed as dist
import torch.utils.data.distributed
import warnings
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from camel.model.resnet import ResNet18
from camel.train.camel_frame import train
from camel.dataload.DataLoad_camel import data_load, data_load_val
from camel.distributed import get_ddp_generator

warnings.simplefilter("ignore")
sys.setrecursionlimit(10000000)


def main(model, args, name, data, save, optimizer='Adam', grad_freeze=None):

    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    if rank == 0:
        path = save['logging_path'] + '/logging'
        if os.path.exists(path):
            print('logging exists')
        else:
            os.mkdir(path)

        if os.path.exists(path + '/roc_image_' + name):
            print('roc_image exists')
        else:
            os.mkdir(path + '/roc_image_' + name)

    if optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learn_rate, eps=1e-4)
    elif optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learn_rate, eps=1e-4)
    elif optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.learn_rate, momentum=0.9)

    train_dataset = data_load(pos_dir=data['train_pos_dir'],
                              neg_dir=data['train_neg_dir'])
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

    lr_decay = lr_scheduler.ExponentialLR(optimizer, gamma=0.995)

    pt_path = save['pt_path']

    if args.pt:
        model.load_state_dict(torch.load(pt_path + 'temp.pt', map_location=torch.device('cpu')))
        optimizer.load_state_dict(torch.load(pt_path + 'optimizer_temp.pt', map_location=torch.device('cpu')))

        for param_group in optimizer.param_groups:
            print(f"Loaded learning rate: {param_group['lr']}")
            if param_group['lr'] > args.learn_rate:
                param_group['lr'] = args.learn_rate
                print(f"Set new learning rate: {param_group['lr']}")

    train(args, model, rank, train_data, optimizer, lr_decay, name, pt_path, log_dir=save['logging_path'],
          distributed='DDP', grad_freeze=grad_freeze, rate=0.4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-b', '--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('-n', '--num_workers', type=int, default=4, help='number of workers')
    parser.add_argument('-l', '--learn_rate', type=float, default=1e-4, help='learning rate')
    parser.add_argument('-e', '--epoch', type=int, default=100, help='epochs')
    parser.add_argument('-seed', '--seed', type=int, default=3047, help='random seed')
    parser.add_argument('-amp', '--amp', type=bool, default=False, help='mixed precision')
    parser.add_argument('-pt', '--pt', type=bool, default=True, help='load weights')
    parser.add_argument('-ws', '--world_size', type=int, default=8, help='number of GPUs')

    args = parser.parse_args()
    torch.cuda.set_device(0)
    dist.init_process_group(backend='nccl')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.random.manual_seed(args.seed)

    name = ''

    data = {'train_pos_dir': '',
            'train_neg_dir': '',
            }

    save = {'pt_path': '',
            'logging_path': '',
            }

    model = 
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)

    main(model, args, name, data, save, optimizer='AdamW', grad_freeze=None)
