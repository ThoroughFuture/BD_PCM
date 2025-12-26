import torch    
import torchvision
import numpy as np
from collections import namedtuple
import cv2 as cv
import copy
from camel.utils import slice_image_step,slice_image,merge_image_step,merge_image
from numexpr import set_num_threads
from concurrent.futures import ThreadPoolExecutor
from camel.distributed import distributed_concat,distributed_concat_cpu
from tqdm import tqdm
import torch.nn as nn
import os

def compute_std(data_slice):

    return np.std(data_slice, axis=2)

def parallel_std(data, num_threads):
    slice_size = len(data) // num_threads
    slices = [data[i:i+slice_size] for i in range(0, len(data), slice_size)]

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(compute_std, slice) for slice in slices]

        partial_stds = []
        for future in futures:
            partial_stds.append(future.result())
            
    partial_stds = [future.result() for future in futures]
    
    return np.concatenate(partial_stds,axis=0)




def is_blank(source,threshold=15,list=False):
    source = np.array(source).astype('uint8')
    channels = cv.split(source)
    if list:
        return [c.std() < threshold for c in channels]
    else:
        return all([c.std() < threshold for c in channels])  

def create_grids(*, image_size, tile_size, overlap):
    Grid = namedtuple('Grid', 'x, y, padding_x, padding_y, x_start, x_end, y_start, y_end')
    width, height = image_size
    num_tiles_x = int((width + tile_size - 1) / tile_size)
    num_tiles_y = int((height + tile_size - 1) / tile_size)

    grid_list = []

    for j in range(num_tiles_y):
        y = j * tile_size
        y_start = max(y - overlap, 0)
        y_end = min(y + tile_size + overlap, height)
        padding_y = y - y_start
        for i in range(num_tiles_x):
            x = i * tile_size
            x_start = max(x - overlap, 0)
            x_end = min(x + tile_size + overlap, width)
            padding_x = x - x_start
            grid_list.append(Grid(x=x,
                                  y=y,
                                  padding_x=padding_x,
                                  padding_y=padding_y,
                                  x_start=x_start,
                                  x_end=x_end,
                                  y_start=y_start,
                                  y_end=y_end))
    return num_tiles_x, num_tiles_y, grid_list




def camel_slide(model,camel_input,threshold=0.2,input_size=2048,half=False,BGR=True):
    
    channel_mean = torch.tensor((0.485, 0.456, 0.406))
    channel_std = torch.tensor((0.229, 0.224, 0.225))
    # MEAN = [-mean / std for mean, std in zip(channel_mean, channel_std)]
    # STD = [1 / std for std in channel_std]
    # denormalizer = torchvision.transforms.Normalize(mean=MEAN, std=STD)

    normalizer = torchvision.transforms.Normalize(mean=channel_mean, std=channel_std)

    model.eval()

    if BGR:
        camel_input = camel_input[:,:, :, ::-1]   
        #camel_input = camel_input.copy()
        camel_input = np.ascontiguousarray(camel_input)
   
    orginal_image = copy.copy(camel_input) #B 2048 2048 3

    camel_input = torch.from_numpy(camel_input).permute(0, 3, 1, 2).float()
    camel_input = camel_input/255
    
    image_input = normalizer(camel_input)

    if half:
        model = model.half()
        image_input = image_input.half()
    
    image_input = slice_image_step(image_input, patch_size=256,step=128)  # B*patch_num*256*256*3
 
    with torch.no_grad():
        logits = model(image_input)  # (B*patch_num) *2

    if (torch.isnan(logits).any().item()):
        print('NAN detected')

    sm = torch.softmax(logits, dim=-1)  # softmax (B*patch_num) *2
    
    heatmap = torch.zeros(size=(camel_input.shape)).cuda()

    heatmap = abs(merge_image_step(sm[:,1], heatmap, patch_size=256, step=128))   # B *3 *2048*2048

    B,C,W,H = heatmap.shape
   
    out_heatamp_gray = np.zeros((B,W,H), np.uint8)
    out_heatmap_with_image = np.zeros((B,W,H,C), np.uint8)

    for b in range(0,B):

        img = camel_input[b,:].squeeze(0).permute(1, 2, 0).cpu().numpy() * 255
        
        heatmap_batch = heatmap[b,:].squeeze(0).permute(1, 2, 0).cpu().numpy()

        heatmap_batch= heatmap_batch[:, :, 0]

        heatmap_batch = heatmap_batch*(heatmap_batch > threshold).astype(int).reshape(input_size,input_size)

        std = (parallel_std(orginal_image[b],num_threads = 16) > 6).astype(int).reshape(input_size,input_size)
        #std = (orginal_image[b].std(axis=2) > 6).astype(int).reshape(input_size,input_size)
        heatmap_batch = heatmap_batch*std
       
        heatamp_gray = (heatmap_batch* 255).astype(np.uint8)

        heatamp_color = cv.applyColorMap(heatamp_gray, 2)

        heatmap_with_image = cv.addWeighted(heatamp_color, 0.5, img.astype(np.uint8), 0.9, 0)
        
        out_heatamp_gray[b,:,:] = heatamp_gray
  
        out_heatmap_with_image[b,:,:,:] = heatmap_with_image.reshape(1,input_size,input_size,3)
    
    return out_heatamp_gray, out_heatmap_with_image




def camel_slide_ddp(rank,model,slide_data,threshold=0.2,input_size=2048,half=False,world_size=2,down_sampel=2):

    channel_mean = torch.tensor((0.485, 0.456, 0.406))
    channel_std = torch.tensor((0.229, 0.224, 0.225))
    MEAN = [-mean / std for mean, std in zip(channel_mean, channel_std)]
    STD = [1 / std for std in channel_std]
    denormalizer = torchvision.transforms.Normalize(mean=MEAN, std=STD)

    slide_data.sampler.set_epoch(0)
    
    if half:
        model = model.half()
    
    model.eval()
    org_image_out= []
    heatmap_out = []
    input_imag_index_out = []

    max_pool = nn.MaxPool2d(kernel_size=down_sampel,stride=down_sampel)


    for i, data in enumerate(tqdm(slide_data, 0, leave=False, ncols=70)):
        b,c,w,h = data[0].shape

        image_input  = data[0].cuda()
        if half:
            image_input  = data[0].half().cuda()

        image_input_slice = slice_image_step(image_input, patch_size=256,step=128)  # B*patch_num*256*256*3
  
        input_imag_index  = data[1].cuda()
     
        with torch.no_grad():

            logits = model(image_input_slice)  ## B 1 2048 2048
            if (torch.isnan(logits).any().item()):
                print('NAN detected')
            sm =torch.sigmoid(logits) ## B 1 2048 2048
    
            heatmap = torch.zeros(size=(b,1,w,h)).cuda()

            heatmap =  max_pool(merge_image_step(sm[:,1], heatmap, patch_size=256, step=128) ) # B *1 *2048*2048
            
            org_image = max_pool(denormalizer(image_input))  # B 3 2048 2048


        org_image = distributed_concat(org_image, world_size*b)
        
        heatmap = distributed_concat(heatmap, world_size*b)

        input_imag_index = distributed_concat(input_imag_index, world_size*b)

        if rank ==0:
            for k in range(0,world_size*b):
                org_image_out.append(org_image[k].float().detach().cpu())
                heatmap_out.append(heatmap[k].float().detach().cpu())
                input_imag_index_out.append(input_imag_index[k].detach().cpu())


    return org_image_out, heatmap_out, input_imag_index_out



