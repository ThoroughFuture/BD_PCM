
import sys
import cv2 as cv
import numpy as np
import datetime
import torch.nn as nn
import tqdm
from tqdm import tqdm
import os
import torch
import torch.distributed as dist
import torch.utils.data.distributed
import copy
import json
from camel.slide.utils.slide import Slide
from camel.slide import create_grids,is_blank,camel_slide_ddp
from camel.slide import json_label
from camel.dataload.DataLoad_slide import data_load_slide
from torch.utils.data import DataLoader
from camel.slide import parallel_std
import gc
import torch.nn.functional as F

def get_ddp_generator():
    seed = 3047
    local_rank = int(os.environ['LOCAL_RANK'])
    g = torch.Generator()
    g.manual_seed(seed + local_rank)
    return g


def image_predict(*, rank, slide, model, threshold, json_fun=None, json_data=None, half=False, level=1, batch_size=1, world_size=1, down_sampel=1):
    input_size = 2048
    tile_size = 1792
    overlap = 128
    batch_size = batch_size

    level = level

    width, height = slide.level_dimensions[level]
    downsample = slide.level_downsamples[level]

    if json_data != None:
        mask = json_fun(slide, level, json_path=json_data, default=0)

        W, H = mask.shape

        label_image = np.zeros((W, H, 3), np.uint8)

        temp_mask = (mask == 255).astype(int)
        label_image[:, :, 0] = mask
        label_image[:, :, 1] = mask * temp_mask
        label_image[:, :, 2] = mask * temp_mask
    else:
        label_image = np.zeros((height, width, 3), np.uint8)

    num_tiles_x, num_tiles_y, grid_list = create_grids(image_size=(width, height),
                                                    tile_size=tile_size,
                                                    overlap=overlap)

    org_img  = None
    prediction_gray = None
    heatmap_img  = None

    input_image_list = []
    grid =[]
    input_imag_index = []
    input_patch = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    input_patch_batch = np.zeros((1, input_size, input_size, 3), dtype=np.uint8)

    if rank == 0:
        pbar = tqdm(total=len(grid_list),  leave=False, ncols=70)

    for s in range(0, len(grid_list), 1):
        if rank == 0:
            pbar.update(1)

        e = min(s + 1, len(grid_list))
        grid_batch = grid_list[s: e]


        for bid, g in enumerate(grid_batch):
            x_start, x_end = g.x_start, g.x_end 
            y_start, y_end = g.y_start, g.y_end

            input_patch[:,:,:] = 0
            crop = np.array(slide.read_region(location=(int(x_start ), int(y_start )), level=level, size=(x_end - x_start, y_end - y_start)))[:,:,:3]
        
            w, h = x_end - x_start, y_end - y_start 
            input_patch[:h, :w, :] = crop
            input_patch_batch[bid] = input_patch

        
        for bid, g in enumerate(grid_batch):
            x, y = g.x, g.y
            padding_x, padding_y = g.padding_x, g.padding_y
            bottom = padding_y + tile_size
            right = padding_x + tile_size
            org = input_patch_batch[bid]
            org_crop = org[padding_y:bottom, padding_x:right,:]
            
            if org_img is None:
                org_img = np.zeros((num_tiles_y * tile_size, num_tiles_x * tile_size,3),
                                    dtype=org.dtype)
            org_img[y: y + tile_size, x:x + tile_size,:] = org_crop

#####################################################################################
        
        if is_blank(input_patch,threshold=15,list=False):
            ppp=1
        else:

            a = copy.deepcopy(input_patch)
            input_image_list.append(a)
            input_imag_index.append(s)
        
        grid.append(grid_batch)


    heatmap_img  = copy.deepcopy(org_img)
    if rank == 0:
        pbar.close()

    dist.barrier()

    slide_dataset = data_load_slide(img_list = input_image_list, index_list=input_imag_index, RGB=False)
    slide_sampler = torch.utils.data.distributed.DistributedSampler(slide_dataset,shuffle=False)
    slide_data = DataLoader(
        dataset=slide_dataset,
        batch_size=batch_size,
        shuffle=False, 
        num_workers=4,
        pin_memory=True,
        sampler=slide_sampler,
        drop_last=False,
        generator=get_ddp_generator()) 
    

    del input_image_list

    slide_data.sampler.set_epoch(1)

    org_image_out, sm_out, input_imag_index_out = camel_slide_ddp(rank,model,slide_data,threshold=threshold,input_size=2048,half=half,world_size=world_size,down_sampel=down_sampel)

    del slide_data
    
    gc.collect()

    if rank ==0:
        
        
        for k in tqdm(range(0,len(sm_out)), 0, leave=False, ncols=70):
        
            grad_index = input_imag_index_out[k]
            grid_batch = grid[grad_index]

         
            for bid, g in enumerate(grid_batch):
                x, y = g.x, g.y
                padding_x, padding_y = g.padding_x, g.padding_y
                bottom = padding_y + tile_size
                right = padding_x + tile_size

                upsample_sm = F.interpolate(sm_out[k].unsqueeze(0),scale_factor=(down_sampel,down_sampel),mode='nearest')

                tem_gray = upsample_sm.squeeze(0).squeeze(0).cpu().numpy()
                
    ##############################################################################################################################
                upsample_org = F.interpolate(org_image_out[k].unsqueeze(0),scale_factor=(down_sampel,down_sampel),mode='nearest') 

                tem_org = (upsample_org.squeeze(0).permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)

                tem_gray = tem_gray*(tem_gray > threshold).astype(int).reshape(input_size,input_size) 
                
                std = (parallel_std(tem_org,num_threads = 16) > 6).astype(int).reshape(input_size,input_size) 
                
                tem_gray = (tem_gray*std*255).astype(np.uint8)

                heatamp_color = cv.applyColorMap(tem_gray, 2) #
                
                heatmap_with_image = cv.addWeighted(heatamp_color, 0.5, tem_org , 0.9, 0) 

                gray_crop = tem_gray[padding_y:bottom, padding_x:right]
        

                heatmap_with_image = heatmap_with_image[padding_y:bottom, padding_x:right,:].astype(np.uint8)
    #######################################################################################################################
                if prediction_gray is None:
                    prediction_gray = np.zeros((num_tiles_y * tile_size, num_tiles_x * tile_size),
                                        dtype=tem_gray.dtype)
                prediction_gray[y: y + tile_size, x:x + tile_size] = gray_crop

                if heatmap_img is None:
                    heatmap_img = np.zeros((num_tiles_y * tile_size, num_tiles_x * tile_size,3),
                                        dtype=heatmap_with_image.dtype)
                heatmap_img[y: y + tile_size, x:x + tile_size,:] = heatmap_with_image



        prediction_gray = prediction_gray[0:height, 0:width]  
        org_img = org_img[0:height, 0:width,:]
        heatmap_img = heatmap_img[0:height, 0:width,:] 
        label_image = label_image[0:height, 0:width,:] 

        if label_image.shape !=org_img.shape:
            
            w,h,c = label_image.shape
            org_img = cv.resize(org_img, (int(h), int(w)))
            
        label_image =  cv.addWeighted(label_image, 0.5, org_img, 0.9, 0)
    
    dist.barrier()
    return prediction_gray,org_img,heatmap_img,label_image 

if __name__ == '__main__':
  

    dist.init_process_group(backend='nccl')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)

    image_save_path = ''
    if rank ==0:
        if os.path.exists(image_save_path):
            print('')
        else:
            os.mkdir(image_save_path)
            os.mkdir(image_save_path + '/gray')
            os.mkdir(image_save_path + '/heatmap')
            os.mkdir(image_save_path + '/image')
            os.mkdir(image_save_path + '/label')
            os.mkdir(image_save_path + '/tho')
            print('')
    
    with open(f'', 'r',encoding='utf-8') as file:
         txt = file.read().split('\n')
    with open(f'', 'r',encoding='utf-8') as file:
        txt_json = file.read().split('\n')


    num  = len(txt)

    model = 
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)  
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)

    pt_path = f''
    model.load_state_dict(torch.load(pt_path, map_location=torch.device('cpu')))

   
    for i in range(0,num):  

        kfb_path = txt[i]

        name= kfb_path.split('/')[-1].split('.')[-1]

    
        if rank ==0:

            print(f'{datetime.datetime.now()},num:{i}/{num}, {kfb_path}')


        json_data = txt_json[i]

        prediction,org_img,heatmap,label_image = image_predict(rank=rank,slide=Slide(kfb_path),model=model,threshold=0.0,
                                                              json_fun=json_label.pancreas_json,json_data=json_data,
                                                              half = False,level=1,batch_size=2,world_size=1,down_sampel=2)
        
        if rank ==0:
    

            w,h,c = heatmap.shape

            scale = 5

            label_image = cv.resize(label_image, (int(h/scale), int(w/scale)))
            prediction = cv.resize(prediction, (int(h/scale), int(w/scale)))
            org_img = cv.resize(org_img, (int(h/scale), int(w/scale)))
            heatmap = cv.resize(heatmap, (int(h/scale), int(w/scale)))

            
            cv.imwrite(f'{image_save_path}/label/{name}.png', label_image)
        
            cv.imwrite(f'{image_save_path}/gray/{name}.png', prediction)

            cv.imwrite(f'{image_save_path}/image/{name}.png', org_img)

            cv.imwrite(f'{image_save_path}/heatmap/{name}.png', heatmap)
        
        

