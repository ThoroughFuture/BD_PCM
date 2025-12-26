
import cv2 as cv
import numpy as np
import datetime
import tqdm
from tqdm import tqdm
import os
import json
from camel.slide.utils.slide import Slide
from camel.slide import create_grids,is_blank
from camel.slide import json_label
import pandas as pd
import subprocess  
import re  
  

def image_predict(*, image,train_test_val,label,name,crop_size=2048,step=2048,level=1):


    input_size = crop_size
    tile_size = crop_size
    overlap = 0
    slide = image

    level = level

    width, height = slide.level_dimensions[level]
    downsample = slide.level_downsamples[level]


    num_tiles_x, num_tiles_y, grid_list = create_grids(image_size=(width, height),
                                                       tile_size=tile_size,
                                                       overlap=overlap)

    org_img  = None
    prediction_gray = None
    heatmap_img  = None
    batch_size = 1
    input_patch = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    input_patch_batch = np.zeros((batch_size, input_size, input_size, 3), dtype=np.uint8)

    for s in tqdm(range(0, len(grid_list), batch_size), 0, leave=False, ncols=70):
        e = min(s + batch_size, len(grid_list))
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


    org_img = org_img[0:height, 0:width,:]
    
    w,h,c = org_img.shape

    for x in tqdm(range(0,w-crop_size+1,step), 0, leave=False, ncols=70):
        for y in range(0,h-crop_size+1,step):

            crop_image = org_img[x:x+crop_size,y:y+crop_size,:] 
            if is_blank(crop_image):
                aaaa=1
            else: 
                if train_test_val == 0:
                    if label == 1:
                        if os.path.exists(image_save_path+'/train/pos_image/'+name):
                            nnnn=1
                        else:
                            os.mkdir(image_save_path+'/train/pos_image/'+name)
                        cv.imwrite(f'{image_save_path}/train/pos_image/{name}/{name}_{x}_{y}.png',crop_image) 
                    
                    else:
                        if os.path.exists(image_save_path+'/train/neg_image/'+name):
                            nnnn=1
                        else:
                            os.mkdir(image_save_path+'/train/neg_image/'+name)
                        cv.imwrite(f'{image_save_path}/train/neg_image/{name}/{name}_{x}_{y}.png',crop_image)

                elif train_test_val == 1:
                    if label == 1:
                        if os.path.exists(image_save_path+'/test/pos_image/'+name):
                            nnnn=1
                        else:
                            os.mkdir(image_save_path+'/test/pos_image/'+name)
                        cv.imwrite(f'{image_save_path}/test/pos_image/{name}/{name}_{x}_{y}.png',crop_image) 
                    
                    else:
                        if os.path.exists(image_save_path+'/test/neg_image/'+name):
                            nnnn=1
                        else:
                            os.mkdir(image_save_path+'/test/neg_image/'+name)
                        cv.imwrite(f'{image_save_path}/test/neg_image/{name}/{name}_{x}_{y}.png',crop_image) 
                
                elif train_test_val == 2:
                    if label == 1:
                        if os.path.exists(image_save_path+'/val/pos_image/'+name):
                            nnnn=1
                        else:
                            os.mkdir(image_save_path+'/val/pos_image/'+name)
                        cv.imwrite(f'{image_save_path}/val/pos_image/{name}/{name}_{x}_{y}.png',crop_image) 
                    
                    else:
                        if os.path.exists(image_save_path+'/val/neg_image/'+name):
                            nnnn=1
                        else:
                            os.mkdir(image_save_path+'/val/neg_image/'+name)
                        cv.imwrite(f'{image_save_path}/val/neg_image/{name}/{name}_{x}_{y}.png',crop_image) 
                
                else:
                    print('Grouping error')


    return org_img

if __name__ == '__main__':

    image_save_path = ''

    if os.path.exists(image_save_path):
        print('Save path already exists')
    else:
        os.mkdir(image_save_path)
        os.mkdir(image_save_path+ '/val')
        os.mkdir(image_save_path + '/val/neg_image')
        os.mkdir(image_save_path + '/val/pos_image')
        os.mkdir(image_save_path+ '/train')
        os.mkdir(image_save_path + '/train/neg_image')
        os.mkdir(image_save_path + '/train/pos_image')
        os.mkdir(image_save_path+ '/test')
        os.mkdir(image_save_path + '/test/neg_image')
        os.mkdir(image_save_path + '/test/pos_image')

        os.mkdir(image_save_path + '/image')
        print('Created successfully')

    with open('', 'r', encoding='utf_8_sig') as file:
        kfb_path = file.read().split('\n')
    label_index = [1 for x in kfb_path]
    train_test_val_index = [0 for x in kfb_path]


    num = len(kfb_path)
    
    for i in range(200,num):
        name = kfb_path[i].split('/')[-1].split('.')[0]

        try:

            import subprocess

            command = f"thoslide-tool --info --path '{kfb_path[i]}'"
            output = subprocess.check_output(command, shell=True, text=True)

            um_per_pixel = None
            for line in output.split('\n'):
                if 'um/pixel:' in line:
                    um_per_pixel = line.split(':')[1].strip()
                    break

            if um_per_pixel is not None:
                print(f"um/pixel: {um_per_pixel}")
            else:
                print("um/pixel value not found")
            n = 0
            if float(um_per_pixel) >0.3:
                n = 1
            if float(um_per_pixel) < 0.1:
                n = -1

            a = Slide(kfb_path[i])

            name = kfb_path[i].split('/')[-1].split('.')[0]

            print(f'{i}/{num},{kfb_path[i]}')

            if os.path.exists(f'{image_save_path}/image/{name}.png'):
                continue

            label = label_index[i]
            train_test_val =  train_test_val_index[i]
            org_img = image_predict(image=Slide(kfb_path[i]),train_test_val=train_test_val,label =label,name = name,crop_size=2048,step=2048,level=1-n )

            w,h,c = org_img.shape

            scale = 15

            org_img = cv.resize(org_img, (int(h/scale), int(w/scale)))
        
            print(org_img.shape)

            cv.imwrite(f'{image_save_path}/image/{name}.png', org_img)

        except:
            print(f'Error:{i}/{num},{datetime.datetime.now()},{kfb_path[i]}')
        

