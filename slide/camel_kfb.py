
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
from scipy.ndimage import zoom



def image_predict(*, slide,image_save_path,name,json_fun=None,json_data=None,default=0,level=1,isblank_option=False,threshold=15,crop_size=2048,step=1024):


    input_size = crop_size
    tile_size =crop_size
    overlap =0


    level = level

    width, height = slide.level_dimensions[level]
    downsample = slide.level_downsamples[level]
    pos_num=0
    neg_num=0

    mask = json_fun(slide,level,json_path=json_data,default=default)

    W,H = mask.shape
    
    label_image = np.zeros((W,H,3), np.uint8)

    temp_mask = (mask == 255).astype(int)
    label_image[:,:,0] = mask
    label_image[:,:,1] = mask*temp_mask
    label_image[:,:,2] = mask*temp_mask
        
    if level == 0:
        label_image = zoom(label_image, (2,2,1), order=0)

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
            
            crop_label_image = label_image[x:x+crop_size,y:y+crop_size,:]
            crop_image = org_img[x:x+crop_size,y:y+crop_size,:] 
            crop_label_image = cv.resize(crop_label_image, (int(crop_size), int(crop_size)))
            crop_image = cv.resize(crop_image,  (int(crop_size), int(crop_size)))

            if isblank_option:
                if is_blank(crop_image,threshold=threshold,list=False):
                    aaaa=1
                else:
                    if 255 in crop_label_image[:,:,0]:
                        if os.path.exists(image_save_path+'/pos_image/'+name):
                            nnnn=1
                        else:
                            os.mkdir(image_save_path+'/pos_image/'+name)
                            os.mkdir(image_save_path+'/pos_label/'+name)
                        pos_num+=1
                        cv.imwrite(f'{image_save_path}/pos_image/{name}/{name}_{x}_{y}.png',crop_image)
                        cv.imwrite(f'{image_save_path}/pos_label/{name}/{name}_{x}_{y}.png',crop_label_image)


                    elif 254 in crop_label_image[:,:,0]:  
                        if os.path.exists(image_save_path+'/neg_image/'+name):
                            nnnn=1
                        else:
                            os.mkdir(image_save_path+'/neg_image/'+name)
                            os.mkdir(image_save_path+'/neg_label/'+name)
                        neg_num+=1
                        cv.imwrite(f'{image_save_path}/neg_image/{name}/{name}_{x}_{y}.png',crop_image)
                        cv.imwrite(f'{image_save_path}/neg_label/{name}/{name}_{x}_{y}.png',crop_label_image)
            else:
                if 255 in crop_label_image[:,:,0]:
                    if os.path.exists(image_save_path+'/pos_image/'+name):
                        nnnn=1
                    else:
                        os.mkdir(image_save_path+'/pos_image/'+name)
                        os.mkdir(image_save_path+'/pos_label/'+name)
                    pos_num+=1
                    cv.imwrite(f'{image_save_path}/pos_image/{name}/{name}_{x}_{y}.png',crop_image)
                    cv.imwrite(f'{image_save_path}/pos_label/{name}/{name}_{x}_{y}.png',crop_label_image)


                elif 254 in crop_label_image[:,:,0]:  
                    if os.path.exists(image_save_path+'/neg_image/'+name):
                        nnnn=1
                    else:
                        os.mkdir(image_save_path+'/neg_image/'+name)
                        os.mkdir(image_save_path+'/neg_label/'+name)
                    neg_num+=1
                    cv.imwrite(f'{image_save_path}/neg_image/{name}/{name}_{x}_{y}.png',crop_image)
                    cv.imwrite(f'{image_save_path}/neg_label/{name}/{name}_{x}_{y}.png',crop_label_image)

    print(f'pos_num:{pos_num},neg_num:{neg_num}')


    return org_img,label_image

if __name__ == '__main__':

    with open(f'', 'r',encoding='utf-8') as file:
        kfb_txt = file.read().split('\n')
    with open(f'', 'r',encoding='utf-8') as file:
        txt_json = file.read().split('\n')


    json_fun = json_label.stomach_json

    assert len(kfb_txt)==len(txt_json)


    image_save_path = ''

    if os.path.exists(image_save_path):
        print('Save path already exists')
    else:
        os.mkdir(image_save_path)
        os.mkdir(image_save_path + '/neg_image')
        os.mkdir(image_save_path + '/neg_label')
        os.mkdir(image_save_path + '/pos_image')
        os.mkdir(image_save_path + '/pos_label')
        os.mkdir(image_save_path + '/image')
        os.mkdir(image_save_path + '/label')
        print('Created successfully')

    num = len(kfb_txt)

    for kk in range(0,num): 

        name = kfb_txt[kk].split('/')[-1].split('.')[0]
        

        print(f'{datetime.datetime.now()},num:{kk}/{num}, {kfb_txt[kk]}')
    
        image = Slide(kfb_txt[kk])       

        json_data = txt_json[kk]

        org_img,label_image = image_predict(image_save_path=image_save_path,name=name,slide = image,json_fun=json_fun,json_data=json_data,default=254 \
                                            ,isblank_option=True,threshold=15,level=1,crop_size=2048,step=1024)
   
        w,h,c = org_img.shape
        scale= 20

        label_image = cv.resize(label_image, (int(h/scale), int(w/scale)))
        org_img = cv.resize(org_img, (int(h/scale), int(w/scale)))
        
        print(org_img.shape)
        label_image = cv.addWeighted(label_image, 0.2, org_img, 0.9, 0)
        cv.imwrite(f'{image_save_path}/image/{name}.png', org_img)
        cv.imwrite(f'{image_save_path}/label/{name}.png', label_image)
            

