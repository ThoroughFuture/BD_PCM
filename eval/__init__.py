import torch    
import torchvision
import numpy as np
import cv2 as cv
import os
from tqdm import tqdm
from camel.utils import slice_image_step,slice_image,merge_image_step,merge_image



def camel_relabel(model,data_loader, save_path, half=False,threshold=0.3,pos_or_neg='pos'):
    # channel_mean = torch.tensor((0.485, 0.456, 0.406))
    # channel_std = torch.tensor((0.229, 0.224, 0.225))
    # MEAN = [-mean / std for mean, std in zip(channel_mean, channel_std)]
    # STD = [1 / std for std in channel_std]
    # denormalizer = torchvision.transforms.Normalize(mean=MEAN, std=STD)

    model.eval()

    for i, data in enumerate(tqdm(data_loader, 0, leave=False, ncols=70)):

        image_input = data[0].cuda()  #
        B,C,W,H = image_input.shape

        image_input = slice_image_step(image_input, patch_size=256,step=128)  # B*patch_num*256*256*3
        image_name = data[1]

        if half:
            model = model.half()
            image_input = image_input.half()
        
        with torch.no_grad():   
            logits = model(image_input)  

        sm = torch.softmax(logits, dim=-1)  # softmax (B*patch_num) *2
        
        heatmap = torch.zeros(size=(B,C,W,H)).cuda()

        heatmap = abs(merge_image_step(sm[:,1], heatmap, patch_size=256, step=128))   # B *3 *2048*2048
    
        for b in range(0,B):

            heatmap_batch = heatmap[b,:].squeeze(0).permute(1, 2, 0).cpu().numpy()

            heatmap_batch= heatmap_batch[:, :, 0]

            heatmap_batch = (heatmap_batch > threshold).astype(int).reshape(W,H)  
        
            heatamp_gray = (heatmap_batch* 255).astype(np.uint8) 

            save_gray = np.zeros(shape=(W,H,C)).astype(np.uint8)
            
            #save_gray[:,:,0] = 254

            if pos_or_neg == 'pos':
                save_gray[:,:,0] = heatamp_gray
                save_gray[:,:,1] = heatamp_gray
                save_gray[:,:,2] = heatamp_gray
            elif pos_or_neg == 'neg':
                save_gray[:,:,0] = 254

            cv.imwrite(f'{save_path}{image_name[b]}.png', save_gray)
        
def range_threshold(start=1e-3,end=1,step=0.1):
    out = []
    i = start
    while i<=end:
        out.append(i)
        i+=step
    return out