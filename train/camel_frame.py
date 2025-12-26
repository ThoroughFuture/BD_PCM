import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import torch.distributed as dist
import math
import sys
import numpy as np
import matplotlib.pyplot as plt
import datetime
import os
from camel.distributed import distributed_concat
from camel.utils import Dice
from camel.utils import roc
from camel.utils import slice_image, get_lossid_and_labels


# current_path = os.path.abspath(__file__)
# current_dir = os.path.dirname(current_path)
# log_dir = os.path.dirname(current_dir)



def train_rate(args, model, rank, train_loader, optimizer,lr_decay,name,pt_path,log_dir,distributed='DDP',grad_freeze=None):
    Train_Plot = []
    grad_plot = []
    loss_Plot = []
  
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    ce_loss = nn.CrossEntropyLoss().cuda()
    if grad_freeze is None:
        model.train()
        
    else:
        model = grad_freeze(model)

    for epoch in range(0, args.epoch + 1):
        
        if distributed=='FSDP':
            ddp_loss = torch.zeros(2).to(rank)
            fsdp =1
        elif distributed=='DDP':
            ddp = 1
        train_loss = 0
        plot_loss = 0

        train_loader.sampler.set_epoch(epoch)
        
        for i, data in enumerate(tqdm(train_loader, 0, leave=False, ncols=70)):

            image_input_0 = data[0].cuda() 
            image_input_0 = slice_image(image_input_0)  # B*patch_num*128*128*3
            image_input_1 = data[1].cuda() 
            image_input_1 = slice_image(image_input_1)

            rate = data[3].cuda()  
  
            image_input = torch.cat([image_input_0, image_input_1], dim=0) 

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.amp):
                optimizer.zero_grad()

                logits = model(image_input)
                logits_0 = logits[:logits.shape[0] // 2, :]
                logits_1 = logits[logits.shape[0] // 2:, :]
                sm_0 = torch.softmax(logits_0, dim=-1)
                sm_1 = torch.softmax(logits_1, dim=-1).cuda()

                logits_0, logits_1, label = get_lossid_and_labels(sm_0, sm_1, logits_0, logits_1, args.batch_size, rate)

                logits_select = torch.cat([logits_0, logits_1], dim=0)

                loss = ce_loss(logits_select, label)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            label = data[2].cuda()
            label = slice_image(label)

            prediction_label = [0]
            prediction_1 = [0]

            for lb in range(label.shape[0]):
                label[lb] = label[lb] * 255

                if 255 in label[lb]:
                    prediction_label.append(1)
                    prediction_1.append(sm_1[lb, 1].item())
                elif 254 in label[lb] and 0 not in label[lb]:
                    prediction_label.append(0)
                    prediction_1.append(sm_1[lb, 1].item())

                prediction_label.append(0)
                prediction_1.append(sm_0[lb, 1].item())

            if len(prediction_label) > 1:
                prediction_1.pop(0)
                prediction_label.pop(0)

            prediction_label = torch.tensor(prediction_label).cuda()
            prediction_1 = torch.tensor(prediction_1).cuda()

            if (i + 1) % 20000 == 0:
                lr_decay.step()
                for params in optimizer.param_groups:
                    curr_lr = params['lr']
                    lr_decay.step()
                print(f'learn_rate:{curr_lr}')

            if (i) % 10000 == 0:
                sm_roc = prediction_1.detach().cpu().numpy()
                label_roc = prediction_label.detach().cpu().numpy()
            else:
                sm_roc = np.concatenate((sm_roc, prediction_1.detach().cpu().numpy().reshape(-1)), axis=0)
                label_roc = np.concatenate(( label_roc, prediction_label.detach().cpu().numpy().reshape(-1)), axis=0)

            train_loss += loss.detach().item() * args.batch_size
            plot_loss += loss.detach().item() * args.batch_size
            
            if math.isnan(loss):
                sys.exit('Loss error')

            if (i + 1) % 1000 == 0:

                cutoff = roc.roc(label_roc, sm_roc, epoch, name, log_dir)
                mask = torch.tensor((sm_roc > cutoff).astype(int)) * torch.ones_like(torch.from_numpy(sm_roc))
                dsc, iou = Dice(mask, torch.from_numpy(label_roc))

                if args.world_size != 1:
                    dsc = dsc.unsqueeze(0).unsqueeze(0).cuda()
                    iou = iou.unsqueeze(0).unsqueeze(0).cuda()

                    dsc = distributed_concat(dsc, args.world_size)
                    iou = distributed_concat(iou, args.world_size)

                    dsc = torch.mean(dsc)
                    iou = torch.mean(iou)

                if rank == 0:
                    
                    torch.save(optimizer.state_dict(), pt_path + "optimizer_temp.pt")
                    torch.save(model.state_dict(), pt_path + "temp.pt")

                    print(f"loss:{round(plot_loss / 1000, 6)},dice:{round(dsc.item(), 4)},iou:{round(iou.item(), 4)}")
                     
                    loss_Plot.append(plot_loss / 1000)
                    plot_loss = 0
                    fig, ax1 = plt.subplots()
                    plt.xticks(rotation=45)
                    ax1.plot(loss_Plot, color="blue", label="Train_Loss")
                    ax1.set_xlabel("item")
                    ax1.set_ylabel("Train_Loss")
                    plt.savefig(os.path.join(f'{log_dir}/logging/Loss_small_{name}.jpg'))
                    plt.close()

                    paramet = list(model.parameters())
                    grad_sum = 0
                    for g in paramet:
                        if g.grad is not None:
                            grad_sum += torch.sum(abs(g.grad)).item()

                    grad_plot.append(grad_sum)
                    fig, ax1 = plt.subplots()
                    plt.xticks(rotation=45)
                    ax1.plot(grad_plot, color="red", label="Grad")
                    ax1.set_xlabel("item")
                    ax1.set_ylabel("Grad")
                    plt.savefig(os.path.join(f'{log_dir}/logging/grad_{name}.jpg'))
                    plt.close()
        train_loss = train_loss / i
        lr_decay.step()
        for params in optimizer.param_groups:
            curr_lr = params['lr']

        if distributed == 'FSDP':
            ddp_loss[0] += loss.item()
            ddp_loss[1] += len(data)
            dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
            fsdp = 1
        elif distributed == 'DDP':
            ddp = 1


        print("\r ", end="")

        cutoff = roc.roc(label_roc, sm_roc, epoch, name, log_dir)
        mask = torch.tensor((sm_roc > cutoff).astype(int)) * torch.ones_like(torch.from_numpy(sm_roc))
        dsc, iou = Dice(mask, torch.from_numpy(label_roc))

        if args.world_size != 1:
            dsc = dsc.unsqueeze(0).unsqueeze(0).cuda()
            iou = iou.unsqueeze(0).unsqueeze(0).cuda()

            dsc = distributed_concat(dsc, args.world_size)
            iou = distributed_concat(iou, args.world_size)

            dsc = torch.mean(dsc)
            iou = torch.mean(iou)

        if rank == 0:
            print('{},Epoch:{},Train_Loss:{},lr:{}'.format(datetime.datetime.now(), epoch, round(train_loss, 5), curr_lr))

            Train_Plot.append(train_loss)
            fig, ax1 = plt.subplots()
            plt.xticks(rotation=45)
            ax1.plot(Train_Plot, color="blue", label="Train_Loss")
            ax1.set_xlabel("item")
            ax1.set_ylabel("Train_Loss")
            plt.savefig(os.path.join(f'{log_dir}/logging/Loss_{name}.jpg'))
            plt.close()

            result_record = f'time:{datetime.datetime.now()},Epoch:{epoch},Train_Loss:{round(train_loss, 5)}\n' \
            f'dice:{round(dsc.item(), 4)},iou:{round(iou.item(), 4)}\n' \
            f'batch_size:{args.batch_size},learn_rate:{curr_lr}'
                
            with open(f'{log_dir}/logging/result_{name}.txt', mode='a') as f:
                f.write(result_record + '\n')

        if rank == 0:
            torch.save(model.state_dict(), pt_path + f"Encoder_{epoch}.pt")
    dist.destroy_process_group()




def test(args, model, rank, test_loader, name, log_dir, distributed='DDP'):
    model.eval()

    ce_loss = nn.CrossEntropyLoss().cuda()

    train_loss = 0
    plot_loss = 0

    test_loader.sampler.set_epoch(1)
    
    for i, data in enumerate(tqdm(test_loader, 0, leave=False, ncols=70)):

        image_input = data[0].cuda()
        image_input = slice_image(image_input)
        label = data[1].cuda()
        label = slice_image(label)
        with torch.no_grad():
           
            logits = model(image_input)  # (2*B*patch_num) *2
            sm = torch.softmax(logits, dim=-1)  # softmax (B*patch_num) *2           

        prediction_label = [0]
        prediction_1 = [0]

        for lb in range(label.shape[0]):
            label[lb] = label[lb]*255
                
            if 255 in label[lb]:# and label[lb].sum()>= 12533760: #256*256*255*0.75
                prediction_label.append(1)
                prediction_1.append(sm[lb,1].item())
            elif 254 in label[lb] and 0 not in label[lb]:
                prediction_label.append(0)
                prediction_1.append(sm[lb,1].item())

        if len(prediction_label) > 1:
            prediction_1.pop(0)
            prediction_label.pop(0)

        prediction_label=torch.tensor(prediction_label).cuda()
        prediction_1=torch.tensor(prediction_1).cuda()

        if i ==0:
            sm_roc = prediction_1.detach().cpu().numpy()
            label_roc = prediction_label.detach().cpu().numpy()
        else:
            sm_roc = np.concatenate((sm_roc, prediction_1.detach().cpu().numpy().reshape(-1)), axis=0)
            label_roc = np.concatenate(( label_roc, prediction_label.detach().cpu().numpy().reshape(-1)), axis=0)

        

        if (i + 1) % 1000 == 0:

            cutoff = roc.roc(label_roc,sm_roc,'test',name,log_dir) 
            mask = torch.tensor((sm_roc > cutoff).astype(int)) * torch.ones_like(torch.from_numpy(sm_roc))
            dsc, iou = Dice(mask, torch.from_numpy(label_roc))

            if args.world_size !=1:
                dsc = dsc.unsqueeze(0).unsqueeze(0).cuda()
                iou = iou.unsqueeze(0).unsqueeze(0).cuda()

                dsc = distributed_concat(dsc, args.world_size)
                iou = distributed_concat(iou, args.world_size)

                dsc = torch.mean(dsc)
                iou = torch.mean(iou)

            if rank == 0:  

                print(f"Test:  dice:{round(dsc.item(),4)},iou:{round(iou.item(),4)}")
                    
    train_loss = train_loss / i
   
    print("\r ", end="")

    
    cutoff = roc.roc(label_roc,sm_roc,f'test',name,log_dir) 
    mask = torch.tensor((sm_roc > cutoff).astype(int)) * torch.ones_like(torch.from_numpy(sm_roc))
    dsc, iou = Dice(mask, torch.from_numpy(label_roc))

    if args.world_size !=1:
        dsc = dsc.unsqueeze(0).unsqueeze(0).cuda()
        iou = iou.unsqueeze(0).unsqueeze(0).cuda()

        dsc = distributed_concat(dsc, args.world_size)
        iou = distributed_concat(iou, args.world_size)

        dsc = torch.mean(dsc)
        iou = torch.mean(iou)

    if rank == 0:
        
        result_record = f'Test:time:{datetime.datetime.now()},dice:{round(dsc.item(),4)},iou:{round(iou.item(),4)}\n'
     
        with open(f'{log_dir}/logging/result_{name}.txt', mode='a') as f:
            f.write(result_record + '\n')

    dist.destroy_process_group()

##################################################################################################################

def train_with_test_rate(args, model, rank, train_loader,test_loader, optimizer,lr_decay,name,pt_path,log_dir,distributed='DDP',grad_freeze=None):
    Train_Plot = []
    grad_plot = []
    loss_Plot = []

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    ce_loss = nn.CrossEntropyLoss().cuda()
    for epoch in range(0, args.epoch + 1):
        
        if grad_freeze is None:
            model.train()
        else:
            model = grad_freeze(model)

        if distributed=='FSDP':
            ddp_loss = torch.zeros(2).to(rank)
            fsdp =1
        elif distributed=='DDP':
            ddp = 1

        train_loss = 0
        plot_loss = 0

        train_loader.sampler.set_epoch(epoch)
        
        for i, data in enumerate(tqdm(train_loader, 0, leave=False, ncols=70)):

            image_input_0 = data[0].cuda() 
            image_input_0 = slice_image(image_input_0)  # B*patch_num*128*128*3
            image_input_1 = data[1].cuda() 
            image_input_1 = slice_image(image_input_1)

            rate = data[3].cuda() 
  
            image_input = torch.cat([image_input_0, image_input_1], dim=0)  

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.amp):
                optimizer.zero_grad()

                logits = model(image_input)  # (2*B*patch_num) *2
                logits_0 = logits[:logits.shape[0] // 2, :]
                logits_1 = logits[logits.shape[0] // 2:, :]
                sm_0 = torch.softmax(logits_0, dim=-1)  # softmax (B*patch_num) *2
                sm_1 = torch.softmax(logits_1, dim=-1).cuda()

                logits_0, logits_1, label = get_lossid_and_labels(sm_0, sm_1, logits_0, logits_1,args.batch_size,rate)

                logits_select = torch.cat([logits_0, logits_1], dim=0)  

                loss = ce_loss(logits_select, label)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            label = data[2].cuda()
            label = slice_image(label)

            prediction_label = [0]
            prediction_1 = [0]

            for lb in range(label.shape[0]):
                label[lb] = label[lb]*255
                    
                if 255 in label[lb] :#and label[lb].sum()>= 12533760: #256*256*255*0.75
                    prediction_label.append(1)
                    prediction_1.append(sm_1[lb,1].item())
                elif 254 in label[lb] and 0 not in label[lb]:
                    prediction_label.append(0)
                    prediction_1.append(sm_1[lb,1].item())

                prediction_label.append(0)  
                prediction_1.append(sm_0[lb,1].item())

            if len(prediction_label) > 1:
                prediction_1.pop(0)
                prediction_label.pop(0)

            prediction_label=torch.tensor(prediction_label).cuda()
            prediction_1=torch.tensor(prediction_1).cuda()

            if i ==0:
                sm_roc = prediction_1.detach().cpu().numpy()
                label_roc = prediction_label.detach().cpu().numpy()
            else:
                sm_roc = np.concatenate((sm_roc, prediction_1.detach().cpu().numpy().reshape(-1)), axis=0)
                label_roc = np.concatenate(( label_roc, prediction_label.detach().cpu().numpy().reshape(-1)), axis=0)

            train_loss += loss.detach().item() * args.batch_size
            plot_loss += loss.detach().item() * args.batch_size
            
            if math.isnan(loss):
                sys.exit('损失报错')
            
            if (i + 1) % 20000 == 0:
                lr_decay.step() 
                for params in optimizer.param_groups:
                    curr_lr = params['lr']
                    lr_decay.step() 
                print(f'learn_rate:{curr_lr}')

            if (i + 1) % 1000 == 0:

                cutoff = roc.roc(label_roc,sm_roc,epoch,name,log_dir) 
                mask = torch.tensor((sm_roc > cutoff).astype(int)) * torch.ones_like(torch.from_numpy(sm_roc))
                dsc, iou = Dice(mask, torch.from_numpy(label_roc))

                if args.world_size !=1:
                    dsc = dsc.unsqueeze(0).unsqueeze(0).cuda()
                    iou = iou.unsqueeze(0).unsqueeze(0).cuda()

                    dsc = distributed_concat(dsc, args.world_size)
                    iou = distributed_concat(iou, args.world_size)

                    dsc = torch.mean(dsc)
                    iou = torch.mean(iou)

                if rank == 0:  
                    torch.save(optimizer.state_dict(), pt_path + f"optimizer_temp.pt")
                    torch.save(model.state_dict(), pt_path + f"temp.pt")
                    print(f"loss:{round(plot_loss / 1000,6)},dice:{round(dsc.item(),4)},iou:{round(iou.item(),4)}")
                     
                    loss_Plot.append(plot_loss / 1000)
                    plot_loss = 0
                    fig, ax1 = plt.subplots()
                    plt.xticks(rotation=45)
                    ax1.plot(loss_Plot, color="blue", label="Train_Loss")
                    ax1.set_xlabel("item")
                    ax1.set_ylabel("Train_Loss")
                    plt.savefig(os.path.join(f'{log_dir}/logging/Loss_small_{name}.jpg'))
                    plt.close()

                    paramet = list(model.parameters())
                    grad_sum = 0
                    for g in paramet:
                        if g.grad is not None:
                            grad_sum += torch.sum(abs(g.grad)).item()

                    grad_plot.append(grad_sum)
                    fig, ax1 = plt.subplots()
                    plt.xticks(rotation=45)
                    ax1.plot(grad_plot, color="red", label="Grad")
                    ax1.set_xlabel("item")
                    ax1.set_ylabel("Grad")
                    plt.savefig(os.path.join(f'{log_dir}/logging/grad_{name}.jpg'))
                    plt.close()
        train_loss = train_loss / i
        lr_decay.step()
        for params in optimizer.param_groups:
            curr_lr = params['lr']

        if distributed == 'FSDP':
            ddp_loss[0] += loss.item()
            ddp_loss[1] += len(data)
            dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
            fsdp = 1
        elif distributed == 'DDP':
            ddp = 1


        print("\r ", end="")
        cutoff = roc.roc(label_roc,sm_roc,epoch,name,log_dir) 
        mask = torch.tensor((sm_roc > cutoff).astype(int)) * torch.ones_like(torch.from_numpy(sm_roc))
        dsc, iou = Dice(mask, torch.from_numpy(label_roc))

        if args.world_size !=1:
            dsc = dsc.unsqueeze(0).unsqueeze(0).cuda()
            iou = iou.unsqueeze(0).unsqueeze(0).cuda()

            dsc = distributed_concat(dsc, args.world_size)
            iou = distributed_concat(iou, args.world_size)

            dsc = torch.mean(dsc)
            iou = torch.mean(iou)

        if rank == 0:
            
            print('{},Epoch:{},Train_Loss:{},lr:{}'.format(datetime.datetime.now(), epoch, round(train_loss, 5), curr_lr))

            Train_Plot.append(train_loss)
            fig, ax1 = plt.subplots()
            plt.xticks(rotation=45)
            ax1.plot(Train_Plot, color="blue", label="Train_Loss")
            ax1.set_xlabel("item")
            ax1.set_ylabel("Train_Loss")
            plt.savefig(os.path.join(f'{log_dir}/logging/Loss_{name}.jpg'))
            plt.close()

            result_record = f'time:{datetime.datetime.now()},Epoch:{epoch},Train_Loss:{round(train_loss, 5)}\n' \
            f'dice:{round(dsc.item(), 4)},iou:{round(iou.item(), 4)}\n' \
            f'batch_size:{args.batch_size},learn_rate:{curr_lr}'
                
            with open(f'{log_dir}/logging/result_{name}.txt', mode='a') as f:
                f.write(result_record + '\n')

        if rank == 0:
            torch.save(model.state_dict(), pt_path + f"Encoder_{epoch}.pt")

        model.eval()

        

        test_loader.sampler.set_epoch(1)  
        
        for i, data in enumerate(tqdm(test_loader, 0, leave=False, ncols=70)):

            image_input = data[0].cuda() #
            image_input = slice_image(image_input)  # B*patch_num*128*128*3
            label = data[1].cuda()
            label = slice_image(label)
            with torch.no_grad():
            
                logits = model(image_input)  # (2*B*patch_num) *2
                sm = torch.softmax(logits, dim=-1)  # softmax (B*patch_num) *2           

            prediction_label = [0]
            prediction_1 = [0]

            for lb in range(label.shape[0]):
                label[lb] = label[lb]*255
                    
                if 255 in label[lb] :#and label[lb].sum()>= 12533760: #256*256*255*0.75
                    prediction_label.append(1)
                    prediction_1.append(sm[lb,1].item())
                elif 254 in label[lb] and 0 not in label[lb]:
                    prediction_label.append(0)
                    prediction_1.append(sm[lb,1].item())

            if len(prediction_label) > 1:
                prediction_1.pop(0)
                prediction_label.pop(0)

            prediction_label=torch.tensor(prediction_label).cuda()
            prediction_1=torch.tensor(prediction_1).cuda()

            if i ==0:
                sm_roc = prediction_1.detach().cpu().numpy()
                label_roc = prediction_label.detach().cpu().numpy()
            else:
                sm_roc = np.concatenate((sm_roc, prediction_1.detach().cpu().numpy().reshape(-1)), axis=0)
                label_roc = np.concatenate(( label_roc, prediction_label.detach().cpu().numpy().reshape(-1)), axis=0)

        
            if (i + 1) % 1000 == 0:
                cutoff = roc.roc(label_roc,sm_roc,'test',name,log_dir) 

                mask = torch.tensor((sm_roc > cutoff).astype(int)) * torch.ones_like(torch.from_numpy(sm_roc))
                dsc, iou = Dice(mask, torch.from_numpy(label_roc))

                if args.world_size !=1:
                    dsc = dsc.unsqueeze(0).unsqueeze(0).cuda()
                    iou = iou.unsqueeze(0).unsqueeze(0).cuda()

                    dsc = distributed_concat(dsc, args.world_size)
                    iou = distributed_concat(iou, args.world_size)

                    dsc = torch.mean(dsc)
                    iou = torch.mean(iou)

                if rank == 0:  

                    print(f"Test:  dice:{round(dsc.item(),4)},iou:{round(iou.item(),4)}")
                        
        print("\r ", end="")
        cutoff = roc.roc(label_roc,sm_roc,f'test_{epoch}',name,log_dir) 

        mask = torch.tensor((sm_roc > cutoff).astype(int)) * torch.ones_like(torch.from_numpy(sm_roc))
        dsc, iou = Dice(mask, torch.from_numpy(label_roc))

        if args.world_size !=1:
            dsc = dsc.unsqueeze(0).unsqueeze(0).cuda()
            iou = iou.unsqueeze(0).unsqueeze(0).cuda()

            dsc = distributed_concat(dsc, args.world_size)
            iou = distributed_concat(iou, args.world_size)

            dsc = torch.mean(dsc)
            iou = torch.mean(iou)
            
        if rank == 0:           
            result_record = f'Test:time:{datetime.datetime.now()},dice:{round(dsc.item(),4)},iou:{round(iou.item(),4)}\n'
        
            with open(f'{log_dir}/logging/result_{name}.txt', mode='a') as f:
                f.write(result_record + '\n')

    dist.destroy_process_group()




def train(args, model, rank, train_loader, optimizer,lr_decay,name,pt_path,log_dir,distributed='DDP',grad_freeze=None,rate =0.1):
    Train_Plot = []
    grad_plot = []
    loss_Plot = []
    
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    ce_loss = nn.CrossEntropyLoss().cuda()

    if grad_freeze is None:
        model.train()
        
    else:
        model = grad_freeze(model)
    
    for epoch in range(0, args.epoch + 1):

        train_loss = 0
        plot_loss = 0
        if distributed=='FSDP':
            ddp_loss = torch.zeros(2).to(rank)
            fsdp =1
        elif distributed=='DDP':
            ddp = 1
        train_loader.sampler.set_epoch(epoch)
        
        for i, data in enumerate(tqdm(train_loader, 0, leave=False, ncols=70)):
    
            
            image_input_0 = data[0].cuda() 
            image_input_0 = slice_image(image_input_0)  
            image_input_1 = data[1].cuda()  
            image_input_1 = slice_image(image_input_1)
  
            image_input = torch.cat([image_input_0, image_input_1], dim=0)  

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.amp):
                optimizer.zero_grad()

                logits = model(image_input)  # (2*B*patch_num) *2
                logits_0 = logits[:logits.shape[0] // 2, :]
                logits_1 = logits[logits.shape[0] // 2:, :]
                sm_0 = torch.softmax(logits_0, dim=-1)  # softmax (B*patch_num) *2
                sm_1 = torch.softmax(logits_1, dim=-1).cuda()

                logits_0, logits_1, label = get_lossid_and_labels(sm_0, sm_1, logits_0, logits_1,args.batch_size,rate=rate)

                logits_select = torch.cat([logits_0, logits_1], dim=0)  

                loss = ce_loss(logits_select, label)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            train_loss += loss.detach().item() * args.batch_size
            plot_loss += loss.detach().item() * args.batch_size
            
            if math.isnan(loss):
                sys.exit('损失报错')
            
            if (i + 1) % 20000 == 0:
                lr_decay.step()  
                for params in optimizer.param_groups:
                    curr_lr = params['lr']
                    lr_decay.step() 
                print(f'learn_rate:{curr_lr}')
                
            if (i + 1) % 1000 == 0:
                if rank == 0:  # 防止每个进程都保存一次
                    torch.save(optimizer.state_dict(), pt_path + f"optimizer_temp.pt")
                    torch.save(model.state_dict(), pt_path + f"temp.pt")
                    print(f"loss:{round(plot_loss / 1000,6)}")
                     
                    loss_Plot.append(plot_loss / 1000)
                    plot_loss = 0
                    fig, ax1 = plt.subplots()
                    plt.xticks(rotation=45)
                    ax1.plot(loss_Plot, color="blue", label="Train_Loss")
                    ax1.set_xlabel("item")
                    ax1.set_ylabel("Train_Loss")
                    plt.savefig(os.path.join(f'{log_dir}/logging/Loss_small_{name}.jpg'))
                    plt.close()

                    paramet = list(model.parameters())
                    grad_sum = 0
                    for g in paramet:
                        if g.grad is not None:
                            grad_sum += torch.sum(abs(g.grad)).item()

                    grad_plot.append(grad_sum)
                    fig, ax1 = plt.subplots()
                    plt.xticks(rotation=45)
                    ax1.plot(grad_plot, color="red", label="Grad")
                    ax1.set_xlabel("item")
                    ax1.set_ylabel("Grad")
                    plt.savefig(os.path.join(f'{log_dir}/logging/grad_{name}.jpg'))
                    plt.close()
        train_loss = train_loss / i
        lr_decay.step()  # 学习率衰减
        for params in optimizer.param_groups:
            curr_lr = params['lr']

        print("\r ", end="")
        if rank == 0:
            
           
            print('{},Epoch:{},Train_Loss:{},lr:{}'.format(datetime.datetime.now(), epoch, round(train_loss, 5), curr_lr))

            Train_Plot.append(train_loss)
            fig, ax1 = plt.subplots()
            plt.xticks(rotation=45)
            ax1.plot(Train_Plot, color="blue", label="Train_Loss")
            ax1.set_xlabel("item")
            ax1.set_ylabel("Train_Loss")
            plt.savefig(os.path.join(f'{log_dir}/logging/Loss_{name}.jpg'))
            plt.close()

            result_record = f'time:{datetime.datetime.now()},Epoch:{epoch},Train_Loss:{round(train_loss, 5)}\n' \
                        f'batch_size:{args.batch_size},learn_rate:{curr_lr}'
                
            with open(f'{log_dir}/logging/result_{name}.txt', mode='a') as f:
                f.write(result_record + '\n')


        if distributed=='FSDP':
            ddp_loss[0] += loss.item()
            ddp_loss[1] += len(data)
            dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
            fsdp =1
        elif distributed=='DDP':
            ddp = 1

        if rank == 0:
            torch.save(model.state_dict(), pt_path + f"Encoder_{epoch}.pt")
    dist.destroy_process_group()


