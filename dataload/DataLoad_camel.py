import sys
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
from torchvision import transforms
import torch
import numpy as np
import random
from camel.dataload.Augment import A_transformer, image_rotate_camel
from camel.utils import slice_image


class data_load(Dataset):
    def __init__(self, pos_dir, neg_dir):
        super(data_load, self).__init__()
        self.t = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

        self.t2 = transforms.Compose([
            transforms.ToTensor(),
        ])

        self.pos_path = np.array(pd.read_table(pos_dir, sep='\t', encoding='utf_8_sig', header=None)).tolist()
        self.neg_path = np.array(pd.read_table(neg_dir, sep='\t', encoding='utf_8_sig', header=None)).tolist()
        self.pos_path.pop(-1)
        self.neg_path.pop(-1)
        random.shuffle(self.pos_path)
        random.shuffle(self.neg_path)
        len_neg = len(self.neg_path)
        len_pos = len(self.pos_path)
        if len_neg > len_pos:
            for i in range(len_neg - len_pos):
                self.pos_path.append(self.pos_path[np.random.randint(low=0, high=len_pos)])
        elif len_neg < len_pos:
            for i in range(len_pos - len_neg):
                self.neg_path.append(self.neg_path[np.random.randint(low=0, high=len_neg)])
        cc = list(zip(self.pos_path, self.neg_path))
        random.shuffle(cc)
        self.pos_path[:], self.neg_path[:] = zip(*cc)

    def __getitem__(self, item):
        pos_path = self.pos_path[item]
        neg_path = self.neg_path[item]

        if random.random() >= 0.8:
            pos_image = self.t(A_transformer(Image.open(pos_path[0]).convert('RGB')))
            neg_image = self.t(A_transformer(Image.open(neg_path[0]).convert('RGB')))
        else:
            if random.random() >= 0.5:
                pos_image = self.t(Image.open(pos_path[0]).convert('RGB'))
            else:
                pos_image = Image.open(pos_path[0]).convert('RGB')
                pos_image = np.array(pos_image)[:, :, ::-1]
                pos_image = self.t(Image.fromarray(np.uint8(pos_image)))

            if random.random() >= 0.5:
                neg_image = self.t(Image.open(neg_path[0]).convert('RGB'))
            else:
                neg_image = Image.open(neg_path[0]).convert('RGB')
                neg_image = np.array(neg_image)[:, :, ::-1]
                neg_image = self.t(Image.fromarray(np.uint8(neg_image)))

        neg_image, pos_image, _ = image_rotate_camel(neg_image, pos_image, pos_image[0, :, :])

        return neg_image, pos_image

    def __len__(self):
        return len(self.pos_path)


class data_load_rate(Dataset):
    def __init__(self, pos_dir, neg_dir):
        super(data_load_rate, self).__init__()
        self.t = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

        self.t2 = transforms.Compose([
            transforms.ToTensor(),
        ])

        self.pos_path = np.array(pd.read_table(pos_dir, sep='\t', encoding='utf_8_sig', header=None)).tolist()
        self.neg_path = np.array(pd.read_table(neg_dir, sep='\t', encoding='utf_8_sig', header=None)).tolist()
        self.pos_path.pop(-1)
        self.neg_path.pop(-1)
        random.shuffle(self.pos_path)
        random.shuffle(self.neg_path)
        len_neg = len(self.neg_path)
        len_pos = len(self.pos_path)
        if len_neg > len_pos:
            for i in range(len_neg - len_pos):
                self.pos_path.append(self.pos_path[np.random.randint(low=0, high=len_pos)])
        elif len_neg < len_pos:
            for i in range(len_pos - len_neg):
                self.neg_path.append(self.neg_path[np.random.randint(low=0, high=len_neg)])
        cc = list(zip(self.pos_path, self.neg_path))
        random.shuffle(cc)
        self.pos_path[:], self.neg_path[:] = zip(*cc)

    def __getitem__(self, item):
        pos_path = self.pos_path[item][0].split(',')
        neg_path = self.neg_path[item]

        label_path = pos_path[0].replace("image", "label")
        rate = torch.tensor([float(pos_path[1])], dtype=torch.float64)

        if random.random() >= 0.8:
            pos_image = self.t(A_transformer(Image.open(pos_path[0]).convert('RGB')))
            neg_image = self.t(A_transformer(Image.open(neg_path[0]).convert('RGB')))
        else:
            if random.random() >= 0.5:
                pos_image = self.t(Image.open(pos_path[0]).convert('RGB'))
            else:
                pos_image = Image.open(pos_path[0]).convert('RGB')
                pos_image = np.array(pos_image)[:, :, ::-1]
                pos_image = self.t(Image.fromarray(np.uint8(pos_image)))

            if random.random() >= 0.5:
                neg_image = self.t(Image.open(neg_path[0]).convert('RGB'))
            else:
                neg_image = Image.open(neg_path[0]).convert('RGB')
                neg_image = np.array(neg_image)[:, :, ::-1]
                neg_image = self.t(Image.fromarray(np.uint8(neg_image)))

        label_image = self.t2(Image.open(label_path).convert('RGB'))[2, :].unsqueeze(0)

        neg_image, pos_image, label_image = image_rotate_camel(neg_image, pos_image, label_image)

        return neg_image, pos_image, label_image, rate

    def __len__(self):
        return len(self.pos_path)


class data_load_val(Dataset):
    def __init__(self, pos_dir, neg_dir):
        super(data_load_val, self).__init__()
        self.t = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

        self.t2 = transforms.Compose([
            transforms.ToTensor(),
        ])
        self.RGB = True
        self.pos_path = np.array(pd.read_table(pos_dir, sep='\t', encoding='utf_8_sig', header=None)).tolist()
        self.neg_path = np.array(pd.read_table(neg_dir, sep='\t', encoding='utf_8_sig', header=None)).tolist()
        self.pos_path.pop(-1)
        self.neg_path.pop(-1)
        random.shuffle(self.pos_path)
        random.shuffle(self.neg_path)
        len_neg = len(self.neg_path)
        len_pos = len(self.pos_path)
        self.image = []

        for i in range(0, len_neg):
            self.image.append(self.neg_path[i])
        for i in range(0, len_pos):
            self.image.append(self.pos_path[i])

    def __getitem__(self, item):
        path = self.image[item]

        label_path = path[0].replace("pos_image", "pos_label").replace("neg_image", "neg_label")

        if self.RGB:
            image = self.t(Image.open(path[0]).convert('RGB'))
        else:
            image = Image.open(path[0]).convert('RGB')
            image = np.array(image)[:, :, ::-1]
            image = self.t(Image.fromarray(np.uint8(image)))

        label_image = self.t2(Image.open(label_path).convert('RGB'))[2, :].unsqueeze(0)

        return image, label_image

    def __len__(self):
        return len(self.image)


class data_load_inference(Dataset):
    def __init__(self, pos_dir):
        super(data_load_inference, self).__init__()
        self.t = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

        self.t2 = transforms.Compose([
            transforms.ToTensor(),
        ])
        self.RGB = False
        self.pos_path = np.array(pd.read_table(pos_dir, sep='\t', encoding='utf_8_sig', header=None)).tolist()

        len_pos = len(self.pos_path)
        self.image = []

        for i in range(0, len_pos):
            self.image.append(self.pos_path[i])

    def __getitem__(self, item):
        path = self.image[item]
        name = self.image[item][0].split('/')[-1].split('.')[0]

        if self.RGB:
            image = self.t(Image.open(path[0]).convert('RGB'))
        else:
            image = Image.open(path[0]).convert('RGB')
            image = np.array(image)[:, :, ::-1]
            image = self.t(Image.fromarray(np.uint8(image)))

        return image, name

    def __len__(self):
        return len(self.image)


class data_load_rate_single_image(Dataset):
    def __init__(self, pos_dir, neg_dir):
        super(data_load_rate_single_image, self).__init__()
        self.t = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

        self.t2 = transforms.Compose([
            transforms.ToTensor(),
        ])

        self.pos_path = np.array(pd.read_table(pos_dir, sep='\t', encoding='utf_8_sig', header=None)).tolist()
        self.neg_path = np.array(pd.read_table(neg_dir, sep='\t', encoding='utf_8_sig', header=None)).tolist()
        self.pos_path.pop(-1)
        self.neg_path.pop(-1)
        len_neg = len(self.neg_path)
        len_pos = len(self.pos_path)
        if len_neg > len_pos:
            for i in range((len_neg - len_pos) * 2):
                self.pos_path.append(self.pos_path[np.random.randint(low=0, high=len_pos)])
        elif len_neg < len_pos:
            for i in range(len_pos - len_neg):
                self.neg_path.append(self.neg_path[np.random.randint(low=0, high=len_neg)])

        for i in range(0, len_neg):
            self.neg_path[i] = [str(self.neg_path[i][0]) + ',-1.0']
            self.pos_path.append(self.neg_path[i])

        random.shuffle(self.pos_path)

        del self.neg_path

    def __getitem__(self, item):
        pos_path = self.pos_path[item][0].split(',')
        label_path = pos_path[0].replace("pos_image", "pos_label").replace("neg_image", "neg_label")
        rate = torch.tensor([float(pos_path[1])], dtype=torch.float64)

        if random.random() >= 0.8:
            pos_image = self.t(A_transformer(Image.open(pos_path[0]).convert('RGB')))
        else:
            if random.random() >= 0.5:
                pos_image = self.t(Image.open(pos_path[0]).convert('RGB'))
            else:
                pos_image = Image.open(pos_path[0]).convert('RGB')
                pos_image = np.array(pos_image)[:, :, ::-1]
                pos_image = self.t(Image.fromarray(np.uint8(pos_image)))

        label_image = self.t2(Image.open(label_path).convert('RGB'))[2, :].unsqueeze(0)

        return pos_image, label_image, rate

    def __len__(self):
        return len(self.pos_path)