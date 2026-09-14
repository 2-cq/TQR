import os
from PIL import Image
import torch
import numpy as np
import torchvision.transforms as transforms
import clip

from src.helper_functions.helper_functions import CutoutPIL
from randaugment import RandAugment

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
try:
    BICUBIC = transforms.InterpolationMode.BICUBIC
except AttributeError:
    BICUBIC = Image.BICUBIC

class ImageListCaption(object):

    def __init__(self, root, list_file, caption_file, label_file, nb_classes, split, clip_model):
        with open(list_file, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]

        # ['1','2'] -> [1,2]
        def list_str2int(x: list):
            return [int(i) for i in x]

        # image path & label
        self.fns = []
        self.labels = [] # one-hot e.g. [0,0,1,0,0,0,1...]
        for line in lines:
            items = line.split()
            self.fns.append(items[0])
            label = list_str2int(items[1:])
            # one-hot
            label_vector = np.zeros((1, nb_classes), dtype=np.float32)
            label_vector[0, label] = 1.0
            self.labels.append(label_vector)
        self.labels = np.array(self.labels)
        self.fns = [os.path.join(root, fn) for fn in self.fns]

        # captions
        captions = []
        with open(caption_file, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
        for line in lines:
            captions.append(' '.join(line.split()[1:])[:75])
        self.captions_tokenized = torch.cat([clip.tokenize(c) for c in captions])
        dtype = clip_model.dtype
        with torch.no_grad():
            self.captions_embedding = clip_model.token_embedding(self.captions_tokenized).type(dtype)

        # label name
        with open(label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        self.categories = [{"id": int(line.strip().split(' ')[-1]), "name": line.strip().split(' ')[0]} for line in lines]

        self.split = split
        self.data_transforms = {
            'train': transforms.Compose([transforms.Resize((224,224), interpolation=BICUBIC),
                                        transforms.RandomHorizontalFlip(),
                                        transforms.ToTensor(),
                                        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
                                        ]),
            'test': transforms.Compose([
                                    transforms.Resize((224,224), interpolation=BICUBIC),
                                    transforms.ToTensor(),
                                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
                                    ])
            }

    def get_length(self):
        return len(self.fns)

    def get_sample(self, idx):
        img = Image.open(self.fns[idx])
        img = img.convert('RGB')
        img = self.data_transforms[self.split](img)
        target = self.labels[idx]
        caption = self.captions_tokenized[idx]
        caption_ = self.captions_embedding[idx]
        return img, target, caption, caption_

class ImageList(object):

    def __init__(self, root, list_file, label_file, nb_classes, split):
        with open(list_file, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]

        # ['1','2'] -> [1,2]
        def list_str2int(x: list):
            return [int(i) for i in x]

        # image path & label
        self.fns = []
        self.labels = [] # one-hot e.g. [0,0,1,0,0,0,1...]
        for line in lines:
            items = line.split()
            self.fns.append(items[0])
            label = list_str2int(items[1:])
            # one-hot
            label_vector = np.zeros((1, nb_classes), dtype=np.float32)
            label_vector[0, label] = 1.0
            self.labels.append(label_vector)
        self.labels = np.array(self.labels)
        self.fns = [os.path.join(root, fn) for fn in self.fns]

        # label name
        with open(label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        self.categories = [{"id": int(line.strip().split(' ')[-1]), "name": line.strip().split(' ')[0]} for line in lines]

        self.split = split
        self.data_transforms = {
            'train': transforms.Compose([transforms.Resize((448,448), interpolation=BICUBIC),
                                 CutoutPIL(cutout_factor=0.5),
                                 RandAugment(),
                                 transforms.ToTensor(),
                                 transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                                         ]),
            'test': transforms.Compose([
                                    transforms.Resize((448,448), interpolation=BICUBIC),
                                    transforms.ToTensor(),
                                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                                    ])
            }

    def get_length(self):
        return len(self.fns)

    def get_sample(self, idx):
        img = Image.open(self.fns[idx])
        img = img.convert('RGB')
        img = self.data_transforms[self.split](img)
        target = self.labels[idx]
        return img, target
