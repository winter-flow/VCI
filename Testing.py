import os
import cv2
import torch
import argparse
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm

from lib.model import IDFNet
from utils.dataloader import My_test_dataset

import warnings
warnings.filterwarnings("ignore")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--testsize', type=int, default=384, help='testing size default 384')
    parser.add_argument('--pth_path', type=str, default='xx.pth', help='path to the pretrained weights')
    opt = parser.parse_args()

    data_path = 'xxxx'
    save_path = 'xxxx'
    os.makedirs(save_path, exist_ok=True)

    model = IDFNet().cuda()
    model.load_state_dict(torch.load(opt.pth_path))
    model.eval()

    image_root = os.path.join(data_path, 'Imgs')
    gt_root = os.path.join(data_path, 'GT')
    test_loader = My_test_dataset(image_root, gt_root, opt.testsize)

    print(f"Start testing on {test_loader.size} images...")
    
    with torch.no_grad(): 
        for _ in tqdm(range(test_loader.size), desc="Inferencing"):
            image, gt, name = test_loader.load_data()
            
            res, res1, *_ = model(image.cuda())
            res = F.interpolate(res + res1, size=gt.shape[-2:], mode='bilinear', align_corners=False)
            res = res.sigmoid().cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            cv2.imwrite(os.path.join(save_path, name), res * 255)

    print('Testing finished!!')