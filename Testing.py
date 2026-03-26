import os
import cv2
import torch
import argparse
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm

from lib.VCINet import VCINet  
from utils.dataloader import test_dataset 

import warnings
warnings.filterwarnings("ignore")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--testsize', type=int, default=384, help='testing size default 384')
    parser.add_argument('--pth_path', type=str, default='xx', help='path to the pretrained weights')
    opt = parser.parse_args()

    data_path = 'xxxx'
    save_path = 'xxxx'
    os.makedirs(save_path, exist_ok=True)

    # Instantiate the correct VCINet
    model = VCINet().cuda()
    model.load_state_dict(torch.load(opt.pth_path))
    model.eval()

    image_root = os.path.join(data_path, 'Imgs/')
    gt_root = os.path.join(data_path, 'GT/')
    
    # Using uniform test_dataset as in the training validation loop
    test_loader = test_dataset(image_root, gt_root, opt.testsize)

    print(f"Start testing on {test_loader.size} images...")
    
    with torch.no_grad(): 
        for _ in tqdm(range(test_loader.size), desc="Inferencing"):
            image, gt, name = test_loader.load_data()
            
            # Extract final resolution mask
            preds, _ = model(image.cuda())
            res = preds[-1]
            
            res = F.interpolate(res, size=gt.shape, mode='bilinear', align_corners=False)
            res = res.sigmoid().data.cpu().numpy().squeeze()
            
            # Normalize to 0-1 range
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            cv2.imwrite(os.path.join(save_path, name), res * 255)

    print('Testing finished!!')