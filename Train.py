import os
import argparse
import random
import logging
import cv2
import torch
import numpy as np
import torch.nn.functional as F
from datetime import datetime
from tqdm import tqdm
from tensorboardX import SummaryWriter
from py_sod_metrics import MAE, Emeasure, Fmeasure, Smeasure, WeightedFmeasure

from lib.model import IDFNet
from utils.dataloader import get_loader, test_dataset
from utils.utils import clip_gradient, adjust_lr, AvgMeter

import warnings
warnings.filterwarnings("ignore")

def set_seed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()

def load_matched_state_dict(model, state_dict):
    curr_state_dict = model.state_dict()
    matched_dict = {k: v for k, v in state_dict.items() if k in curr_state_dict and curr_state_dict[k].shape == v.shape}
    curr_state_dict.update(matched_dict)
    model.load_state_dict(curr_state_dict)
    print(f'Loaded state_dict: {len(matched_dict)}/{len(curr_state_dict)} matched')

def val(model, epoch, save_path, writer, best_metric, best_epoch, opt):
    model.eval()
    pred_dir = os.path.join(save_path, 'preds')
    os.makedirs(pred_dir, exist_ok=True)
    
    test_loader = test_dataset(image_root=os.path.join(opt.test_path, 'Imgs'),
                               gt_root=os.path.join(opt.test_path, 'GT'),
                               testsize=opt.trainsize)

    with torch.no_grad():
        for _ in range(test_loader.size):
            image, gt, name = test_loader.load_data()
            image = image.cuda()
            
            res, res1, *_ = model(image)
            res = F.interpolate(res[-1] + res1, size=gt.shape[-2:], mode='bilinear', align_corners=False)
            res = res.sigmoid().data.cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            cv2.imwrite(os.path.join(pred_dir, name), res * 255)

    mask_root = os.path.join(opt.test_path, 'GT')
    metrics = [Fmeasure(), WeightedFmeasure(), Smeasure(), Emeasure(), MAE()]
    
    for mask_name in tqdm(os.listdir(mask_root), desc="Evaluating"):
        mask = cv2.imread(os.path.join(mask_root, mask_name), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(os.path.join(pred_dir, mask_name), cv2.IMREAD_GRAYSCALE)
        for m in metrics:
            m.step(pred=pred, gt=mask)

    FM, WFM, SM, EM, M = metrics
    sm, wfm, meanEm, mae = SM.get_results()["sm"], WFM.get_results()["wfm"], EM.get_results()["em"]["curve"].mean(), M.get_results()["mae"]
    
    metric_score = (sm + wfm + meanEm) / 3
    writer.add_scalar('metric', metric_score, global_step=epoch)
    
    if metric_score > best_metric:
        best_metric, best_epoch = metric_score, epoch
        torch.save(model.state_dict(), os.path.join(save_path, 'Net_epoch_best.pth'))
        
    log_info = f'Epoch: {epoch}, sm: {sm:.4f}, wFm: {wfm:.4f}, meanE: {meanEm:.4f}, mae: {mae:.4f}, bestmetric: {best_metric:.4f}, bestEpoch: {best_epoch}'
    print(log_info)
    logging.info(f'[Val Info]: {log_info}')
    
    return best_metric, best_epoch

def train(train_loader, model, optimizer, epoch, opt):
    model.train()
    loss_record = AvgMeter()
    total_step = len(train_loader)

    for i, (images, gts, edges) in enumerate(train_loader, start=1):
        images, gts = images.cuda(), gts.cuda()
        optimizer.zero_grad()
        
        preds = model(images)
        loss = sum(structure_loss(p, gts) for p in preds)

        loss.backward()
        clip_gradient(optimizer, opt.clip)
        optimizer.step()

        loss_record.update(loss.item(), opt.batchsize)

        if i % 20 == 0 or i == total_step:
            log_str = f"{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], Step [{i:04d}/{total_step:04d}], Loss: {loss_record.show():.4f}"
            print(log_str)
            logging.info(log_str)
            
    if epoch % opt.epoch_save == 0:
        torch.save(model.state_dict(), os.path.join(opt.save_path, f'{epoch}_IDFNet-PVT.pth'))

if __name__ == '__main__':
    set_seed(0)
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--optimizer', type=str, default='AdamW', choices=['AdamW', 'SGD'])
    parser.add_argument('--augmentation', action='store_true')
    parser.add_argument('--batchsize', type=int, default=40)
    parser.add_argument('--trainsize', type=int, default=384)
    parser.add_argument('--clip', type=float, default=0.5)
    parser.add_argument('--load', type=str, default=None)
    parser.add_argument('--train_path', type=str, default='xxxx')
    parser.add_argument('--test_path', type=str, default='xxxx')
    parser.add_argument('--save_path', type=str, default='./results/my_model/')
    parser.add_argument('--epoch_save', type=int, default=1)
    opt = parser.parse_args()

    os.makedirs(opt.save_path, exist_ok=True)
    logging.basicConfig(filename=os.path.join(opt.save_path, 'log.log'),
                        format='[%(asctime)s-%(levelname)s]: %(message)s',
                        level=logging.INFO, filemode='a')

    model = IDFNet().cuda()
    if opt.load:
        print(f'Loading model from {opt.load}')
        load_matched_state_dict(model, torch.load(opt.load))

    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), opt.lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(model.parameters(), opt.lr, weight_decay=1e-4, momentum=0.9)

    train_loader = get_loader(f'{opt.train_path}/Imgs/', f'{opt.train_path}/GT/', f'{opt.train_path}/Edge/', 
                              batchsize=opt.batchsize, trainsize=opt.trainsize, augmentation=opt.augmentation)

    writer = SummaryWriter(os.path.join(opt.save_path, 'summary'))
    print("#" * 20, "Start Training", "#" * 20)
    
    best_metric, best_epoch = 0.0, 0
    
    for epoch in range(1, opt.epoch + 1):
        adjust_lr(optimizer, opt.lr, epoch, decay_rate=0.1, decay_epoch=200)
        train(train_loader, model, optimizer, epoch, opt)
        
        if epoch % opt.epoch_save == 0:
            best_metric, best_epoch = val(model, epoch, opt.save_path, writer, best_metric, best_epoch, opt)