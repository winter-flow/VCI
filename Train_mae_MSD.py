import os
import argparse
import random
import logging
from datetime import datetime
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from lib.model import IDFNet
from utils.dataloader import get_loader, test_dataset
from utils.utils import clip_gradient, adjust_lr, AvgMeter

import warnings
warnings.filterwarnings("ignore")

seed = 0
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

def val(model, epoch, save_path, writer, best_mae, best_epoch, opt):
    model.eval()
    res_path = os.path.join(save_path, 'results')
    os.makedirs(res_path, exist_ok=True)
    
    mae_sum = 0
    test_loader = test_dataset(image_root=os.path.join(opt.test_path, 'Imgs/'),
                               gt_root=os.path.join(opt.test_path, 'GT/'),
                               testsize=opt.trainsize)

    with torch.no_grad():
        for i in range(test_loader.size):
            image, gt, name = test_loader.load_data()
            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            
            res, res1, _, _, _ = model(image.cuda())
            res = F.interpolate(res[-1] + res1, size=gt.shape, mode='bilinear', align_corners=False)
            res = res.sigmoid().data.cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)

            cv2.imwrite(os.path.join(res_path, name), res * 255)
            mae_sum += np.sum(np.abs(res - gt)) / (gt.shape[0] * gt.shape[1])

    mae = mae_sum / test_loader.size
    writer.add_scalar('MAE', mae, global_step=epoch)
    
    if epoch == 1 or mae < best_mae:
        best_mae, best_epoch = mae, epoch
        torch.save(model.state_dict(), os.path.join(save_path, 'Net_epoch_best.pth'))
        print(f'Save state_dict successfully! Best epoch: {epoch}.')
        
    print(f'Epoch: {epoch}, MAE: {mae:.4f}, bestMAE: {best_mae:.4f}, bestEpoch: {best_epoch}.')
    logging.info(f'[Val Info]: Epoch:{epoch} MAE:{mae:.4f} bestEpoch:{best_epoch} bestMAE:{best_mae:.4f}')
    
    return best_mae, best_epoch

def train(train_loader, model, optimizer, epoch, opt):
    model.train()
    loss_record = AvgMeter()
    total_step = len(train_loader)

    for i, (images, gts, edges) in enumerate(train_loader, start=1):
        optimizer.zero_grad()
        
        images, gts = images.cuda(), gts.cuda()
        
        preds = model(images)
        loss = sum(structure_loss(p, gts) for p in preds)

        loss.backward()
        clip_gradient(optimizer, opt.clip)
        optimizer.step()

        loss_record.update(loss.item(), opt.batchsize)

        if i % 20 == 0 or i == total_step:
            log_str = f'{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], Step [{i:04d}/{total_step:04d}], Loss: {loss_record.show():.4f}'
            print(log_str)
            logging.info(log_str)
            
    if epoch % opt.epoch_save == 0:
        torch.save(model.state_dict(), os.path.join(opt.save_path, f'{epoch}_IDFNet-PVT.pth'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=200, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--optimizer', type=str, default='AdamW', choices=['AdamW', 'SGD'], help='optimizer')
    parser.add_argument('--augmentation', action='store_true', help='choose to do random flip rotation')
    parser.add_argument('--batchsize', type=int, default=40, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=384, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--load', type=str, default=None, help='train from checkpoints')
    parser.add_argument('--train_path', type=str, default='/data2/zhamf/data/Mirror/MSD/Train/', help='path to train dataset')
    parser.add_argument('--test_path', type=str, default='/data2/zhamf/data/Mirror/MSD/Test/', help='path to testing dataset')
    parser.add_argument('--save_path', type=str, default='./saved_models/my_model', help='path to save models')
    parser.add_argument('--epoch_save', type=int, default=1, help='every n epochs to save model')
    opt = parser.parse_args()

    os.makedirs(opt.save_path, exist_ok=True)

    logging.basicConfig(filename=os.path.join(opt.save_path, 'log.log'),
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')
    logging.info("Network-Train")

    model = IDFNet().cuda()
    if opt.load is not None:
        pretrained_dict = torch.load(opt.load)
        print(f'Successfully load model from {opt.load}')
        load_matched_state_dict(model, pretrained_dict)

    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), opt.lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(model.parameters(), opt.lr, weight_decay=1e-4, momentum=0.9)

    image_root = os.path.join(opt.train_path, 'Imgs/')
    gt_root = os.path.join(opt.train_path, 'GT/')
    edge_root = os.path.join(opt.train_path, 'Edge/')
    train_loader = get_loader(image_root, gt_root, edge_root, batchsize=opt.batchsize, 
                              trainsize=opt.trainsize, augmentation=opt.augmentation)

    writer = SummaryWriter(os.path.join(opt.save_path, 'summary'))

    print("#" * 20, "Start Training", "#" * 20)
    best_mae, best_epoch = 1.0, 0
    
    for epoch in range(1, opt.epoch + 1):
        adjust_lr(optimizer, opt.lr, epoch, decay_rate=0.1, decay_epoch=200)
        train(train_loader, model, optimizer, epoch, opt)
        
        if epoch % opt.epoch_save == 0:
            best_mae, best_epoch = val(model, epoch, opt.save_path, writer, best_mae, best_epoch, opt)