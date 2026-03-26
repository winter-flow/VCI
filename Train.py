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
from sklearn.cluster import KMeans
from py_sod_metrics import MAE, Emeasure, Fmeasure, Smeasure, WeightedFmeasure

from lib.VCINet import VCINet 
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
    # Existing structure loss function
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

def get_vci_loss(model, f_deep):
    """
    Computes Structural Regularizations defined in the paper.
    """
    # 1. Dictionary-level KL monitoring
    mu_dict = model.vci.mu
    sigma2_dict = torch.clamp(model.vci.sigma2, min=1e-4)
    kl_dict = 0.5 * torch.mean(sigma2_dict + mu_dict**2 - 1 - torch.log(sigma2_dict))

    # 2. [Eq. 11] KL Divergence penalty applied to the visual encoder
    # Computed using batch statistics to establish proper gradient flow
    h_batch = f_deep.mean(dim=(2, 3)) 
    mu_b = h_batch.mean(dim=0)
    var_b = h_batch.var(dim=0) + 1e-5
    kl_batch = 0.5 * torch.mean(var_b + mu_b**2 - 1 - torch.log(var_b))

    # 3. [Eq. 12] Soft orthogonality constraint for dictionary diversity
    norm_mu = F.normalize(mu_dict, p=2, dim=1)
    cos_sim = torch.mm(norm_mu, norm_mu.t())
    orth_loss = torch.norm(cos_sim - torch.eye(mu_dict.size(0)).cuda(), p='fro')**2

    # Aggregate KL (EMA Dict part is detached)
    total_kl = 0.5 * kl_dict.detach() + 0.5 * kl_batch 
    
    return total_kl, orth_loss

def val(model, epoch, save_path, writer, best_metric, best_epoch, opt):
    model.eval()
    pred_dir = os.path.join(save_path, 'preds')
    os.makedirs(pred_dir, exist_ok=True)
    
    test_loader = test_dataset(image_root=os.path.join(opt.test_path, 'Imgs/'),
                               gt_root=os.path.join(opt.test_path, 'GT/'),
                               testsize=opt.trainsize)

    with torch.no_grad():
        for _ in range(test_loader.size):
            image, gt, name = test_loader.load_data()
            image = image.cuda()
            gt = np.asarray(gt, np.float32)
            
            # Predict using VCINet and extract the finest resolution prediction
            preds, _ = model(image)
            res = preds[-1]
            
            res = F.interpolate(res, size=gt.shape, mode='bilinear', align_corners=False)
            res = res.sigmoid().data.cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            cv2.imwrite(os.path.join(pred_dir, name), res * 255)

    # Multi-metric evaluation logic
    mask_root = os.path.join(opt.test_path, 'GT')
    metrics = [Fmeasure(), WeightedFmeasure(), Smeasure(), Emeasure(), MAE()]
    
    # Evaluate predictions
    valid_masks = os.listdir(mask_root)
    for mask_name in tqdm(valid_masks, desc="Evaluating"):
        mask_path = os.path.join(mask_root, mask_name)
        pred_path = os.path.join(pred_dir, mask_name)
        
        if os.path.exists(pred_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            for m in metrics:
                m.step(pred=pred, gt=mask)

    FM, WFM, SM, EM, M = metrics
    sm = SM.get_results()["sm"]
    wfm = WFM.get_results()["wfm"]
    meanEm = EM.get_results()["em"]["curve"].mean()
    mae = M.get_results()["mae"]
    
    # Comprehensive metric for best epoch selection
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
    loss_record, seg_record, kl_record, orth_record = AvgMeter(), AvgMeter(), AvgMeter(), AvgMeter()
    total_step = len(train_loader)

    # Phase 1: Global Dictionary Initialization (Epoch 1)
    # Phase 2: Online Causal Intervention (Epoch >= 2)
    is_phase1 = (epoch == 1)
    context_vectors = []

    for i, (images, gts, edges) in enumerate(train_loader, start=1):
        images, gts = images.cuda(), gts.cuda()
        optimizer.zero_grad()
        
        # Forward pass through VCINet
        preds, f_deep = model(images, is_intervention=not is_phase1)
        
        # Empirical segmentation risk
        loss_seg = sum(structure_loss(p, gts) for p in preds)

        if is_phase1:
            loss = loss_seg
            context_vectors.append(f_deep.mean(dim=(2, 3)).detach().cpu())
            curr_kl, curr_orth = 0.0, 0.0
        else:
            # [Eq. 13] Unified objective function
            kl_val, orth_val = get_vci_loss(model, f_deep)
            
            lambda_kl = 0.1 
            lambda_orth = 0.1
            loss = loss_seg + lambda_kl * kl_val + lambda_orth * orth_val
            
            curr_kl, curr_orth = kl_val.item(), orth_val.item()

        loss.backward()
        clip_gradient(optimizer, opt.clip)
        optimizer.step()

        # Step B: Spatiotemporal Momentum Tracking
        if not is_phase1:
            h_batch = f_deep.mean(dim=(2, 3)).detach()
            model.vci.update_strata(h_batch)

        loss_record.update(loss.item(), opt.batchsize)
        seg_record.update(loss_seg.item(), opt.batchsize)
        kl_record.update(curr_kl, opt.batchsize)
        orth_record.update(curr_orth, opt.batchsize)

        if i % 20 == 0 or i == total_step:
            log_str = (f"{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], Step [{i:04d}/{total_step:04d}], "
                       f"Total: {loss_record.show():.4f}, Seg: {seg_record.show():.4f}, "
                       f"KL: {kl_record.show():.4f}, Orth: {orth_record.show():.4f}")
            print(log_str)
            logging.info(log_str)
            
    # Initialize Dictionary at the end of Epoch 1
    if is_phase1:
        print(">>> Phase 1 Complete: Initializing Global VPR Strata via K-Means...")
        all_h = torch.cat(context_vectors, dim=0).numpy()
        kmeans = KMeans(n_clusters=16, random_state=0).fit(all_h)
        model.vci.mu.data.copy_(torch.from_numpy(kmeans.cluster_centers_).cuda())
        # Initialize uncentered second moment
        model.vci.v2.data.copy_(model.vci.mu**2 + 1.0)

if __name__ == '__main__':
    set_seed(0)
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--optimizer', type=str, default='AdamW', choices=['AdamW', 'SGD'])
    parser.add_argument('--augmentation', action='store_true')
    parser.add_argument('--batchsize', type=int, default=20)
    parser.add_argument('--trainsize', type=int, default=384)
    parser.add_argument('--clip', type=float, default=0.5)
    parser.add_argument('--load', type=str, default=None)
    parser.add_argument('--train_path', type=str, default='/data2/zhamf/data/Mirror/MSD/Train/', help='path to train dataset')
    parser.add_argument('--test_path', type=str, default='/data2/zhamf/data/Mirror/MSD/Test/', help='path to testing dataset')
    parser.add_argument('--save_path', type=str, default='./results/my_model/')
    parser.add_argument('--epoch_save', type=int, default=1)
    opt = parser.parse_args()

    os.makedirs(opt.save_path, exist_ok=True)
    logging.basicConfig(filename=os.path.join(opt.save_path, 'log.log'),
                        format='[%(asctime)s-%(levelname)s]: %(message)s',
                        level=logging.INFO, filemode='a')

    # Initialize VCINet
    model = VCINet().cuda()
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
        
        # Training phase
        train(train_loader, model, optimizer, epoch, opt)
        
        # Validation and saving phase
        if epoch % opt.epoch_save == 0:
            best_metric, best_epoch = val(model, epoch, opt.save_path, writer, best_metric, best_epoch, opt)
            # You can also keep regular epoch checkpoints here if needed
            torch.save(model.state_dict(), os.path.join(opt.save_path, f'{epoch}_VCINet.pth'))