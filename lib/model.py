import torch
import torch.nn as nn
import torch.nn.functional as F
from pvtv2 import pvt_v2_b2

class ConvBNReLU(nn.Sequential):
    """Standard Conv2d -> BatchNorm2d -> ReLU block"""
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

class ObjectAreaAmplifier(nn.Module):
    """Fuses features from adjacent levels to amplify target regions"""
    def __init__(self, cur_c, low_c, out_c, cur_scale=2, low_scale=1):
        super().__init__()
        self.scales = (cur_scale, low_scale)
        self.cur_conv = nn.Sequential(nn.Conv2d(cur_c, out_c, 3, 1, 1), nn.BatchNorm2d(out_c), nn.GELU())
        self.low_conv = nn.Sequential(nn.Conv2d(low_c, out_c, 3, 1, 1), nn.BatchNorm2d(out_c), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(2 * out_c, out_c, 3, 1, 1), nn.BatchNorm2d(out_c), nn.GELU())

    def forward(self, x_cur, x_low):
        x_cur = F.interpolate(self.cur_conv(x_cur), scale_factor=self.scales[0], mode='bicubic', align_corners=False)
        x_low = F.interpolate(self.low_conv(x_low), scale_factor=self.scales[1], mode='bicubic', align_corners=False)
        return self.fuse(torch.cat([x_cur, x_low], dim=1))

class FigureGroundRefiner(nn.Module):
    """Progressively refines segmentation maps from deep to shallow"""
    def __init__(self, cur_c, deep_c, focus_bg=True, kernel_size=7):
        super().__init__()
        self.focus_bg = focus_bg
        self.k = kernel_size
        
        self.up_deep = nn.Sequential(
            nn.Conv2d(deep_c, cur_c, 7, 1, 3), 
            nn.BatchNorm2d(cur_c), nn.ReLU(inplace=True), 
            nn.UpsamplingBilinear2d(scale_factor=2)
        )
        
        self.attn_conv = nn.Conv2d(cur_c, cur_c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones(1))
        
        self.refine = nn.Sequential(
            ConvBNReLU(2 * cur_c, cur_c),
            ConvBNReLU(cur_c, cur_c),
            ConvBNReLU(cur_c, cur_c)
        )
        self.out_map = nn.Conv2d(cur_c, 1, 7, 1, 3)

    def forward(self, cur_x, deep_x, deep_map):
        deep_x_up = self.up_deep(deep_x)
        map_up = F.interpolate(deep_map, scale_factor=2, mode='bilinear', align_corners=False).sigmoid()

        if self.focus_bg:
            # Use max_pool2d as an ultra-fast tensor alternative to cv2.dilate morph operation
            dilated = F.max_pool2d(map_up, kernel_size=self.k, stride=1, padding=self.k//2)
            attn_feat = cur_x * (dilated - map_up)
        else:
            attn_feat = cur_x * map_up

        fn = self.attn_conv(attn_feat)
        ref_feat = self.refine(torch.cat([deep_x_up, self.beta * fn], dim=1))
        
        return ref_feat, self.out_map(ref_feat)

class SARNet(nn.Module):
    def __init__(self, pretrained_path='/data2/zhamf/data/pretrained_weights/pvt_v2_b2.pth'):
        super().__init__()
        # 1. Backbone Init
        self.backbone = pvt_v2_b2()
        self._load_pretrained(pretrained_path)
        dims = [64, 128, 320, 512]

        # 2. Object Area Amplifiers (OAA)
        self.amps = nn.ModuleList([
            ObjectAreaAmplifier(dims[0], dims[1], dims[0]//2, 1, 2),
            ObjectAreaAmplifier(dims[1], dims[2], dims[1]//2, 1, 2),
            ObjectAreaAmplifier(dims[2], dims[3], dims[3]//8, 1, 2),
            ObjectAreaAmplifier(dims[0]//2, dims[3]//8, dims[0]//4, 2, 16)
        ])

        # 3. Deepest feature reduction & initial prediction
        self.reduce = ConvBNReLU(dims[3], dims[3]//8)
        self.init_pred = nn.Conv2d(dims[3]//8, 1, 3, 1, 1)

        # 4. Figure Ground Refiners (FGC)
        self.refiners = nn.ModuleList([
            FigureGroundRefiner(dims[3]//8, dims[3]//8, True),
            FigureGroundRefiner(dims[1]//2, dims[3]//8, True),
            FigureGroundRefiner(dims[0]//2, dims[1]//2, True),
            FigureGroundRefiner(dims[0]//4, dims[0]//2, False)
        ])

    def _load_pretrained(self, path):
        """Loads valid weights from pretrained model."""
        try:
            state = torch.load(path)
            valid_dict = {k: v for k, v in state.items() if k in self.backbone.state_dict()}
            self.backbone.load_state_dict(valid_dict, strict=False)
        except Exception as e:
            print(f"Failed to load pretrained weights: {e}")

    def forward(self, x):
        tgt_size = x.shape[2:]
        f = self.backbone(x)

        # Feature Amplification
        s2 = self.amps[0](f[0], f[1])
        s3 = self.amps[1](f[1], f[2])
        s4 = self.amps[2](f[2], f[3])
        s5 = self.reduce(f[3])
        s1 = self.amps[3](s2, s5)

        # Coarse-to-fine Refinement
        p4 = self.init_pred(s5)
        r3, p3 = self.refiners[0](s4, s5, p4)
        r2, p2 = self.refiners[1](s3, r3, p3)
        r1, p1 = self.refiners[2](s2, r2, p2)
        _,  p0 = self.refiners[3](s1, r1, p1)

        # Upsample all maps
        return tuple(F.interpolate(p, size=tgt_size, mode='bilinear', align_corners=True) 
                     for p in [p4, p3, p2, p1, p0])

if __name__ == '__main__':
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    
    net = SARNet().cuda()
    data = torch.randn(1, 3, 384, 384).cuda()
    
    preds = net(data)
    for i, p in enumerate(preds):
        print(f'Prediction {4-i} shape: {p.shape}')