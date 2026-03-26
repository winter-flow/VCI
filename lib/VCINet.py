import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.pvtv2 import pvt_v2_b2
import math

class VariationalReflectancePrior(nn.Module):
    """
    Variational Causal Intervention Module.
    Models the continuous environmental space via N latent Gaussian strata.
    """
    def __init__(self, dim, num_strata=16, tau=0.1, momentum=0.99):
        super().__init__()
        self.dim = dim
        self.N = num_strata
        self.tau = tau
        self.gamma = momentum
        
        # Dictionary Parameters: mu (mean), v2 (uncentered 2nd moment), sigma2 (variance)
        self.register_buffer('mu', torch.randn(num_strata, dim))
        self.register_buffer('v2', torch.ones(num_strata, dim))
        self.register_buffer('sigma2', torch.ones(num_strata, dim))
        
        # [Eq. 8] Linear projections for gated residual fusion
        self.gate_conv = nn.Sequential(nn.Conv2d(dim * 2, dim, 1), nn.Sigmoid())
        self.ref_proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x, is_intervention=True):
        if not is_intervention:
            return x
            
        B, C, H, W = x.shape
        f_cur = x.permute(0, 2, 3, 1).reshape(-1, C)
        
        # Step A: Nonlinear Interventional Kernel Estimator (NIKE)
        safe_sigma = torch.clamp(self.sigma2, min=1e-4)
        diff = f_cur.unsqueeze(1) - self.mu.unsqueeze(0)
        
        # [Eq. 6] Scaled information-theoretic proximity kernel
        dist = torch.sum((diff**2) / safe_sigma.unsqueeze(0), dim=-1) / math.sqrt(C)
        log_det = torch.sum(torch.log(safe_sigma), dim=-1)
        logits = -0.5 / self.tau * (dist + log_det.unsqueeze(0))
        
        # [Eq. 7] Normalized posterior weights and content-invariant representation
        alpha = F.softmax(logits, dim=-1)
        r_cur = torch.matmul(alpha, self.mu)
        r_cur = r_cur.view(B, H, W, C).permute(0, 3, 1, 2)
        
        # [Eq. 8] Gated residual fusion mechanism
        gate = self.gate_conv(torch.cat([x, r_cur], dim=1))
        f_out = x + gate * self.ref_proj(r_cur)
        return f_out

    @torch.no_grad()
    def update_strata(self, h_batch):
        """
        Synchronous Dual Moment Tracking
        """
        for h in h_batch:
            if torch.isnan(h).any(): continue
            
            # Find the closest stratum (c*)
            dist = torch.norm(h.unsqueeze(0) - self.mu, p=2, dim=1)
            c_star = torch.argmin(dist)
            
            # [Eq. 9] Update canonical centers and uncentered 2nd moments via EMA
            self.mu[c_star] = self.gamma * self.mu[c_star] + (1 - self.gamma) * h
            self.v2[c_star] = self.gamma * self.v2[c_star] + (1 - self.gamma) * (h**2)
            
            # [Eq. 10] Analytically recover intra-stratum variance
            self.sigma2[c_star] = torch.clamp(self.v2[c_star] - self.mu[c_star]**2, min=1e-4)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
        
class ObjectAreaAmplifier(nn.Module):
    # Existing structure kept intact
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
    # Existing structure kept intact
    def __init__(self, cur_c, deep_c, focus_bg=True, kernel_size=7):
        super().__init__()
        self.focus_bg = focus_bg
        self.k = kernel_size
        self.up_deep = nn.Sequential(nn.Conv2d(deep_c, cur_c, 7, 1, 3), nn.BatchNorm2d(cur_c), nn.ReLU(inplace=True), nn.UpsamplingBilinear2d(scale_factor=2))
        self.attn_conv = nn.Conv2d(cur_c, cur_c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones(1))
        self.refine = nn.Sequential(ConvBNReLU(2 * cur_c, cur_c), ConvBNReLU(cur_c, cur_c), ConvBNReLU(cur_c, cur_c))
        self.out_map = nn.Conv2d(cur_c, 1, 7, 1, 3)

    def forward(self, cur_x, deep_x, deep_map):
        deep_x_up = self.up_deep(deep_x)
        map_up = F.interpolate(deep_map, scale_factor=2, mode='bilinear', align_corners=False).sigmoid()
        if self.focus_bg:
            dilated = F.max_pool2d(map_up, kernel_size=self.k, stride=1, padding=self.k//2)
            attn_feat = cur_x * (dilated - map_up)
        else:
            attn_feat = cur_x * map_up
        fn = self.attn_conv(attn_feat)
        ref_feat = self.refine(torch.cat([deep_x_up, self.beta * fn], dim=1))
        return ref_feat, self.out_map(ref_feat)

class VCINet(nn.Module):
    """
    Main Network using Variational Causal Intervention for Mirror Perception.
    """
    def __init__(self, pretrained_path='/data2/zhamf/data/pretrained_weights/pvt_v2_b2.pth'):
        super().__init__()
        self.backbone = pvt_v2_b2()
        if pretrained_path:
            self._load_pretrained(pretrained_path)
        dims = [64, 128, 320, 512]

        # Causal Intervention Module integration
        self.vci = VariationalReflectancePrior(dim=512, num_strata=16, tau=0.1, momentum=0.99)

        self.amps = nn.ModuleList([
            ObjectAreaAmplifier(dims[0], dims[1], dims[0]//2, 1, 2),
            ObjectAreaAmplifier(dims[1], dims[2], dims[1]//2, 1, 2),
            ObjectAreaAmplifier(dims[2], dims[3], dims[3]//8, 1, 2),
            ObjectAreaAmplifier(dims[0]//2, dims[3]//8, dims[0]//4, 2, 16)
        ])
        self.reduce = ConvBNReLU(dims[3], dims[3]//8)
        self.init_pred = nn.Conv2d(dims[3]//8, 1, 3, 1, 1)
        self.refiners = nn.ModuleList([
            FigureGroundRefiner(dims[3]//8, dims[3]//8, True),
            FigureGroundRefiner(dims[1]//2, dims[3]//8, True),
            FigureGroundRefiner(dims[0]//2, dims[1]//2, True),
            FigureGroundRefiner(dims[0]//4, dims[0]//2, False)
        ])
    
        self.feat_norm = nn.LayerNorm(512)

    def _load_pretrained(self, path):
        try:
            state = torch.load(path)
            valid_dict = {k: v for k, v in state.items() if k in self.backbone.state_dict()}
            self.backbone.load_state_dict(valid_dict, strict=False)
        except Exception:
            pass

    def forward(self, x, is_intervention=True):
        tgt_size = x.shape[2:]
        f = self.backbone(x)

        # Apply causal intervention on deep spatial features
        f_deep = f[3] 
        B, C, H, W = f_deep.shape
        f_normalized = f_deep.permute(0, 2, 3, 1).reshape(-1, C)
        f_normalized = self.feat_norm(f_normalized)
        f_normalized = f_normalized.view(B, H, W, C).permute(0, 3, 1, 2)
        
        # Execute VRP and NIKE
        f_vci = self.vci(f_normalized, is_intervention=is_intervention)
        f_vci = f_vci + f[3] 

        # Decode geometric predictions
        s2 = self.amps[0](f[0], f[1])
        s3 = self.amps[1](f[1], f[2])
        s4 = self.amps[2](f[2], f_vci) 
        s5 = self.reduce(f_vci)       
        s1 = self.amps[3](s2, s5)

        p4 = self.init_pred(s5)
        r3, p3 = self.refiners[0](s4, s5, p4)
        r2, p2 = self.refiners[1](s3, r3, p3)
        r1, p1 = self.refiners[2](s2, r2, p2)
        _,  p0 = self.refiners[3](s1, r1, p1)

        preds = tuple(F.interpolate(p, size=tgt_size, mode='bilinear', align_corners=True) for p in [p4, p3, p2, p1, p0])
        return preds, f_deep