import numpy as np
import torch
import torch.nn as nn

from models.ATMS import ATMS as ATMLayer
from utils import ClipLoss

def mixco_data_tri(eeg, eeg2, img_z, alpha=1.0):
    """
    为EEG数据和对应的图像embedding执行MixUp数据增强

    参数:
        eeg: EEG数据张量，形状为(B, n, c, d)
            B - batch大小
            n - 数据重复次数
            c - 通道数
            d - 时间点/数据长度

        img_z: 图像embedding张量，形状为(B, L)
            L - embedding维度

        labels: 标签张量，形状为(B, num_classes)或(B,)
        alpha: Beta分布的参数，控制混合强度

    返回:
        mixed_eeg: 混合后的EEG数据，形状同输入eeg
        mixed_img_z: 混合后的图像embedding，形状同输入img_z
        mixed_labels: 混合后的标签
        lam: 混合比例系数
    """
    # 1. 生成混合比例系数
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0

    # 2. 创建随机索引排列
    batch_size = eeg.size(0)
    indices = torch.randperm(batch_size).to(eeg.device)

    # 3. 混合EEG数据 - 保持重复结构不变
    mixed_eeg = lam * eeg + (1 - lam) * eeg[indices]
    mixed_eeg2 = lam * eeg2 + (1 - lam) * eeg2[indices]

    # 4. 混合图像embedding
    mixed_img_z = lam * img_z + (1 - lam) * img_z[indices]


    return mixed_eeg, mixed_eeg2, mixed_img_z

class ResidualAdd(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return x + self.f(x)


class EEGProject(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.3):
        super(EEGProject, self).__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim

        self.model = nn.Sequential(nn.Linear(self.input_dim, proj_dim),
                                   ResidualAdd(nn.Sequential(
                                       nn.GELU(),
                                       nn.Linear(proj_dim, proj_dim),
                                       nn.Dropout(drop_proj),
                                   )),
                                   nn.LayerNorm(proj_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        x = self.model(x)
        return x


class DualCrossModalFusion(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        """
        双向跨模态融合模块：
        - recall_guided: 回忆态在视觉的引导下增强
        - visual_guided: 视觉态在回忆的引导下增强
        """
        super().__init__()
        self.cross_attn_recall_guided = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead[0],
            dropout=dropout,
            batch_first=True
        )
        self.cross_attn_visual_guided = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead[1],
            dropout=dropout,
            batch_first=True
        )

        self.norm_recall = nn.LayerNorm(d_model)
        self.norm_visual = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, recall, visual):
        """
        recall: (B, n, d) 回忆态 EEG
        visual: (B, n, d) 视觉态 EEG
        返回:
            recall_guided: 在视觉引导下的回忆态
            visual_guided: 在回忆引导下的视觉态
        """
        # recall 在 visual 引导下增强
        attn_recall, _ = self.cross_attn_recall_guided(
            query=recall,
            key=visual,
            value=visual
        )
        recall_guided = self.norm_recall(recall + self.dropout(attn_recall))

        # visual 在 recall 引导下增强
        attn_visual, _ = self.cross_attn_visual_guided(
            query=visual,
            key=recall,
            value=recall
        )
        visual_guided = self.norm_visual(visual + self.dropout(attn_visual))

        return recall_guided, visual_guided


class Ours_bn(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.7, nhead=[1,1]):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps
        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim

        # 回忆态编码器
        self.encoder_recall = nn.Sequential(
            nn.Linear(self.input_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.BatchNorm1d(proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.BatchNorm1d(proj_dim),
        )

        # 视觉态编码器
        self.encoder_visual = nn.Sequential(
            nn.Linear(17 * (250-25), proj_dim),
            ResidualAdd(nn.Sequential(
                nn.BatchNorm1d(proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(0.3),
            )),
            nn.BatchNorm1d(proj_dim),
        )

        self._init_weights()

        # 跨模态融合
        self.adapter = DualCrossModalFusion(d_model=proj_dim, nhead=nhead)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

    def forward(self, x_recall, x_visual, img_z):
        B, n, c, d = x_recall.shape
        x_recall = x_recall.view(B * n, self.input_dim)
        x_visual = x_visual.view(B * n, 17 * (250-25))

        x_recall = self.encoder_recall(x_recall)
        x_visual = self.encoder_visual(x_visual)

        x_recall = x_recall.view(B, n, self.z_dim)
        x_visual = x_visual.view(B, n, self.z_dim)

        # 跨模态引导
        recall_guided, visual_guided = self.adapter(x_recall, x_visual)

        # 保持输出接口不变
        return x_recall, x_visual, recall_guided, visual_guided

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class Ours_remake(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.7):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps
        self.reg_scaling = 10
        self.var_scaling = 0.0
        self.mixco_scaling = 0.5
        self.clip_scaling = 0.0

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        print(self.input_dim)
        proj_dim = z_dim
        self.proj_dim = z_dim

        self.model = nn.Sequential(nn.BatchNorm1d(self.input_dim),
                                   nn.Linear(self.input_dim, proj_dim),
                                   ResidualAdd(nn.Sequential(
                                       nn.BatchNorm1d(proj_dim),
                                       nn.GELU(),
                                       nn.Linear(proj_dim, proj_dim),
                                       nn.Dropout(drop_proj),
                                   )),
                                   nn.BatchNorm1d(self.proj_dim),
                                   )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.logit_scale_mixco = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

        self._init_weights()

        self.loss_func = ClipLoss()
        self.loss_func_reg = nn.MSELoss()

    def forward(self, x_re, img_z=None):
        B, n, c, d = x_re.shape
        x_re = x_re.reshape(B, n, self.input_dim)
        logit_scale = self.softplus(self.logit_scale)

        if self.training:
            img_z = self.add_noise(img_z)
            img_z = self.random_mask(img_z)
            x_re_mixco, _, img_z_mixco = mixco_data_tri(x_re, x_re, img_z)

            x_re = x_re.mean(dim=1)
            x_re_mixco = x_re_mixco.mean(dim=1)

            x_re = self.model(x_re)
            x_re = self.add_noise(x_re)
            x_re = self.random_mask(x_re)
            x_re_mixco = self.model(x_re_mixco)
            x_re_mixco = self.add_noise(x_re_mixco)
            x_re_mixco = self.random_mask(x_re_mixco)

            loss_clip, logit_per_eeg = self.loss_func(x_re, img_z, logit_scale)
            loss_clip_mixco, _ = self.loss_func(x_re_mixco, img_z_mixco, logit_scale)
            loss_reg = self.loss_func_reg(x_re, img_z)
            loss_reg_mixco = self.loss_func_reg(x_re_mixco, img_z_mixco)
            mse = loss_reg.item()

            loss_clip = loss_clip * (1-self.mixco_scaling) + loss_clip_mixco * self.mixco_scaling
            loss_reg = loss_reg * (1-self.mixco_scaling) + loss_reg_mixco * self.mixco_scaling

            total_loss = loss_clip * self.clip_scaling + loss_reg * self.reg_scaling

            return x_re, img_z, total_loss, logit_per_eeg, mse

        else:
            x_re = x_re.reshape(B, n, self.input_dim)

            x_re = x_re.mean(dim=1)

            x_re = self.model(x_re)

            loss, logit_per_eeg = self.loss_func(x_re, img_z, logit_scale)
            loss_reg = self.loss_func_reg(x_re, img_z)
            mse = loss_reg.item()

            total_loss = loss * self.clip_scaling + loss_reg * self.reg_scaling

            return x_re, img_z, total_loss, logit_per_eeg, mse

    def _init_weights(self):
        """参数初始化 - 使用Kaiming/He初始化方法"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # print(m)
                # 使用Kaiming初始化（针对GELU激活函数）
                nn.init.kaiming_normal_(m.weight,
                                        nonlinearity='relu')  # GELU在零点附近类似ReLU
                # 对于输出层使用更小的初始化范围
                if hasattr(m, 'is_output') and m.is_output:
                    nn.init.normal_(m.weight, mean=0.0, std=0.01)

                # 偏置项初始化为零
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif isinstance(m, nn.LayerNorm):
                # LayerNorm标准化初始化保持不变
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def add_noise(self, embeddings, noise_scale=0.1):
        noise = torch.randn_like(embeddings) * noise_scale
        noisy_emb = embeddings + noise
        return noisy_emb

    def random_mask(self, embeddings, mask_ratio=0.3):
        mask = torch.rand_like(embeddings) > mask_ratio  # 按比例生成布尔掩码
        masked_emb = embeddings * mask.float()  # 置零被掩码的位置
        return masked_emb



# LLaMA使用的RMSNorm实现
class LLaMARMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class Ours2(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.2):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim

        self.model = nn.Sequential(nn.Linear(self.input_dim, proj_dim),
                                   ResidualAdd(nn.Sequential(
                                       nn.GELU(),
                                       nn.Linear(proj_dim, proj_dim),
                                       nn.Dropout(drop_proj),
                                   )),
                                   nn.LayerNorm(proj_dim))

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

        # self._init_weight()


    def forward(self, x):
        B, n, c, d = x.shape
        x = x.view(x.shape[0], n, self.input_dim)
        x = self.model(x)
        return x

    def _init_weights(self):
        """参数初始化 - 使用Kaiming/He初始化方法"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # print(m)
                # 使用Kaiming初始化（针对GELU激活函数）
                nn.init.kaiming_normal_(m.weight,
                                        nonlinearity='relu')  # GELU在零点附近类似ReLU

                # 偏置项初始化为零
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class ATMS(ATMLayer):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)


class FlattenHead(nn.Sequential):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        return x


class BaseModel(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, embedding_dim=1440):
        super(BaseModel, self).__init__()

        self.backbone = None
        self.project = nn.Sequential(
            FlattenHead(),
            nn.Linear(embedding_dim, z_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(z_dim, z_dim),
                nn.Dropout(0.5))),
            nn.LayerNorm(z_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.backbone(x)
        x = self.project(x)
        return x


class Shallownet(BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (c_num, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.Dropout(0.5),
        )


class Deepnet(BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps, embedding_dim=1400)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 25, (1, 10), (1, 1)),
            nn.Conv2d(25, 25, (c_num, 1), (1, 1)),
            nn.BatchNorm2d(25),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),

            nn.Conv2d(25, 50, (1, 10), (1, 1)),
            nn.BatchNorm2d(50),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),

            nn.Conv2d(50, 100, (1, 10), (1, 1)),
            nn.BatchNorm2d(100),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),

            nn.Conv2d(100, 200, (1, 10), (1, 1)),
            nn.BatchNorm2d(200),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),
        )


class EEGnet(BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps, embedding_dim=1248)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 8, (1, 64), (1, 1)),
            nn.BatchNorm2d(8),
            nn.Conv2d(8, 16, (c_num, 1), (1, 1)),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),
            nn.Conv2d(16, 16, (1, 16), (1, 1)),
            nn.BatchNorm2d(16),
            nn.ELU(),
            # nn.AvgPool2d((1, 2), (1, 2)),
            nn.Dropout2d(0.5)
        )


class TSconv(BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (c_num, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )


if __name__ == '__main__':
    pass
    # model = ATMS(1,2,0.3)
