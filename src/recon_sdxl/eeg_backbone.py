import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import ClipLoss, mixco_data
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

class ConstrainedCrossAttention(nn.Module):
    def __init__(self, feature_dim=1280, hidden_dim=1280, num_heads=4):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        # self.num_heads = num_heads
        # self.head_dim = hidden_dim // num_heads
        # self.scale = 1.0 / math.sqrt(self.head_dim)
        #
        # # Projections
        # self.q_proj = nn.Linear(feature_dim, hidden_dim)
        # self.k_proj = nn.Linear(feature_dim, hidden_dim)
        # self.v_proj = nn.Linear(feature_dim, feature_dim)  # 保持原始维度
        #
        # # 输出层
        # self.out_proj = nn.LayerNorm(feature_dim)

        self.top_n = 15

    def forward(self, features, ref_feat, mask=None):
        """
        前向传播

        参数:
            features: [B, N, D] 特征序列
            ref_feat: [B, D] 参考特征
            mask: 可选掩码 (未使用)

        返回:
            output: [B, output_dim] 聚合后的特征
            indices: [B, top_n] 选择的特征索引
        """
        B, N, D = features.shape

        # 计算每个特征与参考特征的MSE
        # 扩展ref_feat以匹配features的形状 [B, N, D]
        ref_expanded = ref_feat.unsqueeze(1).expand_as(features)

        # 计算MSE [B, N]
        mse = F.mse_loss(features, ref_expanded, reduction='none').mean(dim=-1)

        # 选择MSE最低的top_n个特征
        # 获取最小的top_n个MSE值和对应的索引 [B, top_n]
        top_mse, top_indices = torch.topk(mse, k=self.top_n, dim=1, largest=False)

        # 收集选择的特征 [B, top_n, D]
        selected_features = torch.gather(
            features,
            dim=1,
            index=top_indices.unsqueeze(-1).expand(-1, -1, D)
        )

        # 对选择的特征进行平均 [B, D]
        output = selected_features.mean(dim=1)

        # 输出投影
        # output = self.out_proj(avg_features)

        return output, top_indices


class ResidualAdd(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return x + self.f(x)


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


class Ours_remake_cos(nn.Module):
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
            # 对img_z做噪声与mask增强
            img_z = self.add_noise(img_z)
            img_z = self.random_mask(img_z)
            # mixco增强（保持你的流程不变）
            x_re_mixco, _, img_z_mixco = mixco_data_tri(x_re, x_re, img_z)

            # post-mean策略（保持不变）
            x_re = x_re.mean(dim=1)
            x_re_mixco = x_re_mixco.mean(dim=1)

            # 编码 + 噪声/掩码（保持不变）
            x_re = self.model(x_re)
            x_re = self.add_noise(x_re)
            x_re = self.random_mask(x_re)
            x_re_mixco = self.model(x_re_mixco)
            x_re_mixco = self.add_noise(x_re_mixco)
            x_re_mixco = self.random_mask(x_re_mixco)

            # 使用新的损失方案：cosine + norm 组合（替换原ClipLoss）
            loss_clip, logit_per_eeg = self.cos_norm_loss(x_re, img_z, logit_scale)
            loss_clip_mixco, _ = self.cos_norm_loss(x_re_mixco, img_z_mixco, logit_scale)

            # 保留逐元素MSE作为正则与监控指标（保持不变）
            loss_reg = self.loss_func_reg(x_re, img_z)
            loss_reg_mixco = self.loss_func_reg(x_re_mixco, img_z_mixco)
            mse = loss_reg.item()

            # mixco加权（保持不变）
            loss_clip = loss_clip * (1 - self.mixco_scaling) + loss_clip_mixco * self.mixco_scaling
            loss_reg = loss_reg * (1 - self.mixco_scaling) + loss_reg_mixco * self.mixco_scaling

            # 总损失：clip_scaling控制cos+norm组合的权重，reg_scaling控制MSE权重（保持接口不变）
            total_loss = loss_clip * self.clip_scaling + loss_reg * self.reg_scaling

            return x_re, img_z, total_loss, logit_per_eeg, mse

        else:
            x_re = x_re.reshape(B, n, self.input_dim)
            x_re = x_re.mean(dim=1)
            x_re = self.model(x_re)

            # 推理阶段同样用cos+norm组合（保持你的接口）
            loss, logit_per_eeg = self.cos_norm_loss(x_re, img_z, logit_scale)
            loss_reg = self.loss_func_reg(x_re, img_z)
            mse = loss_reg.item()

            total_loss = loss * self.clip_scaling + loss_reg * self.reg_scaling

            return x_re, img_z, total_loss, logit_per_eeg, mse

    def cos_norm_loss(self, eeg_emb, img_emb, logit_scale):
        # 归一化后计算逐样本cosine
        eeg_norm = F.normalize(eeg_emb, dim=-1)
        img_norm = F.normalize(img_emb, dim=-1)
        cos_sim = F.cosine_similarity(eeg_norm, img_norm, dim=-1)                   # [B]
        loss_cos = 1.0 - cos_sim.mean()

        # 范数约束：保证embedding长度分布更接近
        loss_norm = F.mse_loss(eeg_emb.norm(dim=-1), img_emb.norm(dim=-1))

        # 组合成“clip风格”的主损失（方向+尺度）
        loss_clip = loss_cos + self.norm_scaling_internal * loss_norm

        # 为了兼容原接口返回logit_per_eeg：用成对cosine logits（非对比矩阵，仅逐样本）
        # 若你需要全对比矩阵，可改为两两相似度矩阵（B×B）
        logit_per_eeg = logit_scale * cos_sim  # [B]

        return loss_clip, logit_per_eeg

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
    model = EEGProjectLayer(512, 63, (0, 250))
    x = torch.randn((1024, 4, 63, 250))
    x2 = torch.randn((1024, 4, 17, 250))
    y = torch.randn((1024, 512))
    output = model(x, x2, y)
    print(output[0].shape)
