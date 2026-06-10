import torch.nn as nn
from einops.layers.torch import Rearrange
from torch import Tensor
import os
import logging
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch

import models.MoE
from models.ATMS import ATMS as ATMLayer
import torch.nn.functional as F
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
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.2):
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
                                   )),)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.mean(dim=1)
        x = x.view(x.shape[0], self.input_dim)
        x = self.model(x)
        return x


class Ours_bn(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.7):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim

        self.model = nn.Sequential(#nn.BatchNorm1d(self.input_dim),
                                   nn.Linear(self.input_dim, proj_dim),
                                   ResidualAdd(nn.Sequential(
                                       nn.BatchNorm1d(proj_dim),
                                       nn.GELU(),
                                       nn.Linear(proj_dim, proj_dim),
                                       nn.Dropout(drop_proj),
                                   )),
                                   nn.BatchNorm1d(proj_dim),
                                   )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()
        self._init_weights()

    def forward(self, x):
        B, n, c, d = x.shape
        x = x.view(B, n, self.input_dim).mean(dim=1)
        x = self.model(x)
        return x

    def _init_weights(self):
        """参数初始化 - 使用Kaiming/He初始化方法"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # 使用Kaiming初始化（针对GELU激活函数）
                nn.init.kaiming_normal_(m.weight,
                                        nonlinearity='relu')  # GELU在零点附近类似ReLU
                # 偏置项初始化为零
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

class Ours_bn_remake(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, subjects=None, seed=0, drop_proj=0.7):
        super().__init__()
        if subjects is None:
            subjects = ['sub-01']
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps
        self.reg_scaling = 10
        self.var_scaling = 0.0
        self.mixco_scaling = 0.0
        self.clip_scaling = 0.0

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        print(self.input_dim)
        proj_dim = z_dim
        self.proj_dim = z_dim

        # self.model_vi = VisualBackbone()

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
        logit_scale_mixco = self.softplus(self.logit_scale_mixco)

        if self.training:
            img_z = self.add_noise(img_z)
            img_z = self.random_mask(img_z)
            x_re_mixco, x_vi_mixco, img_z_mixco = mixco_data_tri(x_re, x_re, img_z)

            # x_re = x_re.reshape(B * n, self.input_dim)
            # x_re_mixco = x_re_mixco.reshape(B * n, self.input_dim)

            # with torch.no_grad():
            # self.model_vi.eval()
            # x_vi = self.model_vi(x_vi, img_z)[0]
            # x_vi_mixco = self.model_vi(x_vi_mixco, img_z_mixco)[0]

            x_re = x_re.mean(dim=1)
            x_re_mixco = x_re_mixco.mean(dim=1)

            x_re = self.model(x_re)
            x_re = self.add_noise(x_re)
            x_re = self.random_mask(x_re)
            x_re_mixco = self.model(x_re_mixco)
            x_re_mixco = self.add_noise(x_re_mixco)
            x_re_mixco = self.random_mask(x_re_mixco)

            # loss_n_clip = 0
            # loss_n_clip_mixco = 0
            # loss_n_reg = 0
            # loss_n_reg_mixco = 0

            # x_re = x_re.reshape(B, n, self.proj_dim)
            # x_re_mixco = x_re_mixco.reshape(B, n, self.proj_dim)

            # for i in range(n):
            #     loss_n_clip += self.loss_func(x_re[:, i, :], img_z, logit_scale_mixco)[0]
            #     loss_n_clip_mixco += self.loss_func(x_re_mixco[:, i, :], img_z_mixco, logit_scale_mixco)[0]
            #     loss_n_reg += self.loss_func_reg(x_re[:, i, :], img_z)
            #     loss_n_reg_mixco += self.loss_func_reg(x_re_mixco[:, i, :], img_z_mixco)
            #
            # loss_n_clip /= n
            # loss_n_clip_mixco /= n
            # loss_n_reg /= n
            # loss_n_reg_mixco /= n

            # x_re = x_re.mean(dim=1)
            # x_re_mixco = x_re_mixco.mean(dim=1)

            # x_re, _ = self.attn(x_re, x_vi.unsqueeze(1), None)
            # x_re_mixco, _ = self.attn(x_re_mixco, x_vi_mixco.unsqueeze(1), None)

            loss_clip, logit_per_eeg = self.loss_func(x_re, img_z, logit_scale)
            loss_clip_mixco, _ = self.loss_func(x_re_mixco, img_z_mixco, logit_scale)
            loss_reg = self.loss_func_reg(x_re, img_z)
            loss_reg_mixco = self.loss_func_reg(x_re_mixco, img_z_mixco)
            mse = loss_reg.item()

            # loss_clip = (loss_n_clip + loss_clip)/2
            # loss_clip_mixco = (loss_n_clip_mixco + loss_clip_mixco)/2
            # loss_reg = (loss_n_reg + loss_reg) / 2
            # loss_reg_mixco = (loss_n_reg_mixco + loss_reg_mixco) / 2

            loss_clip = loss_clip * (1 - self.mixco_scaling) + loss_clip_mixco * self.mixco_scaling
            loss_reg = loss_reg * (1 - self.mixco_scaling) + loss_reg_mixco * self.mixco_scaling

            total_loss = loss_clip * self.clip_scaling + loss_reg * self.reg_scaling

            return x_re, img_z, total_loss, logit_per_eeg, mse

        else:
            x_re = x_re.reshape(B, n, self.input_dim)

            x_re = x_re.mean(dim=1)

            x_re = self.model(x_re)
            # x_re = x_re.reshape(B , n, self.proj_dim)

            # with torch.no_grad():
            #     self.model_vi.eval()
            #     x_vi = self.model_vi(x_vi, img_z)[0]

            # loss_n = 0
            # loss_n_reg = 0
            # for i in range(n):
            #     loss_n += self.loss_func(x_re[:, i, :], img_z, logit_scale_mixco)[0]
            #     loss_n_reg += self.loss_func_reg(x_re[:, i, :], img_z)
            # loss_n /= n
            # loss_n_reg /= n

            # x_re, _ = self.attn(x_re, x_vi, None)
            # x_re = x_re.mean(dim=1)
            loss, logit_per_eeg = self.loss_func(x_re, img_z, logit_scale)
            loss_reg = self.loss_func_reg(x_re, img_z)
            mse = loss_reg.item()

            # loss = loss_n * 0.5 + loss * 0.5
            # loss_reg = loss_n_reg * 0.5 + loss_reg * 0.5

            total_loss = loss * self.clip_scaling + loss_reg * self.reg_scaling

            return x_re, img_z, total_loss, logit_per_eeg, mse

    def _freeze_model_vi(self):
        """
        完全冻结 model_vi 模块及其所有子模块
        """
        # 设置整个模块为评估模式
        # self.model_vi.eval()

        # 递归冻结所有参数
        for param in self.model_vi.parameters():
            param.requires_grad = False

        # 确保所有子模块也被冻结
        for module in self.model_vi.modules():
            # 设置模块为评估模式
            # module.eval()
            # 特殊处理：冻结批归一化层的运行统计量
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                module.track_running_stats = False

        # 打印冻结状态信息
        frozen_params = sum(p.numel() for p in self.model_vi.parameters() if not p.requires_grad)
        total_params = sum(p.numel() for p in self.model_vi.parameters())
        print(f"Froze model_vi: {frozen_params}/{total_params} parameters frozen")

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


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# -------- Attention Pooling --------
class AttentionPooling(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        """
        x: [B, n, D]  B=batch, n=段数, D=特征维度
        """
        weights = self.attn(x)              # [B, n, 1]
        weights = F.softmax(weights, dim=1) # 归一化
        pooled = (weights * x).sum(dim=1)   # [B, D]
        return pooled, weights


# -------- 主模型 --------
class Ours_bn_813(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.7):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps
        self.reg_scaling = 10
        self.var_scaling = 0.0
        self.mixco_scaling = 0.5
        self.clip_scaling = 0.0
        use_attn_pool = False

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim
        self.proj_dim = z_dim

        self.model = nn.Sequential(
            nn.BatchNorm1d(self.input_dim),
            nn.Linear(self.input_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.BatchNorm1d(proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.BatchNorm1d(self.proj_dim),
        )

        # 参数控制是否启用 attention pooling
        self.use_attn_pool = use_attn_pool
        if self.use_attn_pool:
            self.attn_pool = AttentionPooling(self.input_dim, hidden_dim=128)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.logit_scale_mixco = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

        self._init_weights()

        self.loss_func = ClipLoss()
        self.loss_func_reg = nn.MSELoss()

    def forward(self, x_re, img_z=None):
        B, n, c, d = x_re.shape
        x_re = x_re.reshape(B, n, self.input_dim)

        # 根据参数选择 mean 或 attention pooling
        if self.use_attn_pool:
            x_re, weights = self.attn_pool(x_re)  # [B, input_dim]
        else:
            x_re = x_re.mean(dim=1)               # [B, input_dim]
            weights = None

        logit_scale = self.softplus(self.logit_scale)

        if self.training:
            img_z = self.add_noise(img_z)
            img_z = self.random_mask(img_z)

            x_re = self.model(x_re)
            x_re = self.add_noise(x_re)
            x_re = self.random_mask(x_re)

            loss_clip, logit_per_eeg = self.loss_func(x_re, img_z, logit_scale)
            loss_reg = self.loss_func_reg(x_re, img_z)
            mse = loss_reg.item()

            total_loss = loss_clip * self.clip_scaling + loss_reg * self.reg_scaling

            return x_re, img_z, total_loss, logit_per_eeg, mse

        else:
            x_re = self.model(x_re)

            loss, logit_per_eeg = self.loss_func(x_re, img_z, logit_scale)
            loss_reg = self.loss_func_reg(x_re, img_z)
            mse = loss_reg.item()

            total_loss = loss * self.clip_scaling + loss_reg * self.reg_scaling

            return x_re, img_z, total_loss, logit_per_eeg, mse

    def _init_weights(self):
        for m in self.model.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def add_noise(self, embeddings, noise_scale=0.1):
        noise = torch.randn_like(embeddings) * noise_scale
        return embeddings + noise

    def random_mask(self, embeddings, mask_ratio=0.3):
        mask = torch.rand_like(embeddings) > mask_ratio
        return embeddings * mask.float()

class Ours_bn_813_3(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.7):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps
        self.reg_scaling = 10
        self.var_scaling = 0.0
        self.mixco_scaling = 0.5
        self.clip_scaling = 0.0
        use_attn_pool = False

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim
        self.proj_dim = z_dim

        self.model = nn.Sequential(
            nn.BatchNorm1d(self.input_dim),
            nn.Linear(self.input_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.BatchNorm1d(proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.BatchNorm1d(self.proj_dim),
        )
        #
        # # 参数控制是否启用 attention pooling
        # self.use_attn_pool = use_attn_pool
        # if self.use_attn_pool:
        #     self.attn_pool = AttentionPooling(self.input_dim, hidden_dim=128)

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
        logit_scale_mixco = self.softplus(self.logit_scale_mixco)

        if self.training:
            img_z = self.add_noise(img_z)
            img_z = self.random_mask(img_z)
            x_re_mixco, x_vi_mixco, img_z_mixco = mixco_data_tri(x_re, x_re, img_z)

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

            loss_clip = loss_clip * (1 - self.mixco_scaling) + loss_clip_mixco * self.mixco_scaling
            loss_reg = loss_reg * (1 - self.mixco_scaling) + loss_reg_mixco * self.mixco_scaling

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

class Ours_ln(nn.Module):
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
                                   nn.LayerNorm(proj_dim),
                                   )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()
        self._init_weights()

    def forward(self, x):
        B, n, c, d = x.shape
        x = x.view(x.shape[0], n, self.input_dim)
        x = self.model(x)
        x = x.mean(dim=1)
        return x

    def _init_weights(self):
        """参数初始化 - 使用Kaiming/He初始化方法"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # 使用Kaiming初始化（针对GELU激活函数）
                nn.init.kaiming_normal_(m.weight,
                                        nonlinearity='relu')  # GELU在零点附近类似ReLU
                # 偏置项初始化为零
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def random_mix_augmentation_vectorized(self, x, mix_ratio=0.1, mix_prob=0.5):
        """
        向量化版本的每个样本混合增强（更高效）
        """
        B, n, c, d = x.shape

        if torch.rand(1).item() > mix_prob or n <= 1:
            return x

        # 扩展x以便后续计算 [B, n, n, c, d]
        x_expanded = x.unsqueeze(2).expand(B, n, n, c, d)

        # 创建掩码，排除对角线（自己）
        mask = ~torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        mask = mask.expand(B, n, n, c, d)

        # 应用掩码获取其他样本 [B, n, n-1, c, d]
        others = x_expanded[mask].view(B, n, n - 1, c, d)

        # 生成随机权重 [B, n, n-1, c, d]
        random_weights = torch.rand(B, n, n - 1, c, d, device=x.device) * mix_ratio

        # 计算每个主样本对应的权重和
        weights_sum = random_weights.sum(dim=2, keepdim=True)  # [B, n, 1, c, d]

        # 归一化权重
        normalized_weights = random_weights / (1 + weights_sum)

        # 计算混合贡献
        mix_contribution = (others * normalized_weights).sum(dim=2)  # [B, n, c, d]

        # 计算主样本权重
        main_weight = 1 - normalized_weights.sum(dim=2)  # [B, n, c, d]

        # 应用混合
        x_aug = x * main_weight + mix_contribution

        return x_aug

    # 简洁版本 - 推荐使用
    def random_sample_mix(self, x, mix_strength=0.05):
        """
        简洁版的每个样本混合增强

        参数:
            x: 输入张量 [B, n, input_dim] 或 [B, n, c, d]
            mix_strength: 混合强度
        """
        B, n, *dims = x.shape
        original_shape = x.shape

        if n <= 1:
            return x

        # 重塑为 [B, n, feature_dim]
        if len(dims) > 1:
            x_flat = x.view(B, n, -1)
        else:
            x_flat = x

        # 复制原始数据
        x_aug = x_flat.clone()

        # 为每个样本生成随机混合掩码
        mix_mask = torch.rand(B, n, 1, device=x.device) < mix_strength

        # 为需要混合的样本生成随机其他样本索引
        other_indices = torch.randint(0, n - 1, (B, n), device=x.device)
        # 调整索引，跳过自己
        other_indices = (other_indices + torch.arange(n, device=x.device).unsqueeze(0)) % n

        # 获取其他样本特征
        batch_indices = torch.arange(B, device=x.device).unsqueeze(1).expand(B, n)
        other_features = x_flat[batch_indices, other_indices]

        # 生成随机混合权重
        mix_weights = torch.rand(B, n, 1, device=x.device) * 0.3 + 0.1  # 0.1-0.4

        # 应用混合
        x_aug = torch.where(
            mix_mask,
            x_flat * (1 - mix_weights) + other_features * mix_weights,
            x_flat
        )

        # 恢复原始形状
        return x_aug.view(original_shape)

from models.MoE import MoELayer
class Ours3(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.1):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim

        self.model = nn.Sequential(nn.Linear(self.input_dim, proj_dim),
                                   ResidualAdd(nn.Sequential(
                                       nn.GELU(),
                                       MoELayer(proj_dim, proj_dim),
                                       nn.GELU(),
                                       nn.Dropout(drop_proj),
                                   )),
                                   nn.LayerNorm(proj_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        x = self.model(x)
        return x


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