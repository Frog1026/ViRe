import numpy as np
import torch
import torch.nn as nn

from models.ATMS import ATMS as ATMLayer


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


class DualCrossModalFusionLayer(nn.Module):
    """单层双交叉模态融合层，支持注意力层退化为直连"""

    def __init__(self, d_model, nhead, dropout=0.3):
        super().__init__()

        def build_attn_or_identity(num_heads):
            return nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True) \
                   if num_heads > 0 else nn.Identity()

        self.cross_attn_B2A = build_attn_or_identity(nhead[0])
        self.cross_attn_A2B = build_attn_or_identity(nhead[1])
        self.attn_A = build_attn_or_identity(nhead[2])
        self.attn_B = build_attn_or_identity(nhead[3])

        self.norm_A1 = nn.LayerNorm(d_model)
        self.norm_A2 = nn.LayerNorm(d_model)
        self.norm_B1 = nn.LayerNorm(d_model)
        self.norm_B2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, A, B):
        if isinstance(self.cross_attn_B2A, nn.Identity):
            A_enhanced = A
        else:
            attn_A, score_A = self.cross_attn_B2A(query=B, key=A, value=A)
            A_enhanced = self.norm_A1(A + self.dropout(attn_A))

        if isinstance(self.attn_A, nn.Identity):
            A_enhanced = A_enhanced
        else:
            A_self, _ = self.attn_A(query=A_enhanced, key=A_enhanced, value=A_enhanced)
            A_enhanced = self.norm_A2(A_enhanced + self.dropout(A_self))

        if isinstance(self.cross_attn_A2B, nn.Identity):
            B_enhanced = B
        else:
            attn_B, _ = self.cross_attn_A2B(query=A, key=B, value=B)
            B_enhanced = self.norm_B1(B + self.dropout(attn_B))

        # B 自注意力
        if isinstance(self.attn_B, nn.Identity):
            B_enhanced = B_enhanced
        else:
            B_self, _ = self.attn_B(query=B_enhanced, key=B_enhanced, value=B_enhanced)
            B_enhanced = self.norm_B2(B_enhanced + self.dropout(B_self))

        return A_enhanced, B_enhanced


class DualCrossModalFusion(nn.Module):
    """多层堆叠的双交叉模态融合模块"""

    def __init__(self, d_model, nheads, num_layers=1, dropout=0.1):
        """
        Args:
            d_model: 特征维度
            nheads: 注意力头数配置，可以是:
                   - 单个列表 [h1, h2, h3, h4]: 所有层使用相同的头数
                   - 列表的列表 [[h1_1, h2_1, h3_1, h4_1], ...]: 每层使用不同的头数
            num_layers: 堆叠层数
            dropout: dropout率
        """
        super().__init__()
        self.num_layers = num_layers

        # 创建多层融合层
        self.layers = nn.ModuleList([
            DualCrossModalFusionLayer(d_model, nheads, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, A, B):
        A_current, B_current = A, B

        # 逐层处理
        for layer in self.layers:
            A_current, B_current = layer(A_current, B_current)

        # 可选的输出归一化
        A_enhanced = A_current
        B_enhanced = B_current

        return A_enhanced, B_enhanced


class Ours(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.7):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim

        self.model = nn.Sequential(nn.Linear(self.input_dim, proj_dim),
                                   ResidualAdd(nn.Sequential(
                                       nn.SiLU(),
                                       nn.Linear(proj_dim, proj_dim),
                                       nn.Dropout(drop_proj),
                                   )),
                                   nn.LayerNorm(proj_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()
        self._init_weights()

    def forward(self, x, img_z):
        x = self.model(x)
        return x, img_z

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


class Ours_GX(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, nhead=None):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps
        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim

        self.model_r = Ours(z_dim, c_num, timesteps)

        self.model_v = Ours(z_dim, 17, [50, 300], drop_proj=0.3)

        self.adapter = DualCrossModalFusion(
            d_model=proj_dim,
            nheads=nhead,
            num_layers=1,
            dropout=0.1
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

    def forward(self, x_r, x_v, img_z):
            
        B, n, c, d = x_r.shape
        n_v = x_v.shape[1]
        x_r = x_r.view(B, n, self.input_dim)
        x_v = x_v.view(B, n_v, 17 * (275 - 25))
        if n_v > n:
            idx = torch.randperm(n_v)[:n]
            x_v = x_v[:, idx]

        print(x_v.shape)
        x_r, _ = self.model_r(x_r, img_z)
        x_v, _ = self.model_v(x_v, img_z)

        if self.training:
            x_r_mix, x_v_mix = self.adapter(x_r, x_v)
        else:
            x_r_mix, x_v_mix = self.adapter(x_r, x_v)

        return x_r, x_v, x_r_mix, x_v_mix




class Ours_bn(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.7, nhead=[1, 1]):
        super().__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps
        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim

        # self.model_r = nn.Sequential(
        #     nn.Linear(self.input_dim, proj_dim),
        #     ResidualAdd(nn.Sequential(
        #         nn.SiLU(),
        #         nn.Linear(proj_dim, proj_dim),
        #         nn.Dropout(drop_proj),
        #     )),
        #     nn.LayerNorm(proj_dim)
        # )

        self.model_r = nn.Sequential(
            nn.Linear(self.input_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.BatchNorm1d(proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            # nn.BatchNorm1d(proj_dim),
        )

        # self.model_v = nn.Sequential(
        #     nn.Linear(17 * (250-25), proj_dim),
        #     ResidualAdd(nn.Sequential(
        #         nn.SiLU(),
        #         nn.Linear(proj_dim, proj_dim),
        #         nn.Dropout(0.3),
        #     )),
        #     nn.LayerNorm(proj_dim)
        # )

        self.model_v = nn.Sequential(
            nn.Linear(17 * (250 - 25), proj_dim),
            ResidualAdd(nn.Sequential(
                nn.BatchNorm1d(proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(0.3),
            )),
            nn.BatchNorm1d(proj_dim),
        )

        self.adapter = DualCrossModalFusion(d_model=proj_dim, nhead=nhead, num_layers=2)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()
        self._init_weights()

    def forward(self, x_r, x_v):
        B, n, c, d = x_r.shape
        x_r = x_r.view(B * n, self.input_dim)
        x_v = x_v.view(B * n, 17 * (250 - 25))

        x_r = self.model_r(x_r)
        x_v = self.model_v(x_v)

        # x_mix = torch.cat([x_r, x_v], dim=-1)
        if self.training:
            x_r_mix, x_v_mix = self.adapter(x_r, x_v)
        else:
            # x_r_mix, x_v_mix = self.adapter(x_r, x_r)
            x_r_mix, x_v_mix = self.adapter(x_r, x_v)

        return x_r, x_v, x_r_mix, x_v_mix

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
