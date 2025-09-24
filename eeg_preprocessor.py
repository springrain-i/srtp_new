import torch
import torch.nn as nn
import mne
import numpy as np

# =============================================================================
# 1. 脑区划分与电极坐标
# =============================================================================

def get_standard_eeg_setup():
    # 这里存在一个问题，就是有些数据集的电极名称不完全符合10-20系统，所以肯定是需要一个数据集电极坐标，
    # 然后映射到10-20系统的电极坐标上去的。
    # 暂时先假设数据集的电极名称是符合10-20系统的。
    """
    获取标准10-20系统的电极2D坐标和脑区划分。
    Returns:
        electrode_positions_2d (dict): {'Fp1': [x, y], ...}
        region_mapping (dict): {'Frontal': ['Fp1', ...], ...}
    """
    montage = mne.channels.make_standard_montage('standard_1020')
    layout = mne.channels.find_layout(montage)
    electrode_positions_2d = {name: pos[:2] for name, pos in zip(layout.names, layout.pos)}

    # 根据2D坐标进行粗略的脑区划分
    regions = {'Frontal': [], 'Parietal': [], 'Occipital': [], 'Temporal': [], 'Central': []}
    for electrode, pos in electrode_positions_2d.items():
        x, y = pos
        if 'F' in electrode:
            regions['Frontal'].append(electrode)
        elif 'P' in electrode:
            regions['Parietal'].append(electrode)
        elif 'O' in electrode:
            regions['Occipital'].append(electrode)
        elif 'T' in electrode:
            regions['Temporal'].append(electrode)
        elif 'C' in electrode:
            regions['Central'].append(electrode)
        else: # Fallback for electrodes like 'Oz', 'Fpz'
            if y > 0.4: regions['Frontal'].append(electrode)
            elif y < -0.4: regions['Occipital'].append(electrode)
            else: regions['Central'].append(electrode)
            
    return electrode_positions_2d, regions

# =============================================================================
# 2. 位置编码函数
# =============================================================================

class FourierPositionEncoding(nn.Module):
    """
    使用傅里叶特征为2D坐标生成位置编码。
    """
    def __init__(self, d_model, max_freq=10.0, num_freqs=8):
        super().__init__()
        self.d_model = d_model
        self.max_freq = max_freq
        self.num_freqs = num_freqs
        self.proj = nn.Linear(2 * 2 * num_freqs, d_model) # 2 for sin/cos, 2 for x/y

    def forward(self, positions):
        # 这里还没看懂，一会儿全部看完之后这里的计算公式着重看一下
        """
        Args:
            positions (Tensor): shape (num_channels, 2)
        Returns:
            Tensor: shape (num_channels, d_model)
        """
        frequencies = torch.logspace(0.0, np.log10(self.max_freq), self.num_freqs, device=positions.device)
        # (num_freqs, 1, 1) * (1, num_channels, 2) -> (num_freqs, num_channels, 2)
        freq_pos = frequencies.view(-1, 1, 1) * positions.unsqueeze(0)
        
        # -> (num_freqs, num_channels, 2 * 2)
        encodings = torch.cat([torch.sin(freq_pos), torch.cos(freq_pos)], dim=-1)
        
        # -> (num_channels, num_freqs * 2 * 2)
        encodings = encodings.permute(1, 0, 2).reshape(positions.shape[0], -1)
        
        return self.proj(encodings)

# =============================================================================
# 3. 模型无关的EEG特征提取器
# =============================================================================

class EEGFeatureExtractor(nn.Module):
    """
    一个模型无关的EEG特征提取器，用于处理不同通道数的数据集。
    """
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        
        # 获取标准的电极设置
        self.standard_pos_2d, self.standard_regions = get_standard_eeg_setup()
        self.region_names = list(self.standard_regions.keys())
        
        # 创建一个从电极名到脑区ID的映射
        self.elec_to_region_id = {}
        for i, region_name in enumerate(self.region_names):
            for elec_name in self.standard_regions[region_name]:
                self.elec_to_region_id[elec_name] = i
        # !!!  脑区编码需要后边再    讨论！！！！
        # 位置和脑区编码模块
        self.position_encoder = FourierPositionEncoding(d_model)
        self.region_encoder = nn.Embedding(len(self.region_names), d_model)
        
        # 最终特征融合层
        # 输入维度 = 原始信号维度 + 位置编码维度 + 脑区编码维度
        # 假设原始信号在后续模型中被处理，这里只输出位置和脑区特征
        # 如果需要融合，可以这样做:
        # self.fusion_layer = nn.Linear(original_feature_dim + d_model + d_model, d_model)

    def forward(self, x, electrode_names):
        """
        Args:
            x (Tensor): 原始EEG信号, shape (batch_size, num_channels, seq_len)
            electrode_names (list of str): 长度为 num_channels 的电极名称列表
        
        Returns:
            fused_features (Tensor): 融合了位置和脑区信息的特征。
                                     这里我们返回一个字典，让下游模型决定如何使用。
        """
        device = x.device
        num_channels = len(electrode_names)

        # 1. 获取当前批次电极的坐标和脑区ID
        positions = torch.zeros(num_channels, 2, device=device)
        region_ids = torch.zeros(num_channels, dtype=torch.long, device=device)
        
        for i, name in enumerate(electrode_names):
            if name in self.standard_pos_2d:
                positions[i] = torch.tensor(self.standard_pos_2d[name], device=device)
                if name in self.elec_to_region_id:
                    region_ids[i] = self.elec_to_region_id[name]
        
        # 2. 生成位置编码和脑区编码
        pos_encoding = self.position_encoder(positions) # (num_channels, d_model)
        region_encoding = self.region_encoder(region_ids) # (num_channels, d_model)

        # 3. 将编码扩展到批次维度
        # (batch_size, num_channels, d_model)
        pos_encoding = pos_encoding.unsqueeze(0).expand(x.shape[0], -1, -1)
        region_encoding = region_encoding.unsqueeze(0).expand(x.shape[0], -1, -1)

        # 返回一个包含所有特征的字典，下游模型可以灵活使用
        return {
            "raw_signal": x,
            "pos_encoding": pos_encoding,
            "region_encoding": region_encoding,
            "positions_2d": positions # 用于损失计算
        }

# =============================================================================
# 4. 基于距离的加权损失函数
# =============================================================================

class DistanceWeightedLoss(nn.Module):
    """
    根据电极到头皮中心的距离对损失进行加权。  !!! 这个权重函数后续可以再调整 或者使用深度学习让模型自行学习!!!
    假设中心电极的信息更可靠，权重更高。
    """
    def __init__(self, base_loss_fn=nn.MSELoss(reduction='none')):
        super().__init__()
        self.base_loss_fn = base_loss_fn

    def forward(self, predictions, targets, positions_2d):
        """
        Args:
            predictions (Tensor): 模型预测值, shape (batch_size, num_channels, ...)
            targets (Tensor): 真实值, shape (batch_size, num_channels, ...)
            positions_2d (Tensor): 电极的2D坐标, shape (num_channels, 2)
        
        Returns:
            scalar loss
        """
        # 1. 计算基础损失 (每个元素)
        loss_per_element = self.base_loss_fn(predictions, targets)
        
        # 2. 在非通道维度上求平均，得到每个通道的损失
        # (batch_size, num_channels)
        dims_to_reduce = tuple(range(2, predictions.dim()))
        loss_per_channel = loss_per_element.mean(dim=dims_to_reduce)

        # 3. 计算距离权重
        # 距离越近，权重越高。使用指数衰减函数。
        # (num_channels,)
        distances = torch.norm(positions_2d, p=2, dim=1)
        # 权重公式: exp(-distance^2 / scale), scale控制衰减速度
        scale = 0.5 
        weights = torch.exp(-distances.pow(2) / scale)
        weights = weights / weights.sum() * len(weights) # 归一化，使权重总和约等于通道数

        # 4. 应用权重
        # (batch_size, num_channels) * (1, num_channels) -> (batch_size, num_channels)
        weighted_loss = loss_per_channel * weights.unsqueeze(0)
        
        return weighted_loss.mean()
