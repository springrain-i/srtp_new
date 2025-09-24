from eeg_preprocessor import *

# --- 示例使用 ---
if __name__ == '__main__':
    
    # 1. 初始化
    D_MODEL = 128
    feature_extractor = EEGFeatureExtractor(d_model=D_MODEL)
    loss_fn = DistanceWeightedLoss()
    
    # 假设你的模型 (可以是任何架构)
    # 它需要接收一个字典作为输入
    class MyEEGModel(nn.Module):
        def __init__(self, d_model):
            super().__init__()
            # 示例：一个简单的融合层和输出层
            self.fusion_layer = nn.Linear(d_model * 2, d_model)
            self.output_layer = nn.Linear(d_model, 1) # 假设预测一个值

        def forward(self, feature_dict):
            # 拼接位置和脑区编码
            combined_enc = torch.cat([feature_dict["pos_encoding"], feature_dict["region_encoding"]], dim=-1)
            fused_enc = torch.relu(self.fusion_layer(combined_enc)) # (B, C, D)
            
            # 这里可以加入原始信号进行更复杂的处理，例如与Transformer结合
            # fused_enc = fused_enc.unsqueeze(-1) + feature_dict["raw_signal"]
            
            # 假设我们只用编码来预测一个结果
            # (B, C, D) -> (B, C, 1)
            prediction = self.output_layer(fused_enc)
            return prediction

    model = MyEEGModel(d_model=D_MODEL)

    # 2. 模拟不同通道数的数据
    # 数据集1: 32通道
    eeg_data_32 = torch.randn(4, 32, 1000) # (B, C, T)
    ch_names_32 = list(get_standard_eeg_setup()[0].keys())[:32]
    
    # 数据集2: 64通道
    eeg_data_64 = torch.randn(4, 64, 1000)
    ch_names_64 = list(get_standard_eeg_setup()[0].keys())[:64]

    # 3. 训练步骤 (以32通道数据为例)
    
    # 提取特征
    features = feature_extractor(eeg_data_32, ch_names_32)
    
    # 模型预测
    predictions = model(features) # (B, 32, 1)
    
    # 准备目标值和计算损失
    targets = torch.randn_like(predictions) # 假设是回归任务
    positions_2d = features["positions_2d"] # 从特征字典中获取坐标
    
    loss = loss_fn(predictions, targets, positions_2d)
    
    print(f"使用 {len(ch_names_32)} 通道计算的损失: {loss.item()}")
    
    # 对64通道数据做同样的操作
    features_64 = feature_extractor(eeg_data_64, ch_names_64)
    predictions_64 = model(features_64)
    targets_64 = torch.randn_like(predictions_64)
    positions_2d_64 = features_64["positions_2d"]
    loss_64 = loss_fn(predictions_64, targets_64, positions_2d_64)
    
    print(f"使用 {len(ch_names_64)} 通道计算的损失: {loss_64.item()}")
