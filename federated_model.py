# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

# 专为联邦学习优化的神经网络架构
class DiabetesNet(nn.Module):
    def __init__(self):
        super(DiabetesNet, self).__init__()
        # 使用残差连接和更宽的架构
        self.input_layer = nn.Linear(14, 128)
        
        # 残差块1
        self.res_block1 = nn.Sequential(
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128)
        )
        
        # 残差块2
        self.res_block2 = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 64),
            nn.BatchNorm1d(64)
        )
        
        # 残差块3
        self.res_block3 = nn.Sequential(
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.BatchNorm1d(32)
        )
        
        # 投影层用于匹配维度
        self.projection1 = nn.Linear(128, 64)
        self.projection2 = nn.Linear(64, 32)
        
        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 输入层
        x = self.input_layer(x)
        
        # 残差块1
        identity = x
        out = self.res_block1(x)
        out += identity
        out = torch.relu(out)
        
        # 残差块2
        identity = self.projection1(out)
        out = self.res_block2(out)
        out += identity
        out = torch.relu(out)
        
        # 残差块3
        identity = self.projection2(out)
        out = self.res_block3(out)
        out += identity
        out = torch.relu(out)
        
        # 输出层
        out = torch.sigmoid(self.output_layer(out))
        return out

# 计算评估指标的辅助函数
def calculate_metrics(y_true, y_pred):
    """计算precision, recall, f1-score和accuracy"""
    # 将预测概率转换为二进制标签
    y_pred_binary = (y_pred > 0.5).astype(int)
    
    # 计算各项指标
    accuracy = np.mean(y_true == y_pred_binary)
    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1)
    }

def calculate_metrics_from_tensors(y_true_tensor, y_pred_tensor):
    """从PyTorch张量计算评估指标"""
    y_true = y_true_tensor.cpu().numpy()
    y_pred = y_pred_tensor.cpu().numpy()
    
    # 确保正确的形状
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    return calculate_metrics(y_true, y_pred)
