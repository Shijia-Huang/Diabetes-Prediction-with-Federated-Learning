"""
联邦学习配置参数
Federated Learning Configuration Parameters
"""

# 客户端管理配置
MAX_CLIENTS = 4  # 最大客户端数量
MIN_CLIENTS_TO_START = 2  # 最小启动阈值

# 训练配置
NUM_ROUNDS = 10  # 联邦学习轮次
BATCH_SIZE = 32  # 批大小
LEARNING_RATE = 0.001  # 初始学习率

# 联邦学习策略配置
FEDPROX_MU = 0.001  # FedProx正则化参数
MOMENTUM = 0.9  # 动量参数

# 服务器配置
SERVER_ADDRESS = "0.0.0.0:8080"
CLIENT_ADDRESS = "127.0.0.1:8080"

# 数据配置
TEST_SIZE = 0.2  # 测试集比例
RANDOM_STATE = 42  # 随机种子