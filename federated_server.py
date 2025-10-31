# server.py
import flwr as fl
import matplotlib.pyplot as plt

# Store accuracy after each round
round_accuracies = []

# Custom metric aggregation function
def weighted_average(metrics):
    # 计算所有指标的加权平均
    total_examples = sum(num_examples for num_examples, _ in metrics)
    
    # 计算各个指标的加权平均
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    precisions = [num_examples * m["precision"] for num_examples, m in metrics]
    recalls = [num_examples * m["recall"] for num_examples, m in metrics]
    f1_scores = [num_examples * m["f1_score"] for num_examples, m in metrics]
    
    round_accuracy = sum(accuracies) / total_examples
    round_precision = sum(precisions) / total_examples
    round_recall = sum(recalls) / total_examples
    round_f1_score = sum(f1_scores) / total_examples

    # Store accuracy for plotting later
    round_accuracies.append(round_accuracy)
    
    return {
        "accuracy": round_accuracy,
        "precision": round_precision,
        "recall": round_recall,
        "f1_score": round_f1_score
    }

# 实现更智能的联邦聚合算法
from flwr.server.strategy import FedAvg
import numpy as np

class FedAvgWithMomentum(FedAvg):
    """带动量的联邦平均算法"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.momentum = 0.9
        self.velocity = None
    
    def aggregate_fit(self, server_round, results, failures):
        """自定义聚合逻辑"""
        if not results:
            return None, {}
        
        # 获取权重和样本数
        weights_results = [
            (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples)
            for _, fit_res in results
        ]
        
        # 计算加权平均
        weights_prime = aggregate(weights_results)
        
        # 应用动量
        if self.velocity is None:
            self.velocity = weights_prime
        else:
            for i, (w, v) in enumerate(zip(weights_prime, self.velocity)):
                self.velocity[i] = self.momentum * v + (1 - self.momentum) * w
                weights_prime[i] = self.velocity[i]
        
        return ndarrays_to_parameters(weights_prime), {}

# 自定义聚合函数
def aggregate(results):
    """计算加权平均"""
    weights = [r[0] for r in results]
    examples = [r[1] for r in results]
    
    # 计算权重
    total_examples = sum(examples)
    weighted_weights = []
    
    for i, layer_weights in enumerate(zip(*weights)):
        weighted_layer = np.sum([
            w * examples[j] for j, w in enumerate(layer_weights)
        ], axis=0) / total_examples
        weighted_weights.append(weighted_layer)
    
    return weighted_weights

# 高级联邦学习策略
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

class FedProx(FedAvg):
    """FedProx算法实现"""
    def __init__(self, mu=0.01, **kwargs):
        super().__init__(**kwargs)
        self.mu = mu
    
    def configure_fit(self, server_round, parameters, client_manager):
        """配置客户端训练参数"""
        config = super().configure_fit(server_round, parameters, client_manager)
        for _, fit_config in config:
            fit_config["mu"] = self.mu
            fit_config["server_round"] = server_round
        return config

# 导入配置
from config import MAX_CLIENTS, MIN_CLIENTS_TO_START, NUM_ROUNDS, SERVER_ADDRESS, FEDPROX_MU

# 自适应联邦学习策略
strategy = FedProx(
    mu=FEDPROX_MU,
    evaluate_metrics_aggregation_fn=weighted_average,
    min_fit_clients=MIN_CLIENTS_TO_START,
    min_evaluate_clients=MIN_CLIENTS_TO_START,
    min_available_clients=MIN_CLIENTS_TO_START,
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    on_fit_config_fn=lambda rnd: {
        "learning_rate": max(0.0001, 0.001 * (0.95 ** rnd)),
        "mu": FEDPROX_MU * (0.9 ** rnd)
    },
    on_evaluate_config_fn=lambda rnd: {
        "server_round": rnd
    }
)

# Train the FL server
fl.server.start_server(
    server_address=SERVER_ADDRESS,
    config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
    strategy=strategy
)

# After training finishes, plot the accuracy over rounds
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(round_accuracies) + 1), round_accuracies, marker='o', color='blue')
plt.title("Federated Learning Accuracy over Rounds")
plt.xlabel("Round")
plt.ylabel("Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig("federated_accuracy_plot.png")  # Save as image (optional)
plt.show()
