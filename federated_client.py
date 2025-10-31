# client.py
import flwr as fl
import torch
from collections import OrderedDict
from Model import DiabetesNet
from Utils import load_data

# Set device (GPU if available)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 导入配置
from config import MAX_CLIENTS, CLIENT_ADDRESS

# Configuration
CLIENT_ID = int(input(f"Enter client ID (0 to {MAX_CLIENTS-1}): "))  # Ask user to specify client index

# Initialize model and data
model = DiabetesNet().to(DEVICE)
trainloader, testloader = load_data(CLIENT_ID, MAX_CLIENTS)

# Get model parameters as NumPy arrays
def get_parameters(net):
    return [val.cpu().numpy() for _, val in net.state_dict().items()]

# Set model parameters from NumPy arrays
def set_parameters(net, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)

# 支持FedProx的本地训练函数
def train(net, trainloader, epochs=1, config=None):
    net.train()
    
    # 获取配置参数
    lr = config.get("learning_rate", 0.001) if config else 0.001
    mu = config.get("mu", 0.0) if config else 0.0
    
    # 保存初始参数用于FedProx正则化
    global_params = [param.clone().detach() for param in net.parameters()]
    
    # 使用AdamW优化器
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = torch.nn.BCELoss()
    
    # 训练循环
    for epoch in range(epochs):
        total_loss = 0
        prox_loss = 0
        
        for X, y in trainloader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            
            output = net(X).view(-1)
            loss = loss_fn(output, y.view(-1))
            
            # FedProx正则化
            if mu > 0:
                prox_term = 0
                for param, global_param in zip(net.parameters(), global_params):
                    prox_term += torch.norm(param - global_param, 2) ** 2
                loss = loss + (mu / 2) * prox_term
                prox_loss += prox_term.item()
            
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        
        # 打印训练信息
        avg_loss = total_loss / len(trainloader)
        if prox_loss > 0:
            avg_prox = prox_loss / len(trainloader)
            print(f"本地训练轮次 {epoch+1}/{epochs} - 损失: {avg_loss:.4f} (Prox: {avg_prox:.4f})")
        else:
            print(f"本地训练轮次 {epoch+1}/{epochs} - 损失: {avg_loss:.4f}")
    
    return total_loss / len(trainloader)

# Evaluation function with comprehensive metrics
def test(net, testloader):
    net.eval()
    total_loss = 0.0
    total_samples = 0
    all_predictions = []
    all_targets = []
    loss_fn = torch.nn.BCELoss()

    with torch.no_grad():
        for X, y in testloader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            outputs = net(X).view(-1)
            predictions = outputs
            
            # 收集所有预测和目标值
            all_predictions.append(predictions.cpu())
            all_targets.append(y.cpu())
            
            # 计算损失
            loss = loss_fn(outputs, y.view(-1))
            total_loss += loss.item() * y.size(0)
            total_samples += y.size(0)

    # 合并所有批次的数据
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    
    # 计算综合评估指标
    from Model import calculate_metrics_from_tensors
    metrics = calculate_metrics_from_tensors(all_targets, all_predictions)
    
    avg_loss = total_loss / total_samples
    return avg_loss, metrics

# Define Flower client class
class DiabetesClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return get_parameters(model)

    def fit(self, parameters, config):
        set_parameters(model, parameters)
        train(model, trainloader, epochs=1, config=config)
        return get_parameters(model), len(trainloader.dataset), {}

    def evaluate(self, parameters, config):
        set_parameters(model, parameters)
        loss, metrics = test(model, testloader)
        print(f"[Client {CLIENT_ID}] Eval -> Loss: {loss:.4f}, "
              f"Accuracy: {metrics['accuracy']:.4f}, "
              f"Precision: {metrics['precision']:.4f}, "
              f"Recall: {metrics['recall']:.4f}, "
              f"F1-Score: {metrics['f1_score']:.4f}")
        return loss, len(testloader.dataset), metrics

# Start the client
fl.client.start_numpy_client(server_address=CLIENT_ADDRESS, client=DiabetesClient())
