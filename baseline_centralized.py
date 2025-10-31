# centralized.py
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
from federated_model import DiabetesNet

# Set device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load and preprocess the full dataset with improved preprocessing
def load_full_data():
    df = pd.read_csv("diabetes.csv")
    
    # 使用与Utils.py相同的预处理
    from federated_utils import preprocess_data, engineer_features
    df = preprocess_data(df)
    df = engineer_features(df)

    # Separate features and labels
    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values.reshape(-1, 1)

    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split into training and test sets with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Create PyTorch datasets
    trainset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                             torch.tensor(y_train, dtype=torch.float32))
    testset = TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                            torch.tensor(y_test, dtype=torch.float32))

    # Return dataloaders with larger batch size
    return DataLoader(trainset, batch_size=32, shuffle=True), DataLoader(testset, batch_size=32)

# Train the model on full data with improved training strategy
def train(model, trainloader, epochs=50):
    model.train()
    
    # 使用Adam优化器和余弦退火学习率调度器
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.BCELoss()
    
    # 早停机制
    best_loss = float('inf')
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        running_loss = 0.0
        for X, y in trainloader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            output = model(X).view(-1)
            loss = criterion(output, y.view(-1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss/len(trainloader)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 学习率调度
        scheduler.step()
        
        # 早停检查
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停于第{epoch+1}轮")
                break

# Evaluate the model with comprehensive metrics
def test(model, testloader):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_predictions = []
    all_targets = []
    criterion = torch.nn.BCELoss()

    with torch.no_grad():
        for X, y in testloader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            output = model(X).view(-1)
            predictions = output
            
            # 收集所有预测和目标值
            all_predictions.append(predictions.cpu())
            all_targets.append(y.cpu())
            
            # 计算损失
            loss = criterion(output, y.view(-1))
            total_loss += loss.item() * y.size(0)
            total_samples += y.size(0)

    # 合并所有批次的数据
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    
    # 计算综合评估指标
    from federated_model import calculate_metrics_from_tensors
    metrics = calculate_metrics_from_tensors(all_targets, all_predictions)
    
    avg_loss = total_loss / total_samples
    print(f"Centralized Test Results:")
    print(f"  Loss: {avg_loss:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")
    
    return avg_loss, metrics

# Main block
if __name__ == "__main__":
    # Load full dataset
    trainloader, testloader = load_full_data()

    # Load model
    model = DiabetesNet().to(DEVICE)

    # Train and evaluate
    train(model, trainloader, epochs=5)
    test(model, testloader)
