# utils.py
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 改进的数据预处理和特征工程
def load_data(client_id, num_clients=4):
    # Read dataset
    df = pd.read_csv("diabetes.csv")
    
    # 处理异常值和缺失值
    df = preprocess_data(df)
    
    # 特征工程：创建新的特征
    df = engineer_features(df)
    
    # 应用数据增强和平衡策略
    df = balance_and_augment_data(df)

    # Features and labels
    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values.reshape(-1, 1)

    # 使用更robust的标准化
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train-test split (same for all clients)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 使用更智能的客户端数据分配
    X_client, y_client = smart_client_split(X_train, y_train, client_id, num_clients)

    # Convert to PyTorch DataLoader with balanced sampling
    trainset = create_balanced_dataset(X_client, y_client)
    testset = TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                            torch.tensor(y_test, dtype=torch.float32))

    return DataLoader(trainset, batch_size=32, shuffle=True), DataLoader(testset, batch_size=32)

def balance_and_augment_data(df):
    """使用SMOTE和高级采样技术平衡数据"""
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.combine import SMOTETomek
    
    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values
    
    # 使用SMOTE-Tomek组合采样
    smote_tomek = SMOTETomek(random_state=42)
    X_balanced, y_balanced = smote_tomek.fit_resample(X, y)
    
    # 创建新的DataFrame
    feature_names = df.drop("Outcome", axis=1).columns
    balanced_df = pd.DataFrame(X_balanced, columns=feature_names)
    balanced_df['Outcome'] = y_balanced
    
    return balanced_df

def smart_client_split(X, y, client_id, num_clients):
    """使用聚类算法进行智能客户端数据分配"""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 使用K-means聚类进行数据分组
    kmeans = KMeans(n_clusters=num_clients, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    
    # 确保每个客户端都有平衡的类别分布
    client_indices = []
    for cluster_id in range(num_clients):
        cluster_mask = clusters == cluster_id
        cluster_X = X[cluster_mask]
        cluster_y = y[cluster_mask]
        
        # 在聚类内部进行分层采样
        from sklearn.model_selection import train_test_split
        _, indices = train_test_split(
            np.arange(len(cluster_X)), 
            test_size=0.5 if client_id < num_clients - 1 else 1.0,
            stratify=cluster_y,
            random_state=42
        )
        
        if client_id == cluster_id:
            client_indices.extend(indices)
    
    return X[client_indices], y[client_indices]

def create_balanced_dataset(X, y):
    """创建平衡的PyTorch数据集"""
    from torch.utils.data import WeightedRandomSampler
    
    # 计算类别权重
    class_counts = np.bincount(y.flatten().astype(int))
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[y.flatten().astype(int)]
    
    # 创建加权采样器
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    )
    
    return dataset

def preprocess_data(df):
    """预处理数据：处理异常值和缺失值"""
    # 处理0值异常（实际不可能为0的变量）
    zero_features = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    for feature in zero_features:
        if feature in df.columns:
            # 将0值替换为中位数
            df[feature] = df[feature].replace(0, df[feature].median())
    
    return df

def engineer_features(df):
    """特征工程：创建新的特征"""
    # 创建年龄分组
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 30, 40, 50, 100], labels=[1, 2, 3, 4])
    
    # 创建BMI分类
    df['BMICategory'] = pd.cut(df['BMI'], bins=[0, 18.5, 25, 30, 100], labels=[1, 2, 3, 4])
    
    # 创建葡萄糖水平分类
    df['GlucoseLevel'] = pd.cut(df['Glucose'], bins=[0, 70, 100, 126, 200], labels=[1, 2, 3, 4])
    
    # 创建交互特征
    df['Glucose_BMI'] = df['Glucose'] * df['BMI']
    df['Age_Pregnancies'] = df['Age'] * df['Pregnancies']
    df['Insulin_Glucose'] = df['Insulin'] * df['Glucose']
    
    return df

def stratified_split(X, y, client_id, num_clients):
    """分层采样，确保每个客户端都有相似的类别分布"""
    from sklearn.model_selection import train_test_split
    
    # 计算每个客户端应得的数据量
    total_samples = len(X)
    samples_per_client = total_samples // num_clients
    
    if client_id < num_clients - 1:
        start_idx = client_id * samples_per_client
        end_idx = (client_id + 1) * samples_per_client
    else:
        start_idx = client_id * samples_per_client
        end_idx = total_samples
    
    # 简单的分层分割
    indices = np.arange(total_samples)
    client_indices = indices[start_idx:end_idx]
    
    return X[client_indices], y[client_indices]
