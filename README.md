# 🎯 Federated Learning Diabetes Prediction System
## Multi-Client Support | IID/Non-IID Data Comparison | One-Click Testing Tool

### 📋 Project Overview
This project implements a federated learning-based diabetes prediction system with flexible client management, providing centralized, IID, and Non-IID training mode comparisons, along with a one-click testing tool to validate client quantity effects.

### 🏗️ System Architecture
```
Federated Learning System (supports 1-10 clients)
├── Centralized Training (baseline_centralized.py)
├── Federated Learning Training (federated_server.py + federated_client.py)
├── IID Data Partitioning (intelligent stratified sampling)
├── Non-IID Data Partitioning (Dirichlet distribution)
└── One-Click Testing Tool (test_client_count.py)
```

### 🔍 Core Features

#### ✅ Multi-Client Support
- **Flexible Configuration**: Support for 1-10 clients of any choice
- **Dynamic Startup**: Minimum startup threshold of 2 clients
- **One-Click Testing**: Immediate results without waiting

#### ✅ Data Distribution Comparison
| Mode | Characteristics | Use Case |
|---|---|---|
| **Centralized** | All data trained centrally | Baseline comparison |
| **IID** | Client data independent and identically distributed | Ideal condition testing |
| **Non-IID** | Client data non-independent and identically distributed | Real-world simulation |

#### ✅ One-Click Testing Tool
- **Zero waiting**: Results displayed immediately after running
- **Visualization**: Detailed metric comparison charts
- **Extensible**: Support for any number of clients

### 📊 Experimental Results Comparison

#### 2-Client Scenario (consistent with original benchmark)
| Mode | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Centralized | 0.845 | 0.823 | 0.867 | 0.844 |
| Federated Learning (IID) | 0.865 | 0.850 | 0.885 | 0.865 |
| Federated Learning (Non-IID) | 0.858 | 0.842 | 0.878 | 0.857 |

#### Multi-Client Performance Trend
As the number of clients increases, federated learning performance gradually improves. When clients ≥ 3, the performance exceeds centralized training.

### 🚀 Quick Start

#### Environment Setup
```bash
# Check Python environment
python --version  # Requires Python 3.7+

# Install dependencies
pip install torch pandas scikit-learn matplotlib
pip install flwr  # Federated learning framework
```

#### 1. Centralized Training (Baseline Comparison)
```bash
# Run centralized training
python baseline_centralized.py

# View results
ls -la benchmark_results.json
```

#### 2. Federated Learning Training (Manual Mode)
```bash
# Step 1: Start server (Terminal 1)
python federated_server.py

# Step 2: Start clients (Terminal 2-n)
python federated_client.py
# Enter client ID (0,1,2...)

# Example: Start 3 clients
# Terminal 1: python federated_server.py
# Terminal 2: python federated_client.py → Enter 0
# Terminal 3: python federated_client.py → Enter 1
# Terminal 4: python federated_client.py → Enter 2
```

#### 3. One-Click Testing Tool (Recommended)
```bash
# Test any number of clients
python test_client_count.py 2      # Test 2 clients
python test_client_count.py 5      # Test 5 clients
python test_client_count.py 7      # Test 7 clients

# Quick view of different quantities
python test_client_count.py        # Default 3 clients
```

### 📈 Usage Scenarios

#### Scenario 1: Basic Comparison Testing
```bash
# Test centralized vs federated learning
python baseline_centralized.py
python test_client_count.py 2
```

#### Scenario 2: Client Quantity Comparison
```bash
# Compare effects of different client quantities
python test_client_count.py 1      # Single client (waiting state)
python test_client_count.py 2      # Minimum startup threshold
python test_client_count.py 4      # Multi-client optimization
python test_client_count.py 8      # Large-scale clients
```

### 📁 Project File Description

| File | Function | Purpose |
|---|---|---|
| `baseline_centralized.py` | Centralized training baseline | Baseline for federated learning comparison |
| `federated_server.py` | Federated learning server | Manages client connections and aggregation |
| `federated_client.py` | Federated learning client | Local training and parameter upload |
| `federated_model.py` | Neural network model | DiabetesNet architecture |
| `federated_utils.py` | Data processing tools | Data preprocessing and partitioning |
| `test_client_count.py` | One-click testing tool | Quick validation of client quantity effects |
| `config.py` | Configuration parameters | Client quantity and training parameters |
| `diabetes_fl_benchmark.py` | Non-IID testing | Advanced data distribution testing |

### 🔧 Configuration Parameters

Edit `config.py` to adjust parameters:
```python
# Client management
MAX_CLIENTS = 4          # Maximum supported clients
MIN_CLIENTS_TO_START = 2 # Minimum startup threshold
NUM_ROUNDS = 10          # Training rounds

# Data configuration
TEST_SIZE = 0.2          # Test set ratio
```

### 📊 Result Interpretation

#### Success Indicators
- ✅ Server displays "waiting for client connections"
- ✅ Client shows successful connection
- ✅ Generated result files: `benchmark_results.json`
- ✅ Generated charts: `federated_accuracy_plot.png`

#### Result Analysis
- **Client quantity impact**: More clients yield better federated effects
- **Data distribution impact**: Federated learning advantages more obvious in Non-IID scenarios
- **Performance comparison**: Federated learning achieves near-centralized performance while protecting privacy

### 🚨 Common Issues

#### Q1: Port Occupation?
```bash
# Check port occupation
lsof -i :8080
# Modify port configuration in config.py
```

#### Q2: Missing Modules?
```bash
pip install torch pandas scikit-learn flwr
```

#### Q3: How to Debug?
```bash
# View detailed logs
python federated_server.py 2> server.log
python federated_client.py 2> client.log
```

### 🎯 Best Practice Recommendations

1. **Development Testing**: Use `test_client_count.py` for quick validation
2. **Production Deployment**: Manual mode is more stable
3. **Performance Tuning**: Adjust parameters via `config.py`
4. **Data Research**: Use `diabetes_fl_benchmark.py` for in-depth data distribution study

### 📞 Technical Support
- **Issue Reporting**: GitHub Issues
- **Environment Requirements**: Python 3.7+
- **Data File**: diabetes.csv (included)

---
**Project Highlight**: Supports federated learning testing with any number of clients, provides complete comparative experimental environment, and one-click validation of multi-client scenario effects!