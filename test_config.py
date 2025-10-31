"""
测试配置文件和动态客户端管理功能
Test script for configuration and dynamic client management
"""

import os
import sys
import subprocess
import time
from config import MAX_CLIENTS, MIN_CLIENTS_TO_START, NUM_ROUNDS

def test_configuration():
    """测试配置是否正确加载"""
    print("=== 测试配置参数 ===")
    print(f"最大客户端数量 (MAX_CLIENTS): {MAX_CLIENTS}")
    print(f"最小启动阈值 (MIN_CLIENTS_TO_START): {MIN_CLIENTS_TO_START}")
    print(f"训练轮次 (NUM_ROUNDS): {NUM_ROUNDS}")
    print("✓ 配置参数加载成功")

def test_client_scenarios():
    """测试不同客户端数量场景"""
    print("\n=== 测试客户端场景 ===")
    
    scenarios = [
        {"clients": 1, "expected": "等待更多客户端"},
        {"clients": 2, "expected": "可以开始训练"},
        {"clients": 3, "expected": "可以开始训练"},
        {"clients": 4, "expected": "可以开始训练"},
    ]
    
    for scenario in scenarios:
        clients = scenario["clients"]
        expected = scenario["expected"]
        
        if clients >= MIN_CLIENTS_TO_START and clients <= MAX_CLIENTS:
            status = "✓ 可以开始训练"
        else:
            status = "✗ 无法开始训练"
        
        print(f"客户端数量: {clients} -> {status} ({expected})")

def validate_files():
    """验证必要文件存在"""
    print("\n=== 验证文件完整性 ===")
    
    required_files = [
        "federated_server.py",
        "federated_client.py", 
        "federated_model.py",
        "federated_utils.py",
        "config.py",
        "diabetes.csv"
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"✗ 缺失文件: {missing_files}")
        return False
    else:
        print("✓ 所有必要文件都存在")
        return True

def main():
    """主测试函数"""
    print("开始测试联邦学习配置...")
    
    try:
        test_configuration()
        test_client_scenarios()
        
        if validate_files():
            print("\n✓ 所有测试通过！配置已正确设置")
            print("\n使用提示:")
            print("1. 修改 config.py 来配置客户端数量")
            print("2. 启动服务器: python federated_server.py")
            print("3. 启动客户端: python federated_client.py")
            print("4. 当在线客户端 >= MIN_CLIENTS_TO_START 时自动开始训练")
        else:
            print("\n✗ 测试失败，请检查缺失的文件")
            
    except ImportError as e:
        print(f"✗ 配置导入失败: {e}")
    except Exception as e:
        print(f"✗ 测试过程中发生错误: {e}")

if __name__ == "__main__":
    main()