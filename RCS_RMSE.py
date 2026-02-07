import tkinter as tk
from tkinter import filedialog
import numpy as np
import re

def select_file():
    """弹框选择RCS dB数据文件"""
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="选择RCS数据文件",
        filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
    )
    return file_path

def extract_rcs_data(file_path):
    """提取上下两组RCS dB数据（自动识别连续数据组，验证角度和长度一致性）"""
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    theta_list = []
    rcs_dB_list = []
    current_group = -1
    is_collecting_group = False
    # 匹配 theta + RCS dB值（支持负数dB）
    data_pattern = re.compile(r'^\s*(\d+\.?\d*)\s+(\-?\d+\.?\d*)\s*$')
    
    for line in lines:
        line = line.strip()
        match = data_pattern.match(line)
        if match:
            if not is_collecting_group and current_group < 1:
                current_group += 1
                theta_list.append([])
                rcs_dB_list.append([])
                is_collecting_group = True
            if is_collecting_group and current_group >= 0:
                theta = float(match.group(1))
                rcs_dB = float(match.group(2))
                theta_list[current_group].append(theta)
                rcs_dB_list[current_group].append(rcs_dB)
        else:
            is_collecting_group = False
        # 收集满2组后提前终止
        if current_group >= 1 and not is_collecting_group:
            break
    
    # 数据有效性验证
    if len(theta_list) < 2 or len(rcs_dB_list) < 2:
        raise ValueError("未提取到两组有效数据（需包含上下两组theta+RCS dB数据）")
    theta1, rcs1_dB = np.array(theta_list[0]), np.array(rcs_dB_list[0])
    theta2, rcs2_dB = np.array(theta_list[1]), np.array(rcs_dB_list[1])
    if not np.allclose(theta1, theta2):
        raise ValueError("两组数据的theta（角度）不匹配")
    if len(rcs1_dB) != len(rcs2_dB):
        raise ValueError(f"两组数据长度不一致：第一组{len(rcs1_dB)}个点，第二组{len(rcs2_dB)}个点")
    
    return theta1, rcs1_dB, rcs2_dB

def calculate_rcs_rmse(rcs_true_dB, rcs_pred_dB):
    """计算RCS dB数据的RMSE（输入已为dB域，直接量化相对差异，论文同款逻辑）"""
    # 处理NaN/无穷大等异常值
    rcs_true_clean = np.nan_to_num(rcs_true_dB, nan=0.0, posinf=0.0, neginf=0.0)
    rcs_pred_clean = np.nan_to_num(rcs_pred_dB, nan=0.0, posinf=0.0, neginf=0.0)
    # 直接计算dB域RMSE（核心：反映两组RCS的相对差异）
    mse = np.mean((rcs_true_clean - rcs_pred_clean) ** 2)
    rmse_dB = np.sqrt(mse)
    return rmse_dB

def main():
    try:
        file_path = select_file()
        if not file_path:
            print("未选择文件，程序退出")
            return
        
        print("正在读取并解析RCS dB数据...")
        theta, rcs_upper_dB, rcs_lower_dB = extract_rcs_data(file_path)
        print(f"数据提取成功！共{len(theta)}个采样点")
        
        # 计算dB域RMSE
        rmse_dB = calculate_rcs_rmse(rcs_upper_dB, rcs_lower_dB)
        
        # 输出结果
        print("\n" + "="*60)
        print("RCS dB数据 相对差异RMSE计算结果（论文同款逻辑）")
        print("="*60)
        print(f"数据文件：{file_path}")
        print(f"第一组数据：上下两组中的上方dB数据")
        print(f"第二组数据：上下两组中的下方dB数据")
        print(f"采样点数：{len(theta)}")
        print(f"RMSE（dB域相对差异）：{rmse_dB:.6f} dB")
        print("="*60)
        
    except Exception as e:
        print(f"\n错误：{str(e)}")

if __name__ == "__main__":
    main()