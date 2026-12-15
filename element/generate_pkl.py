"""
生成元素知识 pkl 文件

运行此脚本生成:
- element/ele_feat.pkl (属性知识)
- element/ele_rela.pkl (关系知识)
"""

import os
import pickle
import pandas as pd
import numpy as np

# 获取当前目录
current_dir = os.path.dirname(os.path.abspath(__file__))
element_dir = current_dir

print(f"当前目录: {element_dir}")
print(f"元素目录: {element_dir}")

# ======== 生成 ele_feat.pkl (属性知识) ========
print("\n正在生成 ele_feat.pkl...")

# 读取元素背景知识 CSV
feat_csv_path = os.path.join(element_dir, '元素背景知识_order_118_123.csv')
if os.path.exists(feat_csv_path):
    data_ele = pd.read_csv(feat_csv_path, header=None)
    ele = data_ele.values[:, 0]
    feat = data_ele.values[:, 1:].astype(float)

    ele_feat_dict = dict(zip(ele, feat))
    print(f"  属性知识: {len(ele_feat_dict)} 个元素, 每个元素 {feat.shape[1]} 维")

    feat_pkl_path = os.path.join(element_dir, 'ele_feat.pkl')
    with open(feat_pkl_path, 'wb') as f:
        pickle.dump(ele_feat_dict, f)
    print(f"  保存到: {feat_pkl_path}")
else:
    print(f"  错误: 找不到 {feat_csv_path}")
    print("  请先运行 element/data_pkl.ipynb 生成 CSV 文件")

# ======== 生成 ele_rela.pkl (关系知识) ========
print("\n正在生成 ele_rela.pkl...")

# 读取元素关系 CSV
rela_csv_path = os.path.join(element_dir, '元素关系_118_118.csv')
if os.path.exists(rela_csv_path):
    data_rela = pd.read_csv(rela_csv_path, header=None)
    ele = data_rela.values[:, 0]
    rela = data_rela.values[:, 1:].astype(float)

    ele_rela_dict = dict(zip(ele, rela))
    print(f"  关系知识: {len(ele_rela_dict)} 个元素, 每个元素 {rela.shape[1]} 维")

    rela_pkl_path = os.path.join(element_dir, 'ele_rela.pkl')
    with open(rela_pkl_path, 'wb') as f:
        pickle.dump(ele_rela_dict, f)
    print(f"  保存到: {rela_pkl_path}")
else:
    print(f"  错误: 找不到 {rela_csv_path}")
    print("  请先运行 element/element_rela_order.ipynb 生成 CSV 文件")

print("\n完成!")
