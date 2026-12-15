"""
生成元素属性知识字典 (ele_attr.pkl)

功能：将元素背景知识CSV转换为pickle字典格式
输入：element/element_attribute/ele_onehot_123.csv
输出：ele_attr.pkl
"""

import pickle
import pandas as pd


def generate_element_attr_dict():
    """生成元素属性知识字典"""
    data_ele = pd.read_csv('element/element_attribute/ele_onehot_123.csv', header=None)

    ele = data_ele.values[:, 0]
    attr = data_ele.values[:, 1:]

    dic = dict(zip(ele, attr))

    with open('ele_attr.pkl', 'wb') as f:
        pickle.dump(dic, f)

    print(f"已生成 ele_attr.pkl，共 {len(dic)} 个元素")
    print(f"每个元素的特征维度: {len(list(dic.values())[0])}")

    return dic


if __name__ == "__main__":
    dic = generate_element_attr_dict()
    print(f"H元素的特征示例: {dic['H'][:10]}...")
    print(f"C元素的特征示例: {dic['C'][:10]}...")
