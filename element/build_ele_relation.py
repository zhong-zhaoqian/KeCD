"""
生成元素关系知识字典 (ele_rela.pkl)

功能：将元素关系知识CSV转换为pickle字典格式
输入：element/element_relation_new_add/element_one_hot_new_1216.csv
输出：ele_rela.pkl
"""

import pickle
import pandas as pd


def generate_element_rela_dict():
    """生成元素关系知识字典"""
    data_ele = pd.read_csv('element/element_relation_new_add/element_one_hot_new_1216.csv', header=None)

    ele = data_ele.values[:, 0]
    rela = data_ele.values[:, 1:]

    dic = dict(zip(ele, rela))

    with open('ele_rela.pkl', 'wb') as f:
        pickle.dump(dic, f)

    print(f"已生成 ele_rela.pkl，共 {len(dic)} 个元素")
    print(f"每个元素的特征维度: {len(list(dic.values())[0])}")

    return dic


if __name__ == "__main__":
    dic = generate_element_rela_dict()
    print(f"H元素的特征示例: {dic['H'][:10]}...")
    print(f"C元素的特征示例: {dic['C'][:10]}...")
