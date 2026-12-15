import csv

with open('data/muv.csv', 'r') as infile, open('data/muv.csv', 'w', newline='') as outfile:
    reader = csv.reader(infile)
    writer = csv.writer(outfile)

    # 处理标题行
    headers = next(reader)
    new_headers = ['smiles'] + headers[:-1]  # 移动smiles到第一位，其余列保持顺序
    writer.writerow(new_headers)

    # 处理数据行
    for row in reader:
        if not row:  # 跳过空行
            continue
        new_row = [row[-1]] + row[:-1]  # 最后一个元素移到最前
        writer.writerow(new_row)