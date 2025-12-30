

import pandas as pd
import json

# 读取 CSV 文件
csv_path = "uio66_few_shot_v4/model_input_new_data_remain_container_v2.csv"
df = pd.read_csv(csv_path)

# 读取 JSON 文件
json_path = "uio66_few_shot_v4/extraction_result.json"
with open(json_path, 'r', encoding='utf-8') as f:
    json_data = json.load(f)

# 构建 identifier 到 pragraph 和 container_type 的映射
id_to_paragraph = {}
id_to_container_type = {}

for item in json_data:
    identifier = item.get("identifier")
    paragraph = item.get("paragraph")

    container_type = None

    # 尝试从 replaced_result.Container[0].type 获取
    replaced = item.get("replaced_result", {})
    if isinstance(replaced, dict):
        container_list = replaced.get("Container", [])
        if isinstance(container_list, list) and len(container_list) > 0:
            container_type = container_list[0].get("type")

    # 如果没有，从原始 Container[0].type 获取
    if not container_type:
        container_list = item.get("Container", [])
        if isinstance(container_list, list) and len(container_list) > 0:
            container_type = container_list[0].get("type")

    id_to_paragraph[identifier] = paragraph
    id_to_container_type[identifier] = container_type

# 增加两列：pragraph 和 container_type
df["paragraph"] = df["mof_identifier"].map(id_to_paragraph)
df["container_type"] = df["mof_identifier"].map(id_to_container_type)

# 保留三列
df_filtered = df[["mof_identifier", "paragraph", "container_type"]]

# 保存结果
df_filtered.to_csv("uio66_few_shot_v4/model_input_with_paragraph_remain.csv", index=False)
