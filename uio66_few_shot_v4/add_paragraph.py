import pandas as pd
import json

# 读取 CSV 文件
csv_path = "model_input_new_data_filter_container_v2.csv"
df = pd.read_csv(csv_path)

# 读取 JSON 文件
json_path = "extraction_result.json"
with open(json_path, 'r', encoding='utf-8') as f:
    json_data = json.load(f)

# 构建 identifier 到 pragraph 和 container_type 的映射
id_to_pragraph = {}
id_to_container_type = {}

for item in json_data:
    identifier = item.get("identifier")
    paragraph = item.get("paragraph")  # 你这次给的字段是 paragraph，不是 pragraph
    container_type = None

    # 尝试从 replaced_result[0]["Container"][0]["type"] 获取
    replaced_list = item.get("replaced_result", [])
    if isinstance(replaced_list, list) and len(replaced_list) > 0:
        container_list = replaced_list[0].get("Container", [])
        if isinstance(container_list, list) and len(container_list) > 0:
            container_type = container_list[0].get("type")

    # 若未获取成功，退回原始 Container 字段
    if not container_type:
        container_list = item.get("Container", [])
        if isinstance(container_list, list) and len(container_list) > 0:
            container_type = container_list[0].get("type")

    id_to_pragraph[identifier] = paragraph
    id_to_container_type[identifier] = container_type

# 映射回 DataFrame
df["paragraph"] = df["mof_identifier"].map(id_to_pragraph)
df["container_type"] = df["mof_identifier"].map(id_to_container_type)

# 只保留三列
df_filtered = df[["mof_identifier", "paragraph", "container_type"]]

# 保存结果
df_filtered.to_csv("model_input_filter.csv", index=False)
