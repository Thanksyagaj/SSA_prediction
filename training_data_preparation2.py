import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import sys
import os
from dotenv import load_dotenv
load_dotenv()
mysql_path = os.getenv("SQL_URL")

version = sys.argv[1]
merge_version = "merge1"
table_suffix = f"_{merge_version}" if merge_version != "" else ""
subset_and_fingerprint_dir = "subset_and_fingerprint"

DATABASE_URI = f'{mysql_path}/synthethis_condition_{version}'
engine = create_engine(DATABASE_URI)
ssa_data = pd.read_csv(f'txt_SSA.csv', encoding='utf-8')
metal_source = pd.read_sql_table(f'MOF_MetalSource{table_suffix}', engine)
organic_linker = pd.read_sql_table(f'MOF_OrganicLinker{table_suffix}', engine)
solvent = pd.read_sql_table(f'MOF_Solvent{table_suffix}', engine)
modulator = pd.read_sql_table(f'MOF_Modulator{table_suffix}', engine)
container = pd.read_sql_table(f'MOF_Container{table_suffix}', engine)
centrifugal_washing = pd.read_sql_table(f'MOF_CentrifugalWashing{table_suffix}', engine)
fingerprint = pd.read_csv(f"{subset_and_fingerprint_dir}/fingerprint.csv", encoding='utf-8')
synthesis_conditions = pd.read_sql_table('MOF', engine)
synthesis_conditions = synthesis_conditions[
    ["identifier", "reaction_time_value", "reaction_temperature_value", "drying_time_value", "drying_temperature_value"]
]
synthesis_conditions.columns = [
    "mof_identifier", "reaction_time_value", "reaction_temperature_value", "drying_time_value", "drying_temperature_value"
]
mof_list = pd.read_csv(f'{subset_and_fingerprint_dir}/subset.txt', header=None, names=['mof_identifier'], encoding='utf-8')
# mof_list = synthesis_conditions[["mof_identifier"]]
precursor_type_to_name_column = {
    "CentrifugalWashing": "solvent_name"
}
precursor_type_to_amount_column = {
    "CentrifugalWashing": "solvent_amount_value"
}
with open("remove_container_list.txt") as f:
    lines = f.readlines()
    remove_container_names = set([line.strip() for line in lines])

def get_mof_id_has_only_one_precursor(precursor_table:pd.DataFrame, precursor_type:str):
    """Select mof id from precursor table when the mof has only one type of precursor"""
    key_column = precursor_type_to_name_column.get(precursor_type, "precursor_name")
    mof_ids_unique_precursor = set()
    def select_unique_mof_id(group: pd.DataFrame):
        if len(set(group[key_column])) == 1:
            mof_ids_unique_precursor.add(group["mof_identifier"].iloc[0])
    precursor_table.groupby("mof_identifier").apply(select_unique_mof_id)
    return mof_ids_unique_precursor


def get_amount_data_of_selected_precursors(df: pd.DataFrame, precursor_type, precursor_names):
    """
    Get amount feature of one precursor table. 
    Return a table, each line presents a mof, with amount of each selected precursor.
    """
    name_column = precursor_type_to_name_column.get(precursor_type, "precursor_name")
    amount_column = "amount_value"
    def get_amount_data(group: pd.DataFrame):
        """Get amount of each selected precurosrs"""
        amounts = []
        for precursor in precursor_names:
            table_for_one_precursor = group[group[name_column]==precursor]
            if len(table_for_one_precursor) == 0:
                amounts.append(0)
            else:
                amount = table_for_one_precursor[amount_column].sum()
                if amount == 0:
                    amounts.append(-1)
                else:
                    amounts.append(amount)
        return pd.Series(amounts)

    if len(df) == 0:
        return pd.DataFrame(columns=["mof_identifier"] + [f"{precursor_type}_{precursor_names[i]}_amount" for i in range(len(precursor_names))])
    amount_data:pd.DataFrame = df.groupby('mof_identifier', as_index=False).apply(get_amount_data).reset_index()
    amount_data = amount_data.drop(columns=["index"])
    amount_data.columns = ["mof_identifier"] + [f"{precursor_type}_{precursor_names[i]}_amount" for i in range(len(precursor_names))]
    return amount_data

def get_washing_cycles(washing_table: pd.DataFrame, precursor_type: str, precursor_names: list):
    """
    Get washing cycles from washing table.
    Return a table, each line represents a mof, with washing cycles of selected solvent
    """
    name_column = precursor_type_to_name_column.get(precursor_type, "precursor_name")
    amount_column = "cycles_value"
    def get_cycle_data(group: pd.DataFrame):
        cycles = []
        for precursor in precursor_names:
            table_for_one_precursor: pd.DataFrame = group[group[name_column]==precursor]
            if len(table_for_one_precursor) == 0:
                cycles.append(0)
            else:
                amount = table_for_one_precursor[amount_column].sum()
                if amount == 0:
                    cycles.append(-1)
                else:
                    cycles.append(amount)
        return pd.Series(cycles)

    if len(washing_table) == 0:
        return pd.DataFrame(columns=["mof_identifier"] + [f"{precursor_type}_{precursor_names[i]}_cycles" for i in range(len(precursor_names))])
    cycle_data:pd.DataFrame = washing_table.groupby('mof_identifier', as_index=False).apply(get_cycle_data).reset_index()
    cycle_data = cycle_data.drop(columns=["index"])
    cycle_data.columns = ["mof_identifier"] + [f"{precursor_type}_{precursor_names[i]}_cycles" for i in range(len(precursor_names))]
    return cycle_data

def get_container_amount(container_table: pd.DataFrame, remove_container_list):
    valid_mof_ids = []
    def get_container_volumn_data(group: pd.DataFrame):
        if len(set(group["type"]) - set(remove_container_list)) > 0:
            valid_mof_ids.append(group.iloc[0]["mof_identifier"])

        if len(group) > 1:
            return pd.Series([0, np.nan])
        return pd.Series([1, group.iloc[0]["amount_value"]])

    if len(container_table) == 0:
        return set(mof_list["mof_identifier"].tolist()), pd.DataFrame(columns=["mof_identifier"] + ["container_type", "container_volumn"])
    volumn_data:pd.DataFrame = container_table.groupby('mof_identifier', as_index=False)\
        .apply(get_container_volumn_data).reset_index()
    volumn_data = volumn_data.drop(columns=["index"])
    volumn_data.columns = ["mof_identifier"] + ["container_type", "container_volumn"]
    return set(valid_mof_ids), volumn_data

# the valid mof should only have one precursor name of MetalSource, OrganicLinker and Solvent
valid_metal_mofs = set(get_mof_id_has_only_one_precursor(metal_source, "MetalSource"))
valid_organic_mofs = set(get_mof_id_has_only_one_precursor(organic_linker, "OrganicLinker"))
valid_solvent_mofs = set(get_mof_id_has_only_one_precursor(solvent, "Solvent"))

# get the data from each group
metal_agg = get_amount_data_of_selected_precursors(
    metal_source, "MetalSource", list(fingerprint[fingerprint["type"]=="MetalSource"]["precursor_name"])
)
organic_agg = get_amount_data_of_selected_precursors(
    organic_linker, "OrganicLinker", list(fingerprint[fingerprint["type"]=="OrganicLinker"]["precursor_name"])
)
solvent_agg = get_amount_data_of_selected_precursors(
    solvent, "Solvent", list(fingerprint[fingerprint["type"]=="Solvent"]["precursor_name"])
)
modulator_agg = get_amount_data_of_selected_precursors(
    modulator, "Modulator", list(fingerprint[fingerprint["type"]=="Modulator"]["precursor_name"])
)
washing_agg = get_amount_data_of_selected_precursors(
    centrifugal_washing, "CentrifugalWashing", list(fingerprint[fingerprint["type"]=="CentrifugalWashing"]["precursor_name"])
)
washing_cycles = get_washing_cycles(
    centrifugal_washing, "CentrifugalWashing", list(fingerprint[fingerprint["type"]=="CentrifugalWashing"]["precursor_name"])
)
valid_container_mofs, container_volumns = get_container_amount(
    container, remove_container_names
)

# select the ssa and mofs
ssa_data["mof_identifier"] = ssa_data.apply(lambda row:row["txt"][:-4], axis=1)
ssa_data = ssa_data.drop(columns=["txt"])
valid_identifiers = valid_metal_mofs & valid_organic_mofs & valid_solvent_mofs# & valid_container_mofs
mof_list = mof_list[mof_list["mof_identifier"].isin(valid_identifiers)]

# combine the generated data
features = mof_list.merge(metal_agg, on='mof_identifier', how='left')\
    .merge(organic_agg, on='mof_identifier', how='left')\
    .merge(solvent_agg, on='mof_identifier', how='left')\
    .merge(modulator_agg, on='mof_identifier', how='left')\
    .merge(washing_agg, on='mof_identifier', how='left')\
    .merge(washing_cycles, on='mof_identifier', how='left')\
    .merge(container_volumns, on='mof_identifier', how='left')\
    .merge(synthesis_conditions, on='mof_identifier', how='left')\
    .merge(ssa_data, on="mof_identifier", how="left")

# name_columns = [column for column in features.columns if "_name" in column]
# features[name_columns] = features[name_columns].fillna(-1)
# features[name_columns] = features[name_columns].astype(int)
amount_columns = [column for column in features.columns if "_amount" in column]
features[amount_columns] = features[amount_columns].fillna(0)

# precursor_df = pd.concat([metal_top_df, organic_top_df, solvent_top_df, modulator_top_df])
features.to_csv(f"{version}/merged_features.csv", index=False)
