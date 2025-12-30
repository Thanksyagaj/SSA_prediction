#! /bin/bash
set -e

python to_database.py uio66_few_shot_v4
python to_database.py uio66_zero_shot_v4
python replace_precursor_names.py uio66_few_shot_v4 '' merge1  --remove-whitespace
python replace_precursor_names.py uio66_zero_shot_v4 '' merge1  --remove-whitespace
python deal_time.py uio66_few_shot_v4
python deal_time.py uio66_zero_shot_v4
python deal_amount.py uio66_few_shot_v4
python deal_amount.py uio66_zero_shot_v4
python deal_washing.py uio66_few_shot_v4
python deal_washing.py uio66_zero_shot_v4

python select_training_mofs.py uio66_few_shot_v4 uio66_zero_shot_v4
python training_data_preparation2.py uio66_few_shot_v4
python training_data_preparation2.py uio66_zero_shot_v4

python get_synthesis_method.py uio66_few_shot_v4
python get_synthesis_method.py uio66_zero_shot_v4

python data_preparation.py uio66_few_shot_v4
python data_preparation.py uio66_zero_shot_v4
