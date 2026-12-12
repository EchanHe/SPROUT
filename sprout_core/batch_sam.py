import sys

import sprout_core.config_core as config_core
import sprout_core.sprout_core as sprout_core

from sprout_core.sam_predict import sam_predict

def run_batch_sam(file_path):
    yaml_config, df, results_path = config_core.read_batch(file_path)

    sprout_core.check_tiff_files(df['img_path'])
    sprout_core.check_tiff_files(df['seg_path'])

    def run_row(row):
        config = config_core.merge_row_and_yaml_no_conflict(row, yaml_config)
        optional_params = config_core.validate_input_yaml(config, config_core.input_val_sam_run)

        _, log_dict =sam_predict(
            img_path=config['img_path'],
            seg_path=config['seg_path'],
            output_folder=config['output_folder'],
            output_filename=optional_params['output_filename'],
            n_points_per_class=optional_params['n_points_per_class'],
            prompt_type=optional_params['prompt_type'],
            sample_neg_each_class=optional_params['sample_neg_each_class'],
            negative_points=optional_params['negative_points'],
            per_cls_mode=optional_params['per_cls_mode'],
            which_sam=optional_params['which_sam'],
            sam_checkpoint=optional_params['sam_checkpoint'],
            sam_model_type=optional_params['sam_model_type'],
            sam2_checkpoint=optional_params['sam2_checkpoint'],
            sam2_model_cfg=optional_params['sam2_model_cfg'],
            sample_method= optional_params['sample_method'],
            custom_checkpoint=optional_params['custom_checkpoint'])
        return {'output_folder': log_dict['output_folder']}

    config_core.run_batch_rows(df, results_path, run_row)

if __name__ == "__main__":
    # Get the file path from the first command-line argument or use the default
    if len(sys.argv) > 1:
        print(f"Reading config file from command-line argument: {sys.argv[1]}")
        file_path = sys.argv[1]
    else:
        print("No config file specified in arguments. Using default: ./template/batch_sam.yaml")
        file_path = './template/batch_sam.yaml'
        
    run_batch_sam(file_path)