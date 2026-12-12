import tifffile
import os,sys

import sprout_core.config_core as config_core
import sprout_core.sprout_core as sprout_core
from pathlib import Path

from sprout_core.nninteractive_predict import nninter_main, parse_point_config, parse_scribble_config
from torch.cuda import is_available as torch_cuda_is_available

def run_batch_nninteractive(file_path):
    yaml_config, df, results_path = config_core.read_batch(file_path)

    sprout_core.check_tiff_files(df['img_path'])
    sprout_core.check_tiff_files(df['seg_path'])

    def run_row(row):
        config = config_core.merge_row_and_yaml_no_conflict(row, yaml_config)
        optional_params = config_core.validate_input_yaml(config, config_core.input_val_nninteractive_run)
        
        # Derive some parameters for nninter_main()
        
        # use filename as the outfolder's subfolder
        per_file_output_folder = os.path.join(config['output_folder'], Path(config['img_path']).stem)
        config_core.warn_earlier_results(per_file_output_folder)
        config_core.save_used_config(per_file_output_folder, config_core.used_config(
            {**config, **optional_params}, config_core.input_val_nninteractive_run), "--prompt --nninteractive")

        point_config = parse_point_config(optional_params)
        
        scribble_config = parse_scribble_config(optional_params)



        device = optional_params['device']
        if device.startswith('cuda') and not torch_cuda_is_available():
            print("[WARNING] CUDA not available, switching to CPU")
            device = 'cpu'

        nn_output = nninter_main(
            model_path=config['model_path'],
            img_path=config['img_path'],
            seg_path=config['seg_path'],
            device=device,
            prompt_type=config['prompt_type'],
            init_seg_path=optional_params.get('init_seg_path', None),
            point_config=point_config,
            scribble_config=scribble_config,
            output_folder=per_file_output_folder,
            return_per_class_masks=optional_params['return_per_class_masks'],
            save_prob_maps=optional_params.get('save_prob_maps', False),
            do_autozoom=optional_params.get('do_autozoom', True),
            seed_roi=optional_params.get('seed_roi', "off"),
            seed_roi_margin=optional_params.get('seed_roi_margin', 32),
            seed_roi_margin_unit=optional_params.get('seed_roi_margin_unit', "voxel"),
            seed=optional_params['seed']
        )
        if len(nn_output) == 3:
            total_mask, _, log_dict = nn_output

        elif len(nn_output) == 2:
            total_mask, log_dict = nn_output
        output_path = Path(config['output_folder']) / f"{Path(config['img_path']).stem}_segmentation.tif"
        tifffile.imwrite(output_path, total_mask , compression='zlib')
        return {'output_folder': log_dict['output_folder']}

    config_core.run_batch_rows(df, results_path, run_row)

if __name__ == "__main__":
    # Get the file path from the first command-line argument or use the default
    if len(sys.argv) > 1:
        print(f"Reading config file from command-line argument: {sys.argv[1]}")
        file_path = sys.argv[1]
    else:
        print("No config file specified in arguments. Using default: ./template/batch_sam.yaml")
        file_path = './template/batch_nninteractive.yaml'
        
    run_batch_nninteractive(file_path)