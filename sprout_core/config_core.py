import yaml
import json
import os
import psutil
import shutil
import traceback

import pandas as pd
import numpy as np
import tifffile as tiff
from datetime import datetime
from skimage.filters import threshold_otsu
import ast  # safer than eval

from tifffile import imread


support_footprints =['ball','cube',
                     'ball_XY','ball_XZ','ball_YZ',
                     'X','Y','Z',
                     '2XZ_1Y','2XY_1Z','2YZ_1X']

support_footprints_2d = ['ball', 'cube' ,'disk' , 'square', 'X', 'Y']

def valid_boundary(boundary):    
    if boundary.ndim not in [2, 3]:
        raise ValueError(f"Boundary must be 2D or 3D, got {boundary.ndim}D.")
    # check if boundary is True or false or just two value (0 or others)
    if not np.issubdtype(boundary.dtype, np.bool_):
        if not (np.issubdtype(boundary.dtype, np.integer) or boundary.dtype == np.uint8):
            raise ValueError(f"Boundary must be boolean or integer type, got {boundary.dtype}.")
        # check if boundary only have two values
        unique_values = np.unique(boundary)
        if len(unique_values) != 2:
            raise ValueError(f"Boundary must have only two values, got {unique_values}.")
    return True
def valid_input_data(img, seg=None, boundary=None):
    """
    Validate that input image, segmentation, and boundary arrays match in shape and format.

    Parameters
    ----------
    img : np.ndarray
        Input 2D or 3D grayscale image.
    seg : np.ndarray, optional
        Optional segmentation mask. Must match shape of `img`.
    boundary : np.ndarray, optional
        Optional binary boundary mask. Must be same shape as `img` and either boolean or two-valued (e.g., 0 and 1).

    Raises
    ------
    ValueError
        If inputs are not 2D/3D, shapes do not match, or types are invalid.
    """
    
    # check if img only have one channel
    if img.ndim not in [2, 3]:
        raise ValueError(f"Image must be 2D or 3D, got {img.ndim}D.")
    # if seg is provided, check if it has the same shape as img
    if seg is not None:
        # check if seg have the same number of channels as img
        if seg.ndim not in [2, 3]:
            raise ValueError(f"Segmentation must be 2D or 3D, got {seg.ndim}D.")
        if img.shape != seg.shape:
            raise ValueError(f"Image and segmentation must have the same shape, got {img.shape} and {seg.shape}.")
    # if boundary is provided, check if it has the same shape as img
    if boundary is not None:
        valid_boundary(boundary)

        if img.shape != boundary.shape:
            raise ValueError(f"Image and boundary must have the same shape, got {img.shape} and {boundary.shape}.")

def check_and_load_data(array, path, name, must_exist=True):
    """
    Load image data from file or return provided array, ensuring only one input source is used.

    Parameters
    ----------
    array : np.ndarray or None
        Directly provided image or mask array.
    path : str or None
        Path to the image or mask file.
    name : str
        Name identifier for error messages.
    must_exist : bool, default=True
        If True, raise error if both `array` and `path` are None.

    Returns
    -------
    np.ndarray
        Loaded or passed-in array.

    Raises
    ------
    ValueError
        If both `array` and `path` are provided or neither is available when `must_exist` is True.
    """
    if array is not None and path is not None:
        raise ValueError(f"Both {name} and {name}_path provided; only one is allowed.")
    if array is None and path is None and must_exist:
        raise ValueError(f"Either {name} or {name}_path must be provided.")
    if array is not None and path is None:
        return array
    if path is not None:
        return imread(path)
    return array

def check_and_cast_boundary(boundary):
    """
    Cast a 2-valued or boolean array into a binary mask (True/False).

    Parameters
    ----------
    boundary : np.ndarray or None
        Boundary mask array with dtype of bool or 2-valued uint8.

    Returns
    -------
    np.ndarray or None
        Boolean mask array, or None if input was None.

    Raises
    ------
    ValueError
        If the boundary is not a valid binary or boolean array.
    """
    if boundary is None:
        # print("No boundary provided, returning None.")
        return None
    
    # Check if the boundary is a matrix with only True and False
    if isinstance(boundary, np.ndarray) and np.issubdtype(boundary.dtype, np.bool_):
        # print("Boundary is a valid True/False matrix.")
        return boundary  # No changes needed

    # Integer / float arrays without NaN: the same rule as below from min / max /
    # count_nonzero, without sorting the whole array (np.unique, twice)
    if isinstance(boundary, np.ndarray) and boundary.dtype.kind in 'iuf' and boundary.size:
        lo, hi = boundary.min(), boundary.max()
        if not (np.isnan(lo) or np.isnan(hi)):
            # two values, one of them 0: lo == 0 < hi or lo < hi == 0, and every
            # non-zero voxel holds the other one
            other = hi if lo == 0 else lo if hi == 0 else None
            if other is not None and other != 0 and \
                    np.count_nonzero(boundary == other) == np.count_nonzero(boundary):
                return boundary != 0
            raise ValueError("Boundary is not supported. It must be a True/False matrix or have two values (0 and other).")

    # Check if the boundary has only two values: 0 and another value
    if isinstance(boundary, np.ndarray) and len(np.unique(boundary)) == 2:
        unique_values = np.unique(boundary)
        if 0 in unique_values:
            # print("Boundary has two values: 0 and another. Casting to True/False.")
            # Cast to True/False: replace 0 with False and others with True
            return boundary != 0
        else:
            raise ValueError("Boundary is not supported. It must be a True/False matrix or have two values (0 and other).")
    
    # If neither condition is met, raise an error
    else:
        raise ValueError("Boundary is not supported. It must be a True/False matrix or have two values (0 and other).")



def check_and_assign_segment_list(segments, init_segments,  last_segments, erosion_steps =None, n_threhsolds=None):
    """
    Generate a list of segment counts per step, supporting flexible control for adaptive seed.
    For both adaptive erosion and adaptive threshold modes.
    
    Parameters
    ----------
    segments : int or list of int
        Number of connected components to retain. Can be fixed or step-specific.
    init_segments : int or None
        Custom number for the first step. Ignored if `segments` is a list.
    last_segments : int or None
        Custom number for the last step. Ignored if `segments` is a list.
    erosion_steps : int, optional
        Number of erosion steps. Mutually exclusive with `n_threhsolds`.
    n_threhsolds : int, optional
        Number of thresholds. Mutually exclusive with `erosion_steps`.

    Returns
    -------
    list of int
        List of segment counts for each step.

    Raises
    ------
    ValueError
        If configuration is ambiguous or inconsistent.
    ValueError
        If length of `segments` list does not match expected length.
        Erosion steps + 2 in adaptive erosion mode, or n_threhsolds + 1 in adaptive threshold mode.
    TypeError
        If `segments` is neither int nor list.
    """    
    # Assert that only one of erosion_steps or n_threhsolds can be not None
    if (erosion_steps is not None) and (n_threhsolds is not None):
        raise ValueError("Only one of 'erosion_steps' or 'n_threhsolds' can be not None.")
    if erosion_steps is not None:
        length = erosion_steps +2
    else:
        length = n_threhsolds +1
    
    
    # Handle segments parameter flexibly
    if isinstance(segments, int):
        segments_list = [segments] * length

        if init_segments is not None:
            segments_list[0] = init_segments

        if last_segments is not None:
            segments_list[-1] = last_segments

    elif isinstance(segments, list):
        if init_segments is not None or last_segments is not None:
            raise ValueError(
                "When 'segments' is a list, please do not use 'init_segments' or 'last_segments' to avoid ambiguity."
            )
        if len(segments) != length:
            raise ValueError(
                f"If 'segments' is a list, its length must be erosion_steps +2 in adaptive erosion mode, or n_threhsolds +1 in adaptive threshold mode."
            )
        segments_list = segments
    else:
        raise TypeError("'segments' must be either an int or a list of ints.")

    return segments_list
    
def check_and_assign_base_name(base_name, img_path, default_base_name):
    """
    Determine a base name for output files from input name or fallback.

    Parameters
    ----------
    base_name : str or None
        Optional name to use.
    img_path : str or None
        Path to input image file.
    default_base_name : str
        Fallback name if none is found.

    Returns
    -------
    str
        Selected base name.
    """
    if base_name is None:
        if img_path is None:
            base_name = default_base_name
        else:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
    return base_name

def _threshold_value(value):
    """A threshold as it is meant: 100.0 is 100, 0.5 stays 0.5 (a float image)."""
    return int(value) if float(value).is_integer() else float(value)


def check_and_assign_threshold(threshold, upper_threshold):
    """
    Validate a single threshold pair. Whole numbers become integers.
    Used in adaptive erosion mode.

    Parameters
    ----------
    threshold : int, float, or list of int
        Lower threshold value or list with one element.
    upper_threshold : int, float, or list of int, optional
        Optional upper threshold for range.

    Returns
    -------
    tuple of int or None
        (threshold, upper_threshold)

    Raises
    ------
    ValueError
        For invalid input types or threshold logic.
    """
    
    
    if isinstance(threshold, list):
        assert len(threshold) == 1, "If threshold is a list, it must have only one element."
        threshold = threshold[0]
    elif isinstance(threshold, float):
        threshold = _threshold_value(threshold)
    elif isinstance(threshold, int):
        threshold = int(threshold)
    else:
        raise ValueError(f"Invalid type for threshold: {type(threshold)}. Must be int, float, or list.")
    
    if upper_threshold is None:
        upper_threshold = None 
    elif isinstance(upper_threshold, list):
        assert len(upper_threshold) == 1, "If threshold is a list, it must have only one element."
        upper_threshold = upper_threshold[0]
    elif isinstance(upper_threshold, float):
        upper_threshold = _threshold_value(upper_threshold) 
    elif isinstance(upper_threshold, int):
        upper_threshold = int(upper_threshold)
    else:
        raise ValueError(f"Invalid type for upper_threshold: {type(upper_threshold)}. Must be int, float, or list.")

    if upper_threshold is not None and upper_threshold < threshold:
        raise ValueError(f"Upper threshold must be greater than the threshold. Found threshold={threshold} and upper_threshold={upper_threshold}.")
    return threshold, upper_threshold

def check_and_assign_thresholds(thresholds, upper_thresholds, reverse=False, check_order=True):
    """
    Validate and standardize lists of thresholds and upper thresholds.

    Parameters
    ----------
    thresholds : int, float, or list of int
        Lower threshold(s).
    upper_thresholds : int, float, list of int, or None
        Upper threshold(s). Can be None.
    reverse : bool, default=False
        Whether to check that thresholds are decreasing instead of increasing.
    check_order : bool, default=True
        Whether to check the order of the thresholds at all. False where every
        threshold is used on its own (make_seeds): any order works there.

    Returns
    -------
    tuple of list[int], list[int or None]
        Processed thresholds and upper thresholds.

    Raises
    ------
    ValueError
        If type or ordering constraints are violated.
    TODO
    """
    if isinstance(thresholds, int):
        thresholds = [thresholds]
    elif isinstance(thresholds, float):
        thresholds = [_threshold_value(thresholds)]
    elif isinstance(thresholds, list):
        thresholds = [_threshold_value(t) for t in thresholds]
    else:
        raise ValueError(f"Invalid type for thresholds: {type(thresholds)}. Must be int, float, or list.")

    if upper_thresholds is None:
        upper_thresholds = [None] * len(thresholds)
    elif isinstance(upper_thresholds, int):
        upper_thresholds = [upper_thresholds]
    elif isinstance(upper_thresholds, float):
        upper_thresholds = [_threshold_value(upper_thresholds)]
    elif isinstance(upper_thresholds, list):
        upper_thresholds = [_threshold_value(t) for t in upper_thresholds]
    else:
        raise ValueError(f"Invalid type for upper_thresholds: {type(upper_thresholds)}. Must be int, float, or list.")

    if len(upper_thresholds) != len(thresholds):
        raise ValueError("Length of upper_thresholds must match length of thresholds.")
    
    # Ensure each upper_threshold is greater than the corresponding threshold
    # Only check if upper_thresholds is not all None
    if not all(up is None for up in upper_thresholds):
        for i, (th, up) in enumerate(zip(thresholds, upper_thresholds)):
            if up is not None and up < th:
                raise ValueError(f"Each upper_threshold must be greater than its corresponding threshold. Found thresholds[{i}]={th} and upper_thresholds[{i}]={up}.")
    
    if check_order and reverse:
        # Ensure thresholds are equal or strictly decreasing
        if any(thresholds[i+1] > thresholds[i] for i in range(len(thresholds)-1)):
            raise ValueError("Thresholds must be equal or strictly decreasing.")
        
        # upper_thresholds must be non-decreasing (widens together with lower going down)
        if not all(up is None for up in upper_thresholds):
            filtered_upper = [up for up in upper_thresholds if up is not None]
            if any(filtered_upper[i] > filtered_upper[i+1] for i in range(len(filtered_upper)-1)):
                raise ValueError("Upper thresholds must be equal or strictly increasing (ignoring None values).")
        # Each (lower, upper) pair must be coherent: lower <= upper
        for i, (lo, up) in enumerate(zip(thresholds, upper_thresholds)):
            if up is not None and lo > up:
                raise ValueError(
                    f"Each threshold must be <= its upper_threshold. "
                    f"Found thresholds[{i}]={lo} > upper_thresholds[{i}]={up}."
                )
    elif check_order:
        # Ensure thresholds are equal or strictly increasing
        if any(thresholds[i] > thresholds[i+1] for i in range(len(thresholds)-1)):
            raise ValueError("Thresholds must be equal or strictly increasing.")
        
        # Ensure upper_thresholds are equal or strictly increasing, but only if not all None
        if not all(up is None for up in upper_thresholds):
            filtered_upper = [up for up in upper_thresholds if up is not None]
            if any(filtered_upper[i+1] > filtered_upper[i] for i in range(len(filtered_upper)-1)):
                raise ValueError("Upper thresholds must be equal or strictly decreasing (ignoring None values).")
    
    
    return thresholds, upper_thresholds

def check_and_assign_footprint(footprints, erosion_steps , with_folder_name=False):
    # TODO check docstring
    # TODO add support for 2D footprints
    """
    Validate and construct a list of erosion footprints.

    Parameters
    ----------
    footprints : str or list of str
        Either a single named footprint or a list for each erosion step.
    erosion_steps : int
        Number of erosion steps.
    with_folder_name : bool, default=False
        If True, also return a folder name: the footprint, or "custom_footprints" for a list of
        different ones.

    Returns
    -------
    list of str or (list of str, str)
        List of footprint names. If `with_folder_name`, also returns folder name.

    Raises
    ------
    ValueError
        If footprint is not valid or list length does not match erosion steps.
    """
    if footprints is None:
        footprints = "ball"
    
    if isinstance(footprints, str):

        assert footprints in support_footprints, f"footprint {footprints} is invalid, use supported footprints"
        footprint_list = [footprints]*erosion_steps
        if with_folder_name:
            folders = footprints
        
    elif isinstance(footprints, list):
        assert len(footprints) ==erosion_steps, "If input_footprints is a list, it must have the same length as erosion_steps"
        
        check_support_footprint = [footprint in support_footprints for footprint in footprints]
        if not np.all(check_support_footprint):
            raise ValueError(f"footprint {footprints} is invalid, use supported footprints")
        if with_folder_name:        # one footprint at every step: its name, as when it is given as a string
            folders = footprints[0] if len(set(footprints)) == 1 else "custom_footprints"
        
        footprint_list = footprints
    else:
        raise ValueError(f"Can't set the footprint list with the input footprint {footprints} ")
    
    if with_folder_name:
        return footprint_list , folders
    else:
        return footprint_list
# Function to recursively create global variables from the config dictionary
def load_config_yaml(config, parent_key=''):
    for key, value in config.items():
        if isinstance(value, dict):
            load_config_yaml(value, parent_key='')
        else:
            globals()[parent_key + key] = value
            

# Define a function to read the configuration and set variables dynamically
def load_config_json(file_path):
    with open(file_path, 'r') as config_file:
        config = json.load(config_file)

    # Dynamically set variables in the global namespace
 
    for key, value in config.items():
        globals()[key] = value
 
 
def write_json(filename, args_dict):
    """
    Write dictionary data to a JSON file, appending it if the file exists.
    Use to write seed generation log.
    Args:
        filename (str): Path to the JSON file.
        args_dict (dict): Data to be written to the file.
    """    
    # Check if the file exists and load existing data
    if os.path.exists(filename):
        with open(filename, 'r') as jsonfile:
            results = json.load(jsonfile)
    else:
        results = []
    
    results.append(args_dict)
    
    # Write the results to the JSON file
    with open(filename, 'w') as jsonfile:
        json.dump(results, jsonfile, indent=4)

USED_CONFIG = "used_config.yaml"


def _plain(value):
    """A value YAML can write and read back: numpy and tuples become plain Python."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def used_config(values, rules, renames=None):
    """The parameters of a run as a config: every key of `rules` (not the unused ones), from `values` or its default.

    An input given as an array (napari) has no path: its *_path key is null.
    `renames` maps a function's argument names to YAML keys (threshold -> thresholds).
    """
    values = {(renames or {}).get(k, k): v for k, v in values.items()}
    return {k: _plain(values[k]) if k in values else rule.get("default") for k, rule in rules.items()
            if not rule.get("unused")}


def save_used_config(folder, config, command=None):
    """Write used_config.yaml into the result folder: the record of how this result was made."""
    from sprout_core import __version__
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, USED_CONFIG)
    run = f" As a config: sprout {command} --config {USED_CONFIG}" if command else ""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# SPROUT {__version__}, {datetime.now():%Y-%m-%d %H:%M}.{run}\n")
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    return path


def batch_results_path(output_folder, csv_path):
    """The table of a batch run, one row per image: <output_folder>/<csv name>_results.csv."""
    os.makedirs(output_folder, exist_ok=True)
    return os.path.join(output_folder, os.path.splitext(os.path.basename(csv_path))[0] + "_results.csv")


def load_yaml(file_path):
    """A YAML config as a dict. UTF-8 (as used_config.yaml is written); else the encoding of this computer."""
    try:
        with open(file_path, 'r', encoding='utf-8-sig') as f:
            return yaml.safe_load(f)
    except UnicodeDecodeError:
        with open(file_path, 'r') as f:
            return yaml.safe_load(f)


def read_batch(file_path):
    """A batch YAML and its CSV: (the YAML config without csv_path, the table, the results table path)."""
    print(f"processing config the file {file_path}")
    yaml_config = load_yaml(file_path)
    print("Config for pipeline")
    for key, value in yaml_config.items():
        print(f"\t{key}: {value}")
    csv_path = yaml_config.pop("csv_path")
    df = pd.read_csv(csv_path)
    return yaml_config, df, batch_table_path(yaml_config, df, csv_path)


def batch_table_path(yaml_config, df, csv_path):
    """The results table of a batch: in the YAML output_folder, or else in the first row's."""
    output_folder = yaml_config.get("output_folder")
    if not output_folder and "output_folder" in df and df["output_folder"].notna().any():
        output_folder = df["output_folder"].dropna().iloc[0]
    if not output_folder:
        raise ValueError("'output_folder' is missing: set it in the YAML or in the CSV.")
    return batch_results_path(output_folder, csv_path)


def run_batch_rows(df, results_path, run_row):
    """Run run_row(row) on every row of a batch table; run_row returns {column: value} for its row.

    A row that fails (a wrong value in its config too) is printed with its traceback and written
    to its 'error' cell, and the next row runs. The table is saved after every row, so a batch
    stopped halfway keeps the rows it did.
    """
    rows = list(df.iterrows())          # the result columns written below are not read back as config
    failed = []
    for index, row in rows:
        name = row.get("img_path", f"row {index}")
        try:
            for column, value in (run_row(dict(row)) or {}).items():
                df.loc[index, column] = value
        except Exception as e:
            print(f"Error occurs when processing {name}: {e}")
            traceback.print_exc()
            df.loc[index, "error"] = str(e)
            failed.append(name)
        df.to_csv(results_path, index=False)

    print(f"\nBatch done: {len(rows) - len(failed)} of {len(rows)} succeeded, {len(failed)} failed.")
    for name in failed:
        print(f"    failed: {name}")
    print(f"Results table: {results_path}")
    return df


def warn_earlier_results(folder):
    """Results of an earlier run in this folder are overwritten: say so."""
    if os.path.isdir(folder) and any(os.scandir(folder)):
        print(f"[WARNING] {folder} has results of an earlier run: files of the same name are overwritten. "
              "Another output_folder keeps them.")

def check_file_extension(file_path):
    # Get the file extension
    _, extension = os.path.splitext(file_path)
    
    # Check if the extension is either .json, .yaml, or .yml
    if extension.lower() in ['.json', '.yaml', '.yml']:
        return True
    else:
        return False




###############


RENAMED = {"min_area": "min_size", "save_intermediate": "save_every_iter"}    # sweep keys before 1.1.0
# key: (the value that is what SPROUT does now, why it is gone). 1.1.0's sweep template had connectivity: 3
REMOVED = {"connectivity": (3, "regions that touch at a corner are one region, as everywhere in SPROUT")}
# The Seeds methods of napari and the command that runs each. Export YAML of napari writes the name as `seed_method`
SEED_METHODS = {"Original": "seeds", "Adaptive (Erosion)": "adaptive_seed", "Adaptive (Thresholds)": "adaptive_seed",
                "Sweep (Erosion)": "sweep_adaptive", "Sweep (Thresholds)": "sweep_adaptive"}


def _seed_method(command):
    """The rule of `seed_method` in the config of one command: checked against the command, then not used."""
    return {"type": str, "required": False, "default": None, "command": command,
            "unused": "the command sets the method",
            "description": "The method's name in napari; written by its Export YAML."}


class ConfigError(ValueError):
    """A config that cannot run; the message lists what to change."""


def validate_input_yaml(config, rules):
    errors = []
    optional_values = {}

    for key in config:
        if key in RENAMED and key not in rules:
            errors.append(f"'{key}' is now '{RENAMED[key]}'.")
        elif key in REMOVED and key not in rules:
            same, why = REMOVED[key]
            if config[key] == same:
                print(f"[NOTE] '{key}' is no longer used: {why}. {key}: {same} gave the same; the line can go.")
            else:
                errors.append(f"'{key}' is no longer used: {why}.")
        elif key == "seed_method" and key in rules:          # an Export YAML of napari is for one command
            command = SEED_METHODS.get(config[key])
            if command is None:
                errors.append(f"'seed_method' must be one of {list(SEED_METHODS)}, got {config[key]!r}.")
            elif command != rules[key]["command"]:
                errors.append(f"seed_method '{config[key]}' runs with sprout --{command}, "
                              f"not --{rules[key]['command']}.")
        elif rules.get(key, {}).get("unused"):
            print(f"[NOTE] '{key}' is not used: {rules[key]['unused']}.")
        elif key not in rules:
            errors.append(f"Unsupported parameter '{key}' in input config.")

    for param, rule in rules.items():
        if rule.get("unused"):                  # accepted from an older config, not checked or passed on
            continue
        # Check if required parameters are present
        if rule.get("required", False) and param not in config:
            errors.append(f"Missing required parameter: '{param}' ({rule['description']})")
            continue  # Skip further checks for missing params
        if not(rule.get("required", False)):
            optional_values[param] = config.get(param, rule.get("default"))    
        
        if rule.get("either", False):
            either_keys = rule['either']
            either_matches = sum(1 for either_key in either_keys if either_key in config)
            if either_matches!=1:
                errors.append(f"Only one value from {either_keys} can be included in the yaml")
        
        # Use default value if not provided
        value = config.get(param, rule.get("default"))
        
        # Try parsing if rule expects a list but input is string
        if isinstance(value, str) and ((isinstance(rule["type"], str) and rule["type"]== list) or (isinstance(rule["type"], tuple) and  list in rule["type"])):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, list):
                    value = parsed
                    config[param] = value
                    if param in optional_values:
                        optional_values[param] = value

            except Exception as e:
                pass
        
        
        # More threads than cores gain nothing: a template must still run on a small machine
        if param == "num_threads" and isinstance(value, int) and "max" in rule and value > rule["max"]:
            print(f"[WARNING] num_threads {value} is above the {rule['max']} CPU cores: using {rule['max']}.")
            value = rule["max"]
            config[param] = value
            if param in optional_values:
                optional_values[param] = value

        # A CSV column with a blank cell is read as float: an int 5 arrives as 5.0
        if rule["type"] is int and isinstance(value, float) and value.is_integer():
            value = int(value)
            config[param] = value
            if param in optional_values:
                optional_values[param] = value

        if rule.get("required", False) or (not(rule.get("required", False)) and (value is not None)):
            # Check data type
            if not (isinstance(value, rule["type"])):
                # if rule["type"] is a tuple, check if value is in any of the types
                if isinstance(rule["type"], tuple):
                    if not any(isinstance(value, t) for t in rule["type"]):
                        errors.append(f"Parameter '{param}' should be one of types {', '.join([t.__name__ for t in rule['type']])}, got {type(value).__name__}.")
                        continue
                else:
                    errors.append(f"Parameter '{param}' should be of type {rule['type'].__name__}, got {type(value).__name__}.")
                continue

            if isinstance(value, list) and "min_length" in rule and len(value) < rule["min_length"]:
                errors.append(f"Parameter '{param}' needs at least {rule['min_length']} value(s), got {value}.")

            # If list, check exact length (only for rules with "length", e.g. one value per axis)
            if isinstance(value, list) and "length" in rule and len(value) != rule["length"]:
                errors.append(f"Parameter '{param}' must be a single value or a list of {rule['length']} values, got {value}.")

            # If list, check subtype
            if isinstance(value, list) and "subtype" in rule:
                if not all(isinstance(item, rule["subtype"]) for item in value):
                    errors.append(f"All elements in '{param}': {value} must be of type {rule['subtype']}.")
                else:
                    for item in value:
                        # Check min/max constraints for list value
                        if "min" in rule and item < rule["min"]:
                            errors.append(f"Parameter '{param}' must have all values >= {rule['min']}, got {item} in {value}.")
                        if "max" in rule and item > rule["max"]:
                            errors.append(f"Parameter '{param}' must have all values <= {rule['max']}, got {item} in {value}.")
            else:
                # Check min/max constraints for non list value
                if "min" in rule and value < rule["min"]:
                    errors.append(f"Parameter '{param}' must be >= {rule['min']}, got {value}.")
                if "max" in rule and value > rule["max"]:
                    errors.append(f"Parameter '{param}' must be <= {rule['max']}, got {value}.")
                
            # Check choices for categorical variables
            if "choices" in rule and value not in rule["choices"]:
                errors.append(f"Parameter '{param}' must be one of {rule['choices']}, got '{value}'.")
            if rule.get("check_exist", False):
                if 'workspace' in rules and 'workspace' in config:
                    value = os.path.join(config['workspace'] , value)
                if not os.path.exists(value):
                    errors.append(f"Parameter '{param}' points to a non-existing path: {value}")
            # Check file extension if specified
            if "check_extension" in rule:
                valid_extensions = rule["check_extension"]
                if not value.lower().endswith(valid_extensions):
                    errors.append(f"Parameter '{param}' must have extension {valid_extensions}, got '{value}'.")


    if errors:
        raise ConfigError("\n".join(errors))

    print("Config file is valid!\n")
    return optional_values






input_val_make_seeds = {

    "img_path": {
        "type": str,
        "required": True,
        "description": "File name",
        "check_exist": True,
        "check_extension": (".tif", ".tiff")

    },
    "num_threads": {
        "type": int,
        "min": 1,
        "max": psutil.cpu_count(),
        "required": True,
        "description": "num of threads"
    },
    "thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),  # Each element should be int or float
        "required": True,
        "min_length": 1,
        "min": 0,
        "description": "List of thresholds, must contain at least one numeric value."
    },
    "erosion_steps": {
        "type": int,
        # "subtype": int,
        "min": 0,
        "max": 1000,
        "required": True,
        "description": "List of number of iterations, if just one value, using bracket e.g., [3]"
    },
    "segments": {
        "type": int,
        "min": 1,
        "required": True,
        "description": "The algorithm keeps top <segments> largest disconnected components"
    },
    "output_folder": {
        "type": str,
        "required": True,
        "description": "Output directory path as a string."
    },
    "footprints": {
        "type": str,
        "required": True,
        "description": "Footprints for morphological transformation"
    },
    #### Optional parameters
    "workspace": {
        "type": str,
        "required": False,
        "default":"",
        "description": "Workspace folder, default is an empty string"

    },    
    "upper_thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),  # Each element should be int or float
        "required": False,
        "default":None,
        "min_length": 1,
        "min": 0,
        "description": "List of upper thresholds, must contain at least one numeric value."
    },

    "boundary_path": {
        "type": str,
        "required": False,
        "default":None,
        "check_exist": True,
        "description": "boundary image",
        "check_extension": (".tif", ".tiff")
    },
    
    "base_name": {
        "type": str,
        "required": False,
        'default': None,
        "description": "base_name for naming output files and folders."
    }, 
    
    "is_make_meshes": {
        "type": bool,
        "required": False,
        "default": False
    },
    "downsample_scale": {
        "type": int,
        "min": 1,
        "max": 100,
        "required": False,
        "default":10,
        "description": "Scale for downsampling"
    },
    "step_size": {
        "type": int,
        "min": 1,
        "max": 10,
        "required": False,
        "default": 1,
        "description": "Step size in Marching Cubes alogrithms, Default is 1"
    },
    "footprints": {
            "type": (str,list),
        "required": False,
        "default": None,
        "description": "Footprints for morphological transformation"
    },
    "seed_method": _seed_method("seeds"),
}



input_val_make_grow = {
    "img_path": {
        "type": str,
        "required": True,
        "description": "Image path",
        "check_exist": True,
        "check_extension": (".tif", ".tiff")

    },
    "seg_path": {
        "type": str,
        "required": True,
        "description": "segmentation/seed path",
        "check_exist": True,
        "check_extension": (".tif", ".tiff")

    },
    "num_threads": {
        "type": int,
        "min": 1,
        "max": psutil.cpu_count(),
        "required": True,
        "description": "num of threads"
    },

    "dilation_steps": {
        "type": (int,list),
        "subtype": int,
        "min": 0,
        "required": True,
        "description": "Number of iterations, must be a non-negative integer."
    },
    "thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),  # Each element should be int or float
        "required": True,
        "min_length": 1,
        "min": 0,
        "description": "List of thresholds, must contain at least one numeric value."
    },
    "touch_rule": {
        "type": str,
        "choices": ["stop", "overwrite"],
        "required": True,
        "description": "The rule of growing, current supports 'stop' and 'overwrite'.",
    },
    "output_folder": {
        "type": str,
        "required": True,
        "description": "Output directory path as a string."
    },

    #### Optional parameters
    "save_every_n_iters": {
        "type": int,
        "min": 1,
        "required": False,
        "default": None,
        "description": "Save the grow result every n iters"
    }, 
    
    "workspace": {
        "type": str,
        "required": False,
        "default":"",
        "description": "Workspace folder, default is an empty string"

    },    
    "upper_thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),  # Each element should be int or float
        "required": False,
        'default': None,
        "min_length": 1,
        "min": 0,
        "description": "List of upper thresholds, must contain at least one numeric value."
    },
    "boundary_path": {
        "type": str,
        "required": False,
        'default': None,
        "check_exist": True,
        "description": "boundary image",
        "check_extension": (".tif", ".tiff")
    },
    "grow_to_end": {
        "type": bool,
        "required": False,
        'default': False
    },    
    "final_grow_output_folder": {
        "type": str,
        "required": False,
        'default': None,
        "description": "Specify final grow folder if specified"
    },    
    "base_name": {
        "type": str,
        "required": False,
        'default': None,
        "description": "The name prefix"
    },   
    "use_simple_naming": {
        "type": bool,
        "required": False,
        'default': True
    },    
    "to_grow_ids": {
        "type": list,
        "subtype": (int),  # Each element should be int or float
        "required": False,
        'default': None,
        "min_length": 1,
        "min": 0,
        "description": "ids to grow"
    },
    "is_sort": {
        "type": bool,
        "required": False,
        'default': False,
        "description": "Sort the result on the segments by size"
    },    
    "no_growth_max_iter": {
        "type": int,
        "min": 1,
        "required": False,
        'default': 3,
        "description": "limit for consecutive no-growth iterations."
    },    
    "min_growth_size": {
        "type": int,
        "min": 0,
        "required": False,
        'default': 50,
        "description": "The minimum difference to consider there is a growth in a dilation iteration"
    },    
    
    "is_make_meshes": {
        "type": bool,
        "required": False,
        "default": False
    },
    "downsample_scale": {
        "type": int,
        "min": 1,
        "max": 100,
        "required": False,
        "default":10,
        "description": "Scale for downsampling"
    },
    "step_size": {
        "type": int,
        "min": 1,
        "max": 10,
        "required": False,
        "default": 1,
        "description": "Step size in Marching Cubes alogrithms, Default is 1"
    }
}



input_val_make_adaptive_seed = {

    "img_path": {
        "type": str,
        "required": True,
        "description": "File name",
        "check_exist": True,
        "check_extension": (".tif", ".tiff")

    },
    "num_threads": {
        "type": int,
        "required": False,
        "default": None,
        "unused": "the adaptive seed runs on one thread since 1.1.0, faster than it was on many",
        "description": "Not used since 1.1.0; an older config may still have it."
    },
    "thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),  # Each element should be int or float
        "required": True,
        "min_length": 1,
        "min": 0,
        "description": "List of thresholds, must contain at least one numeric value."
    },
    "erosion_steps": {
        "type": int,
        "min": 0,
        "max": 1000,
        "required": True,
        "description": "Number of iterations, must be a non-negative integer."
    },
    "segments": {
        "type": (int,list),
        "subtype": int,
        "min": 1,
        "required": True,
        "description": "The algorithm keeps top <segments> largest disconnected components."
    },
    "output_folder": {
        "type": str,
        "required": True,
        "description": "Output directory path as a string."
    },
    #### Optional parameters

    "upper_thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),  # Each element should be int or float
        "required": False,
        "default":None,
        "min_length": 1,
        "min": 0,
        "description": "List of upper thresholds, must contain at least one numeric value."
    },

    "boundary_path": {
        "type": str,
        "required": False,
        "default":None,
        "check_exist": True,
        "description": "boundary image",
        "check_extension": (".tif", ".tiff")
    },
    "background": {
        "type": int,
        "min": 0,
        "required": False,
        "default": 0,
        "description": "Background value. Defaults is 0."
    },
    "sort": {
        "type": bool,
        "required": False,
        'default': True
    },   
    ## Optional for early stopping
    "no_split_max_iter": {
        "type": int,
        "min": 0,
        "required": False,
        "default": 3,
        "description": "Limit for consecutive no-split iterations. Defaults is 3."
    },
    "min_size": {
        "type": int,
        "min": 1,
        "required": False,
        "default": 1,
        "description": "Minimum size for segments. Defaults is 1."
    },
    "min_split_ratio": {
        "type": (int,float),
        "min": 0,
        "max": 1,
        "required": False,
        "default": 0,
        "description": "Minimum proportion to consider a split. Defaults is 0."
    },
    "min_split_total_ratio": {
        "type": (int,float),
        "min": 0,
        "max": 1,
        "required": False,
        "default": 0,
        "description": "Minimum proportion of (sub-segments from next step)/(current segments) to consider a split"
    },   
    
    "save_every_iter": {
        "type": bool,
        "required": False,
        'default': True,
        "description": "Save results at every iteration. Defaults is False."
    },
    "prune_every_iter": {
        "type": bool,
        "required": False,
        "default": None,
        "description": "After every intermediate step, remove small regions, keep the top-N and "
                       "renumber the running seed (changes the result). Unset/None = same as "
                       "save_every_iter, which reproduces earlier versions."
    },

    "base_name": {
        "type": str,
        "required": False,
        'default': None,
        "description": "base_name for naming output files and folders."
    }, 
    
    "init_segments": {
        "type": int,
        "min": 1,
        "required": False,
        "default": None,
        "description": "Number of segments for the first seed."
    },

    "last_segments":{
        "type": int,
        "min": 1,
        "required": False,
        "default": None,
        "description": "Number of segments for the last seed."
    },   
    "footprints": {       
        "type": (str,list),
        "required": False,
        "default": None,
        "description": "Footprints for morphological transformation"
    },
    "split_size_limit": {
        "type": list,
        "subtype": (int,type(None)),  # Each element should be int or float
        "required": False,
        "default": [None,None],
        "min_length": 2,
        "description": "create a split if the region size (np.sum(mask)) is within the limit"
    },
    "split_convex_hull_limit": {
        "type": list,
        "subtype": (int,type(None)),  # Each element should be int or float
        "required": False,
        "default": [None,None],
        "min_length": 2,
        "description": "create a split if the the convex hull's area/volume is within the limit"
    },  
    "seed_method": _seed_method("adaptive_seed"),
}


input_val_seed_sweep = {
    "img_path": {
        "type": str,
        "required": True,
        "description": "Path to input image.",
        "check_exist": True,
        "check_extension": (".tif", ".tiff"),
    },
    "output_folder": {
        "type": str,
        "required": True,
        "description": "Root directory for sweep output TIFFs.",
    },
    "thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),
        "required": True,
        "min": 0,
        "description": (
            "Single int or list of ints. Single / length-1 → erosion mode; "
            "list >1 → threshold mode."
        ),
    },
    "erosion_steps": {
        "type": int,
        "min": 0,
        "max": 1000,
        "required": True,
        "description": "Erosion iterations per step (threshold mode) or total steps (erosion mode).",
    },
    "segments": {
        "type": (int, list),
        "subtype": int,
        "min": 1,
        "required": True,
        "description": (
            "Max connected components to keep per step. "
            "Int: same limit for all steps. "
            "List: one value per step (length must equal number of steps)."
        ),
    },
    # optional
    "num_threads": {
        "type": int,
        "min": 1,
        "max": psutil.cpu_count(),
        "required": False,
        "default": 1,
        "description": "Parallel threads for threshold mode (ignored in erosion mode).",
    },
    "upper_thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),
        "required": False,
        "default": None,
        "min": 0,
        "description": "Upper threshold(s) for range thresholding.",
    },
    "boundary_path": {
        "type": str,
        "required": False,
        "default": None,
        "check_exist": True,
        "description": "Optional boundary mask path.",
        "check_extension": (".tif", ".tiff"),
    },
    "footprints": {
        "type": (str, list),
        "required": False,
        "default": None,
        "description": "Erosion footprint(s): 'ball', 'cube', 'ball_XY', etc.",
    },
    "base_name": {
        "type": str,
        "required": False,
        "default": None,
        "description": "Subfolder name inside output_folder. Defaults to image filename.",
    },
    "workspace": {
        "type": str,
        "required": False,
        "default": "",
        "description": "Root path prepended to all relative paths.",
    },
    "verbose": {
        "type": bool,
        "required": False,
        "default": True,
        "description": "Print progress for each step.",
    },
}


input_val_sweep_adaptive_seed = {
    "img_path": {
        "type": str,
        "required": True,
        "description": "Path to input image.",
        "check_exist": True,
        "check_extension": (".tif", ".tiff"),
    },
    "output_folder": {
        "type": str,
        "required": True,
        "description": "Root directory for all outputs.",
    },
    "thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),
        "required": True,
        "min": 0,
        "description": (
            "Single int / length-1 list → erosion mode; "
            "list >1 → threshold mode."
        ),
    },
    "erosion_steps": {
        "type": int,
        "min": 0,
        "max": 1000,
        "required": True,
        "description": "Erosion iterations per step (threshold mode) or total steps (erosion mode).",
    },
    "segments": {
        "type": (int, list),
        "subtype": int,
        "min": 1,
        "required": True,
        "description": (
            "Max connected components to keep per step. "
            "Int: same limit for all steps. "
            "List: one value per step (length must equal number of steps)."
        ),
    },
    # optional sweep
    "num_threads": {
        "type": int,
        "min": 1,
        "max": psutil.cpu_count(),
        "required": False,
        "default": 1,
        "description": "Threads for parallel threshold sweep (ignored in erosion mode).",
    },
    "upper_thresholds": {
        "type": (int, float, list),
        "subtype": (int, float),
        "required": False,
        "default": None,
        "min": 0,
        "description": "Upper threshold(s) for range thresholding.",
    },
    "boundary_path": {
        "type": str,
        "required": False,
        "default": None,
        "check_exist": True,
        "description": "Optional boundary mask.",
        "check_extension": (".tif", ".tiff"),
    },
    "footprints": {
        "type": (str, list),
        "required": False,
        "default": None,
        "description": "Erosion footprint(s).",
    },
    "base_name": {
        "type": str,
        "required": False,
        "default": None,
        "description": "Subfolder name. Defaults to image filename.",
    },
    "workspace": {
        "type": str,
        "required": False,
        "default": "",
        "description": "Root path prepended to relative paths.",
    },
    "seeds_folder": {
        "type": str,
        "required": False,
        "default": None,
        "description": "If set and folder exists, skip sweep and load TIFFs from here.",
    },
    "seeds_sweep_direction": {
        "type": str,
        "required": False,
        "default": "s2l",
        "choices": ["s2l", "l2s"],
        "description": (
            "Order of pre-existing seeds_folder TIFFs: 's2l' (step_000 strictest) "
            "or 'l2s' (step_000 loosest). Read from the file names when not set; "
            "needed for files with other names. Ignored when running a fresh sweep "
            "(direction is auto-detected there)."
        ),
    },
    # optional combine
    "direction": {
        "type": str,
        "required": False,
        "default": "strict_to_loose",
        "choices": ["strict_to_loose", "loose_to_strict", "both"],
        "description": "Combine direction.",
    },
    "min_size": {
        "type": int,
        "min": 1,
        "required": False,
        "default": 1,
        "description": "Regions smaller than this (in voxels) are dropped at every step.",
    },
    "input_mode": {
        "type": str,
        "required": False,
        "default": "auto",
        "choices": ["auto", "binary", "label"],
        "description": "How to interpret sweep TIFFs.",
    },
    "top_n": {
        "type": int,
        "min": 1,
        "required": False,
        "default": None,
        "description": "Keep only the top-N seeds in the final result.",
    },
    "save_every_iter": {
        "type": bool,
        "required": False,
        "default": False,
        "description": "Save the combined seed after every step.",
    },
    "memory_limit_gb": {
        "type": (int, float),
        "min": 0,
        "required": False,
        "default": None,
        "description": (
            "Memory the steps of the sweep may take, in GB. If they need more, they are read back "
            "from disk one at a time and fewer threads run at once (slower, same result). "
            "Null (default): all steps in memory."
        ),
    },
    "verbose": {
        "type": bool,
        "required": False,
        "default": True,
        "description": "Print progress.",
    },
    # s2l-specific (YAML prefix s2l_; mapped internally to the combine function)
    "s2l_min_current_coverage": {
        "type": float,
        "min": 0,
        "max": 1,
        "required": False,
        "default": None,
        "description": (
            "s2l: min fraction of a current region (by its own area) that a new "
            "region must cover to count as growing / merging that current region."
        ),
    },
    "s2l_max_emerge_coverage": {
        "type": float,
        "min": 0,
        "max": 1,
        "required": False,
        "default": None,
        "description": (
            "s2l: max fraction of a new region (by its own area) overlapping any "
            "current region, at or below which it may emerge as a brand-new seed."
        ),
    },
    "s2l_mask_by_last_seed": {
        "type": bool,
        "required": False,
        "default": False,
        "description": (
            "s2l: if true, restrict the final result to the loosest seed's "
            "footprint (the last sweep step); regions outside it are removed."
        ),
    },
    # l2s-specific
    "l2s_min_new_coverage": {
        "type": float,
        "min": 0,
        "max": 1,
        "required": False,
        "default": 0.5,
        "description": (
            "l2s: when assigning a region of the next (stricter) seed to the "
            "current seeds, the min fraction of that region (by its own area) "
            "overlapping a current seed for it to be assigned to that seed."
        ),
    },
    "l2s_max_new_coverage": {
        "type": float,
        "min": 0,
        "max": 1,
        "required": False,
        "default": 0.05,
        "description": (
            "l2s: max fraction of a new region (by its own area) overlapping any "
            "current seed, at or below which an unassigned region is treated as new."
        ),
    },
    "l2s_keep_disappeared": {
        "type": bool,
        "required": False,
        "default": True,
        "description": "l2s: keep last shape of seeds that disappear.",
    },
    "seed_method": _seed_method("sweep_adaptive"),
}

# The rules of each command of SEED_METHODS
SEED_COMMAND_RULES = {"seeds": input_val_make_seeds, "adaptive_seed": input_val_make_adaptive_seed,
                      "sweep_adaptive": input_val_sweep_adaptive_seed}


input_val_make_mesh = {
    "num_threads": {
        "type": int,
        "min": 1,
        "max": psutil.cpu_count(),
        "required": True,
        "description": "num of threads"
    },
    "output_folder": {
        "type": str,
        "required": True,
        "description": "Output folder"
    },
    

    #### Optional #####
    "input_folder": {
        "type": str,
        "required": False,
        "default":None,
        "either" : ("input_folder", "img_path"),
        "description": "Output folder",
        "check_exist": True
    },
    "img_path": {
        "type": str,
        "required": False,
        "default":None,
        "description": "File name",
        "either" : ("input_folder", "img_path"),
        "check_exist": True,
        "check_extension": (".tif", ".tiff")

    }, 
    
    "downsample_scale": {
        "type": int,
        "min": 1,
        "max": 100,
        "required": False,
        "default":10,
        "description": "Scale for downsampling"
    },
    "step_size": {
        "type": int,
        "min": 1,
        "max": 10,
        "required": False,
        "default": 1,
        "description": "Step size in Marching Cubes alogrithms, Default is 1"
    },
}

input_val_make_junctions =  {

    "input_folder": {
        "type": str,
        "required": False,
        "default":None,
        "either" : ("input_folder", "img_path"),
        "description": "Output folder",
        "check_exist": True
    },
    "img_path": {
        "type": str,
        "required": False,
        "default":None,
        "description": "File name",
        "either" : ("input_folder", "img_path"),
        "check_exist": True,
        "check_extension": (".tif", ".tiff")

    }, 

    # "img_path": {
    #     "type": str,
    #     "required": True,
    #     "description": "File name",
    #     "check_exist": True,
    #     "check_extension": (".tif", ".tiff")

    # },
    "num_threads": {
        "type": int,
        "min": 1,
        "max": psutil.cpu_count(),
        "required": True,
        "description": "num of threads"
    },
    "output_folder": {
        "type": str,
        "required": True,
        "description": "Output directory path as a string."
    },
    "max_width": {
        "type": int,
        "min": 1,
        "required": True,
        "description": "Maximum width of detected junctions."
    },
    #### Optional parameters
    "is_save_islands":{
        "type": bool,
        "required": False,
        'default': False,
        "description": "Save the islands of a junction as well"        
    },

    "boundary_path": {
        "type": str,
        "required": False,
        "default":None,
        "check_exist": True,
        "description": "boundary image",
        "check_extension": (".tif", ".tiff")
    },
    "background": {
        "type": int,
        "min": 0,
        "required": False,
        "default": 0,
        "description": "Background value. Defaults is 0."
    },
   
}


input_val_sam_run = {
    "img_path": {
        "type": str,
        "required": True,
        "description": "Path to input image",
        "check_exist": True,
        "check_extension": (".tif", ".tiff", ".png")
    },
    "seg_path": {
        "type": str,
        "required": True,
        "description": "Path to input segmentation",
        "check_exist": True,
        "check_extension": (".tif", ".tiff", ".png")
    },
    "n_points_per_class": {
        "type": int,
        "min": 1,
        "required": False,
        "default": 3,
        "description": "Number of positive points sampled per class"
    },
    "prompt_type": {
        "type": str,
        "required": False,
        "default": "point",
        "description": "Prompt type for SAM",
        "choices": ["point", "bbox"]
    },
    "output_folder": {
        "type": str,
        "required": True,
        "description": "Folder to save prompt and segmentation outputs"
    },
    "output_filename": {
        "type": str,
        "required": False,
        "default": None,
        "description": "Filename of final merged segmentation"
    },
    "device": {
        "type": str,
        "required": False,
        "default": "cuda",
        "description": "Device to run SAM model on (e.g., 'cuda', 'cpu')"
    },
    "sample_neg_each_class": {
        "type": bool,
        "required": False,
        "default": False,
        "description": "If True, sample negative points for each non-target class individually"
    },
    "negative_points": {
        "type": int,
        "min": 0,
        "required": False,
        "default": None,
        "description": "Number of negative points sampled per class"
    },
    "sample_method": {
        "type": str,
        "required": False,
        "default": "random",
        "description": "Method to sample points: 'kmeans', 'center_edge', 'skeleton', or 'random'"
    },
    "per_cls_mode": {
        "type": bool,
        "required": False,
        "default": True,
        "description": "Whether to perform per-class majority vote and fusion"
    },
    "which_sam": {
        "type": str,
        "required": False,
        "default": "sam1",
        "choices": ["sam1", "sam2"],
        "description": "Select whether to use SAM1 or SAM2 model"
    },
    "sam_checkpoint": {
        "type": str,
        "required": False,
        "default": None,
        "description": "Path to the SAM1 checkpoint file",
        "check_exist": True
    },
    "sam_model_type": {
        "type": str,
        "required": False,
        "default": None,
        "description": "SAM1 model architecture (e.g., vit_b, vit_l, vit_h)"
    },
    "sam2_checkpoint": {
        "type": str,
        "required": False,
        "default": None, 
        "description": "Path to the SAM2 checkpoint file",
        "check_exist": True
    },
    "sam2_model_cfg": {
        "type": str,
        "required": False,
        "default": None,
        "description": "Config file for SAM2 model",
        "check_exist": True
    },
    "custom_checkpoint": {
        "type": str,
        "required": False,
        "default": None,
        "description": "Path to the custom checkpoint file",
        "check_exist": True
    }   
}


input_val_nninteractive_run = {
    # Model configuration
    "model_path": {
        "type": str,
        "required": True,
        "description": "Path to nnInteractive model",
        "check_exist": True
    },
    "device": {
        "type": str,
        "required": False,
        "default": "cuda:0",
        "description": "Device to run model on (e.g., 'cuda:0', 'cpu')"
    },
    "verbose": {
        "type": bool,
        "required": False,
        "default": True,
        "description": "Enable verbose logging"
    },
    "do_autozoom": {
        "type": bool,
        "required": False,
        "default": True,
        "description": "nnInteractive AutoZoom: when the prediction reaches the edge of the model patch, "
                       "zoom out and refine at a coarser scale (passed to the nnInteractive session)"
    },
    
    # Input/Output paths
    "img_path": {
        "type": str,
        "required": True,
        "description": "Path to input image",
        "check_exist": True,
        "check_extension": (".tif", ".tiff", ".png")
    },
    "seg_path": {
        "type": str,
        "required": True,
        "description": "Path to input seed/segmentation mask",
        "check_exist": True,
        "check_extension": (".tif", ".tiff", ".png")
    },
    "output_folder": {
        "type": str,
        "required": True,
        "description": "Folder to save prediction outputs"
    },
    "init_seg_path": {
        "type": str,
        "required": False,
        "default": None,
        "description": "Path to initial segmentation mask for iterative refinement",
        "check_exist": True,
        "check_extension": (".tif", ".tiff", ".png")
    },
    
    # Prompt configuration
    "prompt_type": {
        "type": str,
        "required": True,
        "description": "Type of prompt for nnInteractive",
        "choices": ["point", "scribble"]
    },
    "default_n_pos": {
        "type": int,
        "min": 1,
        "required": False,
        "default": 1,
        "description": "Default number of positive points per class"
    },
    "default_n_neg": {
        "type": int,
        "min": 0,
        "required": False,
        "default": 0,
        "description": "Default number of negative points per class"
    },
    "default_method": {
        "type": str,
        "required": False,
        "default": "random",
        "description": "Default point sampling method",
        "choices": ["kmeans", "grid", "center_edge", "random"]
    },
    "negative_from_bg": {
        "type": bool,
        "required": False,
        "default": True,
        "description": "Sample negative points from background region"
    },
    "negative_from_other_classes": {
        "type": bool,
        "required": False,
        "default": True,
        "description": "Sample negative points from other class regions"
    },
    "negative_per_other_class": {
        "type": bool,
        "required": False,
        "default": False,
        "description": "Sample negative points individually for each other class"
    },
    "class_config": {
        "type": dict,
        "required": False,
        "default": None,
        "description": "Per-class prompt configuration (dict with class IDs as keys)"
    },
    
    # scribble configuration
    "use_negative_scribble": {
        "type": bool,
        "required": False,
        "default": False,
        "description": "Use negative scribbles in prompts"
    },
    
    # Output configuration
    "return_per_class_masks": {
        "type": bool,
        "required": False,
        "default": False,
        "description": "Return separate masks for each class"
    },
    "save_prob_maps": {
        "type": bool,
        "required": False,
        "default": False,
        "description": "Save per-class foreground probability maps as float32 TIFF files"
    },

    # Seed ROI: per class, seed bbox + margin
    "seed_roi": {
        "type": str,
        "required": False,
        "default": "off",
        "choices": ["off", "postmask", "crop"],
        "description": "Per-class ROI from the seed bbox + seed_roi_margin. 'postmask': predict on the full "
                       "image, then clear each class outside its ROI; 'crop': nnInteractive only sees the ROI"
    },
    "seed_roi_margin": {
        "type": (int, float, list),
        "subtype": (int, float),
        "length": 3,
        "min": 0,
        "required": False,
        "default": 32,
        "description": "Margin around the seed bbox: one value or [z, y, x] (unit: seed_roi_margin_unit)"
    },
    "seed_roi_margin_unit": {
        "type": str,
        "required": False,
        "default": "voxel",
        "choices": ["voxel", "percent"],
        "description": "Unit of seed_roi_margin: 'voxel', or 'percent' of the seed bbox size per axis"
    },
    # Reproducibility
    "seed": {
        "type": int,
        "required": False,
        "default": 0,
        "description": "Random seed: the point sampling uses it, and np.random.seed(seed + class_id) is set "
                       "before each class, so results are reproducible and do not depend on which classes run"
    },


}

def return_thre_value(input_config, img):
    if isinstance(input_config, (int, float)):
        return input_config
    
    method_all = input_config
    method = method_all.split("_")[0]
    try:
        percentage = int(method_all.split("_")[1])
    except:
        percentage = 100
    if not (0 <= percentage <= 100):
        raise ValueError(f"Invalid Otsu percentage: {percentage}. Must be between 0 and 100.") 

    if method == "otsu":
        otsu_val = int(threshold_otsu(img) * percentage/100)
    else:
        raise ValueError(f"{input_config} is not supported threshold method")
    return otsu_val


def process_images_with_config(input_csv, output_csv, input_config):
    """
    Reads a CSV file with image paths, processes images based on input_config, 
    and outputs a new CSV with assigned values.

    Args:
        input_csv (str): Path to the input CSV containing the "img_path" column.
        output_csv (str): Path to save the processed CSV.
        input_config (dict): Dictionary of parameters to assign to the DataFrame.
                            - If a value is a number or list, it applies to all rows.
                            - If a value is "otsu", it computes Otsu's threshold per image.

    Returns:
        None
    """
    # Load the CSV file
    df = pd.read_csv(input_csv)

    # Ensure "img_path" column exists
    if "img_path" not in df.columns:
        raise ValueError("CSV must contain an 'img_path' column with image file paths.")

    for key, value in input_config.items():
        if isinstance(value, (int, float)):  
            # Assign a constant value (or list) to all rows
            df[key] = value
        elif isinstance(value, (list)):  
            df[key] = str(value)
        elif isinstance(value, dict):
            
            type = value["type"]

            thre_values = []
            for index, row in df.iterrows():
                img_path = row["img_path"]
                if not os.path.exists(img_path):
                    print(f"Skipping {img_path}: File not found.")
                    thre_values.append(None)
                    continue

                # Read image
                img = tiff.imread(img_path)

                # Ensure it's grayscale (2D)
                if img.ndim != 2:
                    print(f"Skipping {img_path}: Not a 2D grayscale image.")
                    thre_values.append(None)
                    continue



                if type == "single":
                    # Compute Otsu's threshold
                    otsu_val = return_thre_value(value['method'], img)
                    thre_values.append(otsu_val)
                elif type == "list":
                    upper =  return_thre_value(value['upper'], img)
                    lower = return_thre_value(value['lower'], img)
                    N = value['N']
                    ascending = value["ascending"]
                    if ascending:
                        otsu_list = list(np.linspace( lower ,upper, N, dtype=int))
                    else:
                        otsu_list = list(np.linspace( lower ,upper, N, dtype=int))
                        otsu_list = sorted(otsu_list,reverse=True)
                    thre_values.append(otsu_list)

            df[key] = thre_values

        
    # Save updated CSV
    df.to_csv(output_csv, index=False)
    print(f"Processed CSV saved to: {output_csv}")


def copy_matching_files(src_folder, dest_folder, prefix, extension):
    """
    Searches for files with a specific prefix and extension in all subdirectories of src_folder 
    and copies them to dest_folder.

    Args:
        src_folder (str): The root folder to search for matching files.
        dest_folder (str): The folder where matching files will be copied.
        prefix (str): The required prefix of the files.
        extension (str): The required file extension (e.g., ".tif", ".txt").
    """
    # Ensure the destination folder exists
    os.makedirs(dest_folder, exist_ok=True)

    # Walk through all subdirectories
    for root, _, files in os.walk(src_folder):
        for file in files:
            if file.startswith(prefix) and file.endswith(extension):
                src_path = os.path.join(root, file)  # Full path of the source file
                dest_path = os.path.join(dest_folder, file)  # Destination path

                # Copy file to the destination folder
                shutil.copy2(src_path, dest_path)
                print(f"Copied: {src_path} → {dest_path}")

def merge_row_and_yaml_no_conflict(row: dict, yaml_config: dict) -> dict:
    duplicate_keys = set(row) & set(yaml_config)
    if duplicate_keys:
        raise ValueError(f"Conflict detected: keys present in both CSV row and YAML config: {list(duplicate_keys)}")
    
    # check row value, if it is a string representation of a list, convert it to a list
    for k, v in row.items():
        if isinstance(v, str) and v.startswith("[") and v.endswith("]"):
            try:
                parsed = ast.literal_eval(v)
                if isinstance(parsed, list):
                    row[k] = parsed
            except Exception as e:
                pass
    
    # turn values of nan to None
    for k, v in row.items():
        if isinstance(v, float) and np.isnan(v):
            row[k] = None
    
    # Merge with row taking precedence if needed (not used here due to check)
    merged = {**yaml_config, **row}
    return merged


