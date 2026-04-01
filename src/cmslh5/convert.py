"""
cmslh5.convert — Convert COMSOL .mph to .cmslh5

Copy your existing mph_to_cmslh5.py here and make these changes:

1. Replace the local FIELD_CONFIGS definition with:
       from cmslh5._fields import FIELD_CONFIGS, COMSOL_VTK_MAP as _COMSOL_VTK_MAP

2. Add a build_default_paths() function:
       def build_default_paths(model_path, output=None):
           stem = Path(model_path).stem
           output_hdf5 = output or f'{stem}.cmslh5'
           solved_save = f'Results_{stem}.mph'
           return output_hdf5, solved_save

3. Keep everything else (including worker_func at module level for --workers).
"""
