# cmslh5

**Read, write, and analyse COMSOL Multiphysics simulation results in HDF5.**

See the full README in the chat artifacts or at:
https://github.com/sksinha/cmslh5

## Quick install

```bash
pip install cmslh5          # reader only
pip install cmslh5[convert] # + COMSOL conversion
pip install cmslh5[all]     # everything
```

## Quick start

```python
from cmslh5 import CmslH5Reader

reader = CmslH5Reader('Results_Model.cmslh5')
print(reader.summary())

result = reader.extract_along_line(
    component='T', time=0.5,
    x_expr='0.01', y_expr='0.0', z_expr='s * 4.0',
    n_points=300,
)
```

Replace this file with the full README.md from the chat.
