# climclusterpy

Ecologically-informed clustering of gridded climate and static fields, so that a vegetation or
land-surface model can be run on a reduced grid and the full grid reconstructed from the result.

This distribution installs the full package: the code in
[`climclusterpy-base`](https://github.com/rimajj/climclusterpy) plus PyTorch
(learned distances), GeoPandas (ecoregion maps) and Cartopy (map plots).

```
pip install climclusterpy            # full install
pip install climclusterpy-base       # same code without PyTorch, GeoPandas and Cartopy
pip install "climclusterpy[spei]"    # adds pyet for the SPEI / potential-evapotranspiration features
```

Documentation: https://rimajj.github.io/climclusterpy/
Source: https://github.com/rimajj/climclusterpy
