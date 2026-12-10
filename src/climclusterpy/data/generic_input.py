"""The input description: any named climate and static fields, any land mask.

:class:`GenericInputs` is how an input is described: any number of named climate fields
(at least one), any number of named static fields (soil, elevation, land cover, …) each
declared categorical or continuous, and the cells that exist -- from a mask file, a plain
cell list, or (failing both) wherever every supplied field has data. The same description
can also be given directly to :func:`~climclusterpy.create_clusters` as ``climate=``,
``static=``, ``land_mask=`` and ``grid=``.

:class:`~climclusterpy.data.loader.DataPaths` is a preset for one particular layout, the
six fixed files LPJmL-FIT reads (where the soil code defines the land cells); it is loaded
by :func:`~climclusterpy.data.loader.load_climate_and_soil_data`, and the two are wired
together in :mod:`climclusterpy.api`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import xarray as xr

from .registry import DataRegistry

__all__ = ["ClimateField", "GenericInputs", "StaticField", "load_generic_inputs"]


@dataclass
class ClimateField:
    """One named climate input.

    Attributes
    ----------
    path : str
        NetCDF file path.
    variable : str, optional
        The variable name inside the file, when the file holds more than one data
        variable (or its single variable isn't named after the field). Default: resolved
        the way :class:`~climclusterpy.data.loader.DataPaths` resolves a field with no
        synonym list -- exact name, then case-insensitively, then the file's only data
        variable, then by a matching ``long_name``/``standard_name`` attribute.
    aggregation : {"mean", "sum"}, optional
        For a variable the package doesn't already know how to summarize (anything
        outside temperature/precipitation/radiation/humidity): whether its monthly
        climatology should be a mean (e.g. wind speed, vapour pressure deficit) or a sum
        (e.g. a second precipitation-like flux). Default: ``"mean"``.
    """

    path: str
    variable: str | None = None
    aggregation: Literal["mean", "sum"] | None = None


@dataclass
class StaticField:
    """One named static (non-climate) input, such as soil, elevation or land cover.

    Attributes
    ----------
    path : str
        NetCDF file path.
    kind : {"categorical", "continuous"}
        Categorical fields (an integer class code, e.g. a soil or land-cover class) are
        one-hot encoded; continuous fields (elevation, soil depth, texture fractions) are
        kept as a numeric feature. There is no default -- declare it explicitly.
    variable : str, optional
        As :attr:`ClimateField.variable`.
    """

    path: str
    kind: Literal["categorical", "continuous"]
    variable: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("categorical", "continuous"):
            raise ValueError(
                f"StaticField kind must be 'categorical' or 'continuous', got {self.kind!r}"
            )


@dataclass
class GenericInputs:
    """A model-agnostic input: any named climate and static fields, any land mask.

    Attributes
    ----------
    climate : dict[str, str or ClimateField]
        At least one entry, name -> file path (or a :class:`ClimateField` for a
        non-default variable name or aggregation). Nothing is mandatory beyond "at least
        one" -- unlike :class:`~climclusterpy.data.loader.DataPaths`, there is no fixed
        set of required fields.
    static : dict[str, StaticField or tuple], optional
        Any number of named static fields, each declared categorical or continuous: a
        :class:`StaticField`, or the short form ``(path, kind)``, e.g.
        ``{"soil": ("soil.nc", "categorical"), "elevation": ("dem.nc", "continuous")}``.
    land_mask : str or tuple, optional
        An explicit land-mask NetCDF (see :meth:`DataRegistry.from_mask`): a cell is
        included where it is non-zero and not missing. A file holding several variables
        takes ``(path, variable)`` to say which one marks the cells. Give either this or
        ``grid``, not both.
    grid : str, optional
        A plain list of cell coordinates (CSV path, or a DataFrame) -- a model's own
        gridlist rather than a raster (see :meth:`DataRegistry.from_cell_list`). Giving
        both ``land_mask`` and ``grid`` raises (until 0.6 ``grid`` was ignored then).

    When neither ``land_mask`` nor ``grid`` is given, the land mask is derived from
    "every supplied field has data here" (:meth:`DataRegistry.from_complete_data`).
    """

    climate: dict[str, str | ClimateField]
    static: dict[str, StaticField] = field(default_factory=dict)
    land_mask: str | tuple[str, str] | None = None
    grid: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.climate, dict):
            raise TypeError(
                "climate must be a mapping of field name -> file path (or ClimateField), e.g. "
                f"{{'temperature': 'tas.nc'}}; got {type(self.climate).__name__}"
            )
        if self.static is None:
            self.static = {}
        if not isinstance(self.static, dict):
            raise TypeError(
                "static must be a mapping of field name -> StaticField or (path, kind), e.g. "
                f"{{'soil': ('soil.nc', 'categorical')}}; got {type(self.static).__name__}"
            )
        self.static = {name: _as_static_field(name, v) for name, v in self.static.items()}
        overlap = sorted(set(self.climate) & set(self.static))
        if overlap:
            raise ValueError(f"{overlap} named both as a climate and as a static field")
        if self.land_mask is not None and self.grid is not None:
            raise ValueError(
                "Give either land_mask= or grid= to define the cells, not both: with both, "
                "the land mask decides and the cell list would have no effect."
            )


def _as_static_field(name: str, value) -> StaticField:
    if isinstance(value, StaticField):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return StaticField(path=str(value[0]), kind=value[1])
    raise TypeError(
        f"static field {name!r}: give a StaticField or a (path, kind) pair with kind "
        f"'categorical' or 'continuous', e.g. ('soil.nc', 'categorical'); got {value!r}. "
        "A static field has no default kind: a class code must be one-hot encoded, a "
        "measurement must not."
    )


def _registry_from_mask(land_mask) -> DataRegistry:
    """The registry of a ``land_mask`` given as a path or a ``(path, variable)`` pair."""
    if isinstance(land_mask, (tuple, list)):
        path, variable = land_mask
        opened = xr.open_dataset(str(path), decode_times=False)
        try:
            if variable not in opened.data_vars:
                raise ValueError(
                    f"land_mask {str(path)!r} has no variable {variable!r}. Available: "
                    f"{list(opened.data_vars)}"
                )
        finally:
            opened.close()
        return DataRegistry.from_mask(str(path), var_name=variable)
    try:
        return DataRegistry.from_mask(land_mask)
    except ValueError as e:
        if "Cannot tell which variable" not in str(e):
            raise
        with xr.open_dataset(str(land_mask), decode_times=False) as opened:
            names = list(opened.data_vars)
        raise ValueError(
            f"land_mask {str(land_mask)!r} holds several variables {names} and none is called "
            f"'mask'; name the one that marks the cells: land_mask=({str(land_mask)!r}, "
            f"{names[0]!r})"
        ) from None


def _as_climate_field(value: str | ClimateField) -> ClimateField:
    return value if isinstance(value, ClimateField) else ClimateField(path=str(value))


def _open_named_variable(path: str, name: str, variable: str | None) -> xr.Dataset:
    from .loader import _canonicalize_variable, _open_dataset

    opened = _open_dataset(path)
    if variable is not None:
        if variable not in opened.data_vars:
            raise ValueError(
                f"{path!r} has no variable {variable!r} for input {name!r}. Available: "
                f"{list(opened.data_vars)}"
            )
        return opened[[variable]].rename({variable: name})
    return _canonicalize_variable(opened, target=name, synonyms=())


def load_generic_inputs(spec: GenericInputs) -> tuple[dict[str, xr.Dataset], DataRegistry]:
    """Open every field in ``spec``, derive the land mask, and align everything to it.

    Returns ``(datasets, registry)`` in the same shape
    :func:`~climclusterpy.data.loader.load_climate_and_soil_data` returns: a dict keyed by
    each field's own name (the ``spec.climate``/``spec.static`` dict keys -- not
    canonicalized into any fixed set), and the :class:`~climclusterpy.data.registry.DataRegistry`
    they were aligned to.
    """
    if not spec.climate:
        raise ValueError("GenericInputs.climate needs at least one entry")

    opened: dict[str, xr.Dataset] = {}
    for name, value in spec.climate.items():
        cfield = _as_climate_field(value)
        opened[name] = _open_named_variable(cfield.path, name, cfield.variable)
    for name, sfield in spec.static.items():
        opened[name] = _open_named_variable(sfield.path, name, sfield.variable)

    if spec.land_mask is not None:
        registry = _registry_from_mask(spec.land_mask)
    elif spec.grid is not None:
        registry = DataRegistry.from_cell_list(spec.grid)
    else:
        registry = DataRegistry.from_complete_data(opened)

    aligned = {name: registry.align_to_original(ds) for name, ds in opened.items()}
    return aligned, registry
