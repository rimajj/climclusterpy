"""Reading climate and soil NetCDFs: ``climclusterpy.data.loader``.

Every test writes a handful of tiny NetCDF files under ``tmp_path`` and reads them back
through the real loader, so variable renaming, dtype handling, grid checks and the
reduced test-grid writers are exercised exactly as a user's files would be.
"""

from __future__ import annotations

import os
import re
import warnings

import numpy as np
import pytest
import xarray as xr

from climclusterpy.data import loader as L
from climclusterpy.data.loader import (
    FLOAT_SENTINEL,
    INT_SENTINEL,
    DataPaths,
    create_test_data,
    create_test_data_by_latlon_range,
    load_climate_and_soil_data,
    resolve_data_paths,
)

LAT = np.array([40.0, 40.5, 41.0])
LON = np.array([10.0, 10.5, 11.0, 11.5])
NT = 4


def _climate(name, lat=LAT, lon=LON, nt=NT, base=0.0, dtype="float64", attrs=None):
    data = base + np.arange(nt * lat.size * lon.size, dtype=float).reshape(nt, lat.size, lon.size)
    da = xr.DataArray(
        data.astype(dtype),
        dims=("time", "latitude", "longitude"),
        coords={"time": np.arange(nt), "latitude": lat, "longitude": lon},
        attrs=attrs or {},
    )
    return xr.Dataset({name: da})


def _soil(name, values, lat=LAT, lon=LON):
    return xr.Dataset(
        {name: (("latitude", "longitude"), np.asarray(values))},
        coords={"latitude": lat, "longitude": lon},
    )


def _write_inputs(
    d,
    names=None,
    soil_code=None,
    soil_depth=None,
    humid=False,
    overrides=None,
):
    """Write one NetCDF per input into ``d`` and return the matching ``DataPaths``.

    ``names`` renames the variable stored in a file; ``overrides`` replaces a whole dataset.
    """
    os.makedirs(d, exist_ok=True)
    names = names or {}
    overrides = overrides or {}
    if soil_code is None:
        soil_code = np.arange(1, LAT.size * LON.size + 1, dtype="int32").reshape(LAT.size, -1)
    if soil_depth is None:
        soil_depth = np.full((LAT.size, LON.size), 1.5)
    datasets = {
        "precipitation": _climate(names.get("precipitation", "precipitation"), base=0),
        "temperature": _climate(names.get("temperature", "temperature"), base=1000),
        "short_wave_radiation": _climate(
            names.get("short_wave_radiation", "short_wave_radiation"), base=2000
        ),
        "long_wave_radiation": _climate(
            names.get("long_wave_radiation", "long_wave_radiation"), base=3000
        ),
        "soil_code": _soil(names.get("soil_code", "soil_code"), soil_code),
        "soil_depth": _soil(names.get("soil_depth", "soil_depth"), soil_depth),
    }
    if humid:
        datasets["humid"] = _climate(names.get("humid", "humid"), base=4000)
    datasets.update(overrides)
    paths = {}
    for key, ds in datasets.items():
        p = os.path.join(str(d), f"{key}.nc")
        ds.to_netcdf(p)
        paths[key] = p
    return DataPaths(**paths)


# --- _canonicalize_variable ---------------------------------------------------


def _two_vars(a="a", b="b", attrs_a=None, attrs_b=None):
    return xr.Dataset(
        {
            a: (("x",), [1.0, 2.0], attrs_a or {}),
            b: (("x",), [3.0, 4.0], attrs_b or {}),
        }
    )


def test_canonicalize_keeps_an_exact_match_and_drops_the_other_variables():
    ds = _two_vars("temperature", "other")
    out = L._canonicalize_variable(ds, "temperature", ("tas",))
    assert list(out.data_vars) == ["temperature"]
    assert out["temperature"].values.tolist() == [1.0, 2.0]


def test_canonicalize_matches_the_target_name_ignoring_case():
    ds = _two_vars("Temperature", "other")
    out = L._canonicalize_variable(ds, "temperature", ())
    assert list(out.data_vars) == ["temperature"]
    assert out["temperature"].values.tolist() == [1.0, 2.0]


def test_canonicalize_renames_a_synonym_ignoring_case():
    ds = _two_vars("other", "TAS")
    out = L._canonicalize_variable(ds, "temperature", ("tas", "t2m"))
    assert list(out.data_vars) == ["temperature"]
    assert out["temperature"].values.tolist() == [3.0, 4.0]


def test_canonicalize_renames_a_lone_variable_whatever_its_name():
    ds = xr.Dataset({"band1": (("x",), [7.0])})
    out = L._canonicalize_variable(ds, "soil_depth", ("depth",))
    assert list(out.data_vars) == ["soil_depth"]
    assert out["soil_depth"].values.tolist() == [7.0]


@pytest.mark.parametrize("attr", ["long_name", "standard_name"])
def test_canonicalize_falls_back_to_the_long_or_standard_name(attr):
    ds = _two_vars("v1", "v2", attrs_b={attr: "Mean Soil Depth of the cell"})
    out = L._canonicalize_variable(ds, "soil_depth", ())
    assert list(out.data_vars) == ["soil_depth"]
    assert out["soil_depth"].values.tolist() == [3.0, 4.0]


def test_canonicalize_lists_the_available_variables_when_nothing_matches():
    ds = _two_vars("v1", "v2")
    with pytest.raises(ValueError, match=r"holds 'humid'; it has \['v1', 'v2'\]"):
        L._canonicalize_variable(ds, "humid", ("hurs",))


# --- DataPaths / resolve_data_paths / list_netcdf_files -----------------------


def test_datapaths_humid_is_optional_and_defaults_to_empty():
    p = DataPaths("p", "t", "s", "l", "c", "d")
    assert p.humid == ""
    assert (p.precipitation, p.soil_code, p.soil_depth) == ("p", "c", "d")


def test_resolve_data_paths_returns_a_datapaths_unchanged():
    p = DataPaths("p", "t", "s", "l", "c", "d")
    assert resolve_data_paths(p) is p


def test_resolve_data_paths_builds_datapaths_from_a_mapping():
    m = {
        "precipitation": "p",
        "temperature": "t",
        "short_wave_radiation": "s",
        "long_wave_radiation": "l",
        "soil_code": "c",
        "soil_depth": "d",
        "humid": "h",
    }
    assert resolve_data_paths(m) == DataPaths("p", "t", "s", "l", "c", "d", "h")


def test_resolve_data_paths_refuses_a_mapping_with_unknown_or_missing_keys():
    m = dict(
        precipitation="p",
        temperature="t",
        short_wave_radiation="s",
        long_wave_radiation="l",
        soil_code="c",
        soil_depth="d",
    )
    with pytest.raises(ValueError, match=r"unknown key\(s\) \['tas'\].*Valid keys: \["):
        resolve_data_paths({**m, "tas": "x"})
    m.pop("soil_depth")
    with pytest.raises(ValueError, match=r"lacks required key\(s\) \['soil_depth'\]"):
        resolve_data_paths(m)


def test_create_test_data_refuses_fewer_than_one_cell():
    with pytest.raises(ValueError, match="n_cells must be at least 1"):
        create_test_data(DataPaths("p", "t", "s", "l", "c", "d"), n_cells=0)


def test_resolve_data_paths_finds_one_file_per_input_in_a_directory(tmp_path):
    required = [
        "precipitation",
        "temperature",
        "short_wave_radiation",
        "long_wave_radiation",
        "soil_code",
        "soil_depth",
    ]
    for name in required:
        (tmp_path / f"{name}.nc").write_bytes(b"")
    p = resolve_data_paths(tmp_path)
    assert p.temperature == os.path.join(str(tmp_path), "temperature.nc")
    assert p.soil_depth == os.path.join(str(tmp_path), "soil_depth.nc")
    assert p.humid == ""

    (tmp_path / "humid.nc").write_bytes(b"")
    assert resolve_data_paths(str(tmp_path)).humid == os.path.join(str(tmp_path), "humid.nc")


def test_resolve_data_paths_names_the_missing_files_and_what_it_found(tmp_path):
    (tmp_path / "temperature.nc").write_bytes(b"")
    (tmp_path / "tas_daily.nc").write_bytes(b"")
    with pytest.raises(FileNotFoundError) as exc:
        resolve_data_paths(tmp_path)
    msg = str(exc.value)
    assert "'precipitation.nc'" in msg and "'soil_depth.nc'" in msg
    assert "'temperature.nc'" not in msg.split("Found:")[0]
    assert "humid.nc" not in msg, "the optional humidity file must not be demanded"
    assert "Found: ['tas_daily.nc', 'temperature.nc']" in msg


def test_resolve_data_paths_reports_no_files_in_an_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"Found: no \.nc files"):
        resolve_data_paths(tmp_path)


def test_resolve_data_paths_refuses_a_path_that_is_not_a_directory(tmp_path):
    f = tmp_path / "temperature.nc"
    f.write_bytes(b"")
    with pytest.raises(ValueError, match="is not a directory"):
        resolve_data_paths(f)


def test_list_netcdf_files_returns_sorted_nc_files_without_recursing(tmp_path):
    for name in ("b.nc", "a.nc", "notes.txt", "c.nc4"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "d.nc").write_bytes(b"")
    found = L.list_netcdf_files(str(tmp_path))
    assert [os.path.basename(f) for f in found] == ["a.nc", "b.nc"]


# --- opening one file ----------------------------------------------------------


def test_open_dataset_casts_float64_to_float32_and_records_where_it_came_from(tmp_path):
    p = str(tmp_path / "pr.nc")
    ds = _climate("pr", dtype="float64")
    ds["flag"] = (("latitude", "longitude"), np.ones((LAT.size, LON.size), dtype="int16"))
    ds.to_netcdf(p)

    out = L._open_dataset(p)
    assert out["pr"].dtype == np.float32
    assert out["pr"].encoding["source"] == p
    assert out["pr"].encoding["ccp_source_variable"] == "pr"
    np.testing.assert_allclose(out["pr"].values, ds["pr"].values)
    # a non-float64 variable keeps its dtype but still records its source
    assert out["flag"].dtype == np.int16
    assert out["flag"].encoding["source"] == p
    assert out["flag"].encoding["ccp_source_variable"] == "flag"


def test_open_dataset_standardizes_coordinates_and_drops_a_crs_variable(tmp_path):
    p = str(tmp_path / "soil.nc")
    ds = xr.Dataset(
        {"soil_depth": (("lat", "lon"), np.ones((2, 2))), "crs": ((), 0)},
        coords={"lat": [1.0000001, 2.0], "lon": [10.0, 350.0]},
    )
    ds.to_netcdf(p)
    out = L._open_dataset(p)
    assert "crs" not in out.variables
    assert set(out.dims) == {"latitude", "longitude"}
    assert out["latitude"].dtype == np.float32
    np.testing.assert_allclose(out["latitude"].values, [1.0, 2.0])
    np.testing.assert_allclose(out["longitude"].values, [10.0, -10.0])


def test_open_dataset_reads_lazily_in_time_chunks_of_the_configured_length(tmp_path, monkeypatch):
    p = str(tmp_path / "t.nc")
    _climate("temperature", nt=5).to_netcdf(p)
    monkeypatch.setenv("CLIMCLUSTERPY_CHUNK_TIME", "2")
    out = L._open_dataset(p)
    assert out["temperature"].chunks is not None
    assert out["temperature"].chunksizes["time"] == (2, 2, 1)


def test_open_dataset_refuses_an_unparsable_chunk_length(tmp_path, monkeypatch):
    p = str(tmp_path / "t.nc")
    _climate("temperature").to_netcdf(p)
    monkeypatch.setenv("CLIMCLUSTERPY_CHUNK_TIME", "lots")
    with pytest.raises(ValueError, match="CLIMCLUSTERPY_CHUNK_TIME"):
        L._open_dataset(p)


def test_open_dataset_lets_a_missing_file_raise_filenotfounderror(tmp_path):
    with pytest.raises(FileNotFoundError):
        L._open_dataset(str(tmp_path / "absent.nc"))


def test_open_dataset_names_the_file_when_it_is_not_netcdf(tmp_path):
    p = str(tmp_path / "broken.nc")
    with open(p, "wb") as fh:
        fh.write(b"this is not a netcdf file at all")
    with pytest.raises((OSError, ValueError), match=re.escape(f"Could not read input file {p}")):
        L._open_dataset(p)


def test_open_dataset_names_the_file_when_a_netcdf4_file_is_corrupt(tmp_path):
    p = str(tmp_path / "truncated.nc")
    with open(p, "wb") as fh:
        fh.write(b"\x89HDF\r\n\x1a\n" + b"\x00" * 64)
    with pytest.raises(OSError, match=re.escape(f"Could not read input file {p}")):
        L._open_dataset(p)


def test_open_dataset_names_the_file_when_it_has_no_latitude(tmp_path):
    p = str(tmp_path / "noxy.nc")
    xr.Dataset({"v": (("y", "x"), np.ones((2, 2)))}).to_netcdf(p)
    with pytest.raises(ValueError, match=re.escape(f"Could not read input file {p}")) as exc:
        L._open_dataset(p)
    assert "Could not find a latitude coordinate" in str(exc.value)


# --- load_climate_and_soil_data -------------------------------------------------


def test_loader_renames_common_variable_names_and_keeps_the_values(tmp_path):
    names = {
        "precipitation": "pr",
        "temperature": "tas",
        "short_wave_radiation": "rsds",
        "long_wave_radiation": "rlds",
        "soil_code": "soiltexture",
        "soil_depth": "soildepth",
    }
    paths = _write_inputs(tmp_path, names=names)
    data, registry = load_climate_and_soil_data(paths)

    assert set(data) == {
        "precipitation",
        "temperature",
        "short_wave_radiation",
        "long_wave_radiation",
        "soil_code",
        "soil_depth",
    }
    for key, raw in names.items():
        assert key in data[key].data_vars
        assert raw not in data[key].data_vars
        # the name in the file is kept so cells can later be read straight from it
        assert data[key][key].encoding["ccp_source_variable"] == raw
    expected_t = _climate("t", base=1000)["t"].values
    np.testing.assert_allclose(data["temperature"]["temperature"].values, expected_t)
    assert data["temperature"]["temperature"].dtype == np.float32
    np.testing.assert_array_equal(
        data["soil_depth"]["soil_depth"].values, np.full((LAT.size, LON.size), 1.5)
    )
    assert registry.get_valid_mask().sum() == LAT.size * LON.size


def test_loader_numbers_valid_cells_row_major_and_marks_missing_soil_as_minus_one(tmp_path):
    soil = np.ones((LAT.size, LON.size))
    soil[0, 1] = np.nan
    soil[2, 3] = 0  # soil code 0 is not a soil type
    paths = _write_inputs(tmp_path, soil_code=soil)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data, registry = load_climate_and_soil_data(paths)
    ids = data["precipitation"]["original_cell_id"].values
    assert ids[0, 1] == -1 and ids[2, 3] == -1
    valid = ids[ids >= 0]
    assert valid.tolist() == list(range(LAT.size * LON.size - 2))
    for key in data:
        np.testing.assert_array_equal(data[key]["original_cell_id"].values, ids)
    assert registry.get_valid_mask().sum() == LAT.size * LON.size - 2


def test_loader_includes_humidity_only_when_a_path_is_given(tmp_path):
    with_h = _write_inputs(tmp_path / "with", names={"humid": "hurs"}, humid=True)
    data, _ = load_climate_and_soil_data(with_h)
    assert "humid" in data
    assert list(data["humid"].data_vars) == ["humid", "original_cell_id"]
    np.testing.assert_allclose(data["humid"]["humid"].values, _climate("h", base=4000)["h"].values)

    without = _write_inputs(tmp_path / "without")
    data, _ = load_climate_and_soil_data(without)
    assert "humid" not in data


def test_loader_takes_the_first_time_step_of_soil_files_that_carry_a_time_axis(tmp_path):
    soil_t = xr.Dataset(
        {
            "soil_code": (
                ("time", "latitude", "longitude"),
                np.stack([np.full((LAT.size, LON.size), 3), np.full((LAT.size, LON.size), 7)]),
            )
        },
        coords={"time": [0, 1], "latitude": LAT, "longitude": LON},
    )
    depth_t = soil_t.rename({"soil_code": "soil_depth"}).astype("float64") / 2
    paths = _write_inputs(tmp_path, overrides={"soil_code": soil_t, "soil_depth": depth_t})
    data, _ = load_climate_and_soil_data(paths)
    for key, expected in (("soil_code", 3), ("soil_depth", 1.5)):
        assert "time" not in data[key].dims
        assert "time" not in data[key].coords
        assert data[key][key].dims == ("latitude", "longitude")
        assert np.all(data[key][key].values == expected)


def test_loader_refuses_a_climate_file_on_another_grid_and_names_it(tmp_path):
    shifted = _climate("temperature", lat=LAT + 0.5)
    paths = _write_inputs(tmp_path, overrides={"temperature": shifted})
    with pytest.raises(ValueError) as exc:
        load_climate_and_soil_data(paths)
    msg = str(exc.value)
    assert "temperature and soil_code are not on the same grid (latitude differs)" in msg
    assert "First difference at index 0: 40.5 vs 40." in msg


def test_loader_refuses_a_humidity_file_on_another_grid(tmp_path):
    flipped = _climate("humid", lon=LON[::-1])
    paths = _write_inputs(tmp_path, humid=True, overrides={"humid": flipped})
    with pytest.raises(ValueError, match=r"humid and soil_code .*longitude differs") as exc:
        load_climate_and_soil_data(paths)
    assert "runs in opposite directions" in str(exc.value)


def test_loader_maps_a_slightly_offset_soil_depth_grid_onto_the_soil_code_grid(tmp_path):
    depth = _soil(
        "soil_depth",
        np.arange(LAT.size * LON.size, dtype=float).reshape(LAT.size, LON.size),
        lat=LAT + 0.1,
        lon=LON - 0.1,
    )
    paths = _write_inputs(tmp_path, overrides={"soil_depth": depth})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data, _ = load_climate_and_soil_data(paths)
    out = data["soil_depth"]
    np.testing.assert_allclose(out["latitude"].values, LAT)
    np.testing.assert_allclose(out["longitude"].values, LON)
    np.testing.assert_array_equal(out["soil_depth"].values, depth["soil_depth"].values)


def test_loader_refuses_a_soil_depth_grid_that_lies_elsewhere(tmp_path):
    depth = _soil("soil_depth", np.ones((LAT.size, LON.size)), lat=LAT + 20.0)
    paths = _write_inputs(tmp_path, overrides={"soil_depth": depth})
    with pytest.raises(ValueError, match="more than half a grid cell"):
        load_climate_and_soil_data(paths)


def test_loader_refuses_a_soil_file_with_two_unrecognizable_variables(tmp_path):
    soil = _soil("a", np.ones((LAT.size, LON.size)))
    soil["b"] = soil["a"] * 2
    paths = _write_inputs(tmp_path, overrides={"soil_code": soil})
    with pytest.raises(ValueError, match=r"holds 'soil_code'; it has \['a', 'b'\]"):
        load_climate_and_soil_data(paths)


def test_loader_names_a_missing_input_file(tmp_path):
    paths = _write_inputs(tmp_path)
    os.remove(paths.long_wave_radiation)
    with pytest.raises(FileNotFoundError, match="long_wave_radiation"):
        load_climate_and_soil_data(paths)


# --- create_test_data -------------------------------------------------------------


def test_create_test_data_refuses_a_soil_grid_without_valid_cells(tmp_path):
    paths = _write_inputs(tmp_path, soil_code=np.zeros((LAT.size, LON.size), dtype="int32"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="has no valid cell") as exc:
            create_test_data(paths, n_cells=3)
    assert paths.soil_code in str(exc.value)


def test_create_test_data_keeps_every_valid_cell_when_fewer_than_requested(tmp_path):
    paths = _write_inputs(tmp_path)
    reduced, registry = create_test_data(paths, n_cells=1000)
    assert registry.get_valid_mask().sum() == LAT.size * LON.size
    np.testing.assert_allclose(reduced["soil_code"]["latitude"].values, LAT)
    np.testing.assert_allclose(reduced["soil_code"]["longitude"].values, LON)


def test_create_test_data_masks_unselected_cells_with_the_integer_sentinel(tmp_path):
    paths = _write_inputs(tmp_path)
    reduced, registry = create_test_data(paths, n_cells=6)
    # row-major: all of row 0 (4 cells) and the first two of row 1 -> rows 0-1, all columns
    soil = reduced["soil_code"]["soil_code"]
    assert soil.dtype == np.int32
    assert soil.encoding["_FillValue"] == INT_SENTINEL
    expected = np.array([[1, 2, 3, 4], [5, 6, INT_SENTINEL, INT_SENTINEL]])
    np.testing.assert_array_equal(soil.values, expected)

    pr = reduced["precipitation"]["precipitation"].values
    assert pr.shape == (NT, 2, LON.size)
    assert np.isnan(pr[:, 1, 2:]).all()
    np.testing.assert_allclose(pr[:, 0, :], _climate("p")["p"].values[:, 0, :])

    ids = reduced["soil_code"]["original_cell_id"].values
    np.testing.assert_array_equal(ids, [[0, 1, 2, 3], [4, 5, -1, -1]])
    assert registry.get_valid_mask().sum() == 6


def test_create_test_data_with_use_nan_keeps_soil_code_as_float_with_nan(tmp_path):
    paths = _write_inputs(tmp_path)
    reduced, registry = create_test_data(paths, n_cells=2, pick_last=True, use_nan=True)
    soil = reduced["soil_code"]["soil_code"]
    assert np.issubdtype(soil.dtype, np.floating)
    # the last two valid cells sit at the end of the last row
    np.testing.assert_allclose(reduced["soil_code"]["latitude"].values, [41.0])
    np.testing.assert_allclose(reduced["soil_code"]["longitude"].values, [11.0, 11.5])
    np.testing.assert_array_equal(soil.values, [[11.0, 12.0]])
    assert registry.get_valid_mask().sum() == 2


def test_create_test_data_writes_reduced_files_with_sentinels(tmp_path):
    paths = _write_inputs(tmp_path / "in")
    out_dir = str(tmp_path / "out" / "nested")
    create_test_data(paths, n_cells=6, out_dir=out_dir)

    written = sorted(os.listdir(out_dir))
    assert written == sorted(
        f"{k}_test.nc"
        for k in (
            "precipitation",
            "temperature",
            "short_wave_radiation",
            "long_wave_radiation",
            "soil_code",
            "soil_depth",
        )
    )
    with xr.open_dataset(os.path.join(out_dir, "soil_code_test.nc"), mask_and_scale=False) as ds:
        assert ds["soil_code"].dtype == np.int32
        assert ds["soil_code"].attrs["_FillValue"] == INT_SENTINEL
        assert ds["soil_code"].attrs["missing_value"] == INT_SENTINEL
        np.testing.assert_array_equal(ds["soil_code"].values[1], [5, 6, INT_SENTINEL, INT_SENTINEL])
        assert ds["original_cell_id"].dtype == np.int32
        np.testing.assert_array_equal(
            ds["original_cell_id"].values, [[0, 1, 2, 3], [4, 5, INT_SENTINEL, INT_SENTINEL]]
        )
        assert ds["latitude"].dtype == np.float32
    with xr.open_dataset(
        os.path.join(out_dir, "precipitation_test.nc"), mask_and_scale=False
    ) as ds:
        pr = ds["precipitation"]
        assert pr.dtype == np.float64
        assert pr.attrs["_FillValue"] == FLOAT_SENTINEL
        assert (pr.values[:, 1, 2:] == FLOAT_SENTINEL).all()
        assert not np.isnan(pr.values).any()


def test_reduced_files_store_coordinates_without_a_fill_value(tmp_path):
    """CF conventions forbid missing values in coordinate variables."""
    paths = _write_inputs(tmp_path / "in")
    out_dir = str(tmp_path / "out")
    create_test_data(paths, n_cells=6, out_dir=out_dir)
    with xr.open_dataset(os.path.join(out_dir, "soil_code_test.nc"), mask_and_scale=False) as ds:
        assert "_FillValue" not in ds["latitude"].attrs
        assert "_FillValue" not in ds["longitude"].attrs


def test_reduced_files_written_with_use_nan_reload_as_nan(tmp_path):
    paths = _write_inputs(tmp_path / "in")
    out_dir = str(tmp_path / "out")
    create_test_data(paths, n_cells=6, out_dir=out_dir, use_nan=True)
    with xr.open_dataset(os.path.join(out_dir, "soil_code_test.nc")) as ds:
        soil = ds["soil_code"].values
        np.testing.assert_array_equal(soil[0], [1, 2, 3, 4])
        assert np.isnan(soil[1, 2:]).all()
    with xr.open_dataset(os.path.join(out_dir, "temperature_test.nc"), mask_and_scale=False) as ds:
        assert ds["temperature"].dtype == np.float64
        assert np.isnan(ds["temperature"].values[:, 1, 2:]).all()
        assert "missing_value" not in ds["temperature"].attrs


def test_write_reduced_finds_coordinates_by_name_fragment_and_stores_them_as_float32(tmp_path):
    ds = xr.Dataset(
        {"v": (("nav_lat", "nav_lon"), np.array([[1.0, np.nan]]))},
        coords={"nav_lat": [1.0], "nav_lon": [2.0, 3.0]},
    )
    L._write_reduced({"thing": ds}, str(tmp_path), use_nan=False)
    with xr.open_dataset(tmp_path / "thing_test.nc", mask_and_scale=False) as back:
        assert back["nav_lat"].dtype == np.float32
        assert back["nav_lon"].dtype == np.float32
        assert back["v"].values.tolist() == [[1.0, FLOAT_SENTINEL]]


def test_float_sentinel_survives_a_float32_round_trip_exactly():
    assert float(np.float32(FLOAT_SENTINEL)) == FLOAT_SENTINEL
    assert FLOAT_SENTINEL < 0
    assert INT_SENTINEL == -9999


# --- create_test_data_by_latlon_range -------------------------------------------


def test_latlon_range_accepts_the_latitude_bounds_in_either_order(tmp_path):
    paths = _write_inputs(tmp_path)
    reduced, registry = create_test_data_by_latlon_range(
        paths, lat_range=(41.0, 40.5), lon_range=(10.5, 11.0)
    )
    for ds in reduced.values():
        np.testing.assert_allclose(ds["latitude"].values, [40.5, 41.0])
        np.testing.assert_allclose(ds["longitude"].values, [10.5, 11.0])
    np.testing.assert_array_equal(reduced["soil_code"]["soil_code"].values, [[6, 7], [10, 11]])
    np.testing.assert_array_equal(
        reduced["temperature"]["original_cell_id"].values, [[0, 1], [2, 3]]
    )
    assert registry.get_valid_mask().sum() == 4


def test_latlon_range_wraps_across_the_dateline_when_lon_min_exceeds_lon_max(tmp_path):
    lon = np.array([-179.5, -179.0, 0.0, 179.0, 179.5])
    overrides = {
        "precipitation": _climate("precipitation", lon=lon),
        "temperature": _climate("temperature", lon=lon),
        "short_wave_radiation": _climate("short_wave_radiation", lon=lon),
        "long_wave_radiation": _climate("long_wave_radiation", lon=lon),
        "soil_code": _soil("soil_code", np.ones((LAT.size, lon.size), "int32"), lon=lon),
        "soil_depth": _soil("soil_depth", np.ones((LAT.size, lon.size)), lon=lon),
    }
    paths = _write_inputs(tmp_path, overrides=overrides)
    reduced, _ = create_test_data_by_latlon_range(
        paths, lat_range=(40.0, 40.0), lon_range=(179.0, -179.0)
    )
    np.testing.assert_allclose(
        reduced["soil_code"]["longitude"].values, [-179.5, -179.0, 179.0, 179.5]
    )
    np.testing.assert_allclose(reduced["soil_code"]["latitude"].values, [40.0])


def test_latlon_range_refuses_a_box_with_no_grid_cell(tmp_path):
    paths = _write_inputs(tmp_path)
    with pytest.raises(ValueError, match=r"No grid cells found within lat \[0,1\]"):
        create_test_data_by_latlon_range(paths, lat_range=(0, 1), lon_range=(10, 11))


def test_latlon_range_writes_each_cut_dataset_when_given_an_out_dir(tmp_path):
    paths = _write_inputs(tmp_path / "in")
    out_dir = str(tmp_path / "out")
    create_test_data_by_latlon_range(
        paths, lat_range=(40.0, 40.0), lon_range=(10.0, 10.5), out_dir=out_dir
    )
    assert "soil_depth_test.nc" in os.listdir(out_dir)
    with xr.open_dataset(os.path.join(out_dir, "soil_depth_test.nc")) as ds:
        np.testing.assert_array_equal(ds["soil_depth"].values, [[1.5, 1.5]])
        np.testing.assert_array_equal(ds["original_cell_id"].values, [[0, 1]])
