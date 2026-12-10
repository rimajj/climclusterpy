"""Unit tests for ``climclusterpy.io.clm`` -- the wrapper around LPJmL's cdf2clm/cdf2soil.

The real tools are never needed: small shell scripts stand in for them. Each fake
records the arguments it was called with (one per line) and creates the output files
the real tool would write, so the tests check the command line the wrapper builds,
where it finds the tools, and what it says when they are missing or fail.
"""

from __future__ import annotations

import os
import stat
import subprocess

import numpy as np
import pytest
import xarray as xr

import climclusterpy.io.clm as clm
from climclusterpy.io.clm import CLMConverter, convert_netcdf_to_clm

# The stand-in tools are bash scripts, and the converter itself calls /bin/bash -lc: neither
# runs on Windows (finding 3.32).
pytestmark = pytest.mark.skipif(
    __import__("sys").platform == "win32", reason="LPJmL tools and bash are POSIX-only"
)

_FAKE_TOOL = """#!/bin/bash
printf '%s\\n' "$0" "$@" > "$CCP_FAKE_LOG/${0##*/}.args"
for a in "$@"; do case "$a" in *.clm|*.bin) : > "$a";; esac; done
if [ -n "$CCP_FAKE_FAIL" ]; then
    echo "error while loading shared libraries: libnetcdf.so.19" >&2
    exit 127
fi
"""


def _install(folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = folder / name
        path.write_text(_FAKE_TOOL)
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return folder


# Captured before the autouse fixture below replaces it on the class.
_REAL_COMMAND_EXISTS_LOGIN = CLMConverter._command_exists_login


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """No LPJmL installation visible: no $LPJROOT, a PATH holding nothing, a log folder."""
    log = tmp_path / "log"
    log.mkdir()
    empty = tmp_path / "empty_path"
    empty.mkdir()
    monkeypatch.delenv("LPJROOT", raising=False)
    # A BASH_ENV start-up file (environment modules set one) would run inside the fakes.
    monkeypatch.delenv("BASH_ENV", raising=False)
    monkeypatch.delenv("CCP_FAKE_FAIL", raising=False)
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("CCP_FAKE_LOG", str(log))
    # Never fall through to the user's login shell, which may load a real LPJmL module.
    monkeypatch.setattr(CLMConverter, "_command_exists_login", lambda self, name: False)
    return log


def _called(log, tool):
    """(path of the fake that ran, its arguments) -- or None if it never ran."""
    f = log / f"{tool}.args"
    if not f.exists():
        return None
    lines = f.read_text().splitlines()
    return lines[0], lines[1:]


def _grid_nc(path, lats=(50.0, 50.5, 51.0), lons=(10.0, 10.5, 11.0, 11.5), var="soil_code"):
    lats, lons = np.asarray(lats), np.asarray(lons)
    xr.Dataset(
        {var: (("lat", "lon"), np.ones((lats.size, lons.size), "float32"))},
        coords={"lat": lats, "lon": lons},
    ).to_netcdf(path)
    return str(path)


# ----------------------------------------------------------------- finding the tools


def test_tools_are_found_in_the_documented_order(tmp_path, isolated_env, monkeypatch):
    explicit = _install(tmp_path / "explicit", "cdf2clm")
    tools_dir = _install(tmp_path / "tools", "cdf2clm")
    lpjroot = tmp_path / "lpjml"
    _install(lpjroot / "bin", "cdf2clm")
    on_path = _install(tmp_path / "onpath", "cdf2clm")
    monkeypatch.setenv("LPJROOT", str(lpjroot))
    monkeypatch.setenv("PATH", str(on_path))

    def found(**kw):
        return CLMConverter(check_tools=False, **kw)._resolved_bins["cdf2clm"]

    assert found(cdf2clm_path=str(explicit / "cdf2clm"), tools_dir=str(tools_dir)) == str(
        explicit / "cdf2clm"
    )
    assert found(tools_dir=str(tools_dir)) == str(tools_dir / "cdf2clm")
    assert found() == str(lpjroot / "bin" / "cdf2clm")
    monkeypatch.delenv("LPJROOT")
    assert found() == str(on_path / "cdf2clm")


def test_an_explicit_path_that_does_not_exist_is_refused(tmp_path):
    # Falling back to another copy would quietly run a tool the caller did not name.
    tools_dir = _install(tmp_path / "tools", "cdf2clm", "cdf2soil")
    for kw in ("cdf2clm_path", "cdf2soil_path"):
        with pytest.raises(FileNotFoundError, match=f"{kw}=.*does not exist"):
            CLMConverter(**{kw: str(tmp_path / "nowhere" / "tool")}, tools_dir=str(tools_dir))


def test_the_child_process_sees_tools_dir_and_lpjroot_bin_on_its_path(tmp_path, monkeypatch):
    monkeypatch.setenv("LPJROOT", str(tmp_path / "lpjml"))
    conv = CLMConverter(check_tools=False, tools_dir=str(tmp_path / "tools"))
    parts = conv._base_env["PATH"].split(os.pathsep)
    assert parts[:2] == [str(tmp_path / "tools"), str(tmp_path / "lpjml" / "bin")]


def test_tools_found_only_by_a_login_shell_count_as_available(monkeypatch):
    monkeypatch.setattr(CLMConverter, "_command_exists_login", lambda self, name: True)
    conv = CLMConverter()
    assert conv._resolved_bins == {"cdf2soil": None, "cdf2clm": None}
    assert conv.tools_available


def test_login_shell_lookup_asks_bash_for_the_quoted_command(monkeypatch):
    calls = []

    def fake_run(args, **kw):
        calls.append((args, kw))
        return subprocess.CompletedProcess(args, 1)

    conv = CLMConverter(check_tools=False)
    monkeypatch.setattr(clm.subprocess, "run", fake_run)
    # The autouse fixture replaced the method on the class; call the real one.
    assert _REAL_COMMAND_EXISTS_LOGIN(conv, "cdf2clm") is False
    ((args, kw),) = calls
    assert args[:2] == ["/bin/bash", "-lc"]
    assert args[2] == "command -v cdf2clm >/dev/null 2>&1"
    assert kw["env"] is conv._base_env


def test_login_shell_lookup_without_bash_reports_not_found(monkeypatch):
    def no_bash(*a, **kw):
        raise FileNotFoundError("/bin/bash")

    conv = CLMConverter(check_tools=False)
    monkeypatch.setattr(clm.subprocess, "run", no_bash)
    assert _REAL_COMMAND_EXISTS_LOGIN(conv, "cdf2soil") is False


# ------------------------------------------------------------- missing tools: message


def test_missing_tool_message_says_where_it_looked_and_what_to_do(tmp_path):
    conv = CLMConverter(tools_dir=str(tmp_path / "t"))
    assert not conv.tools_available
    soil = _grid_nc(tmp_path / "soil_code.nc")
    with pytest.raises(RuntimeError) as err:
        conv.convert_soil_code(soil, str(tmp_path / "out"))
    msg = str(err.value)
    assert "'cdf2soil' was not found" in msg
    assert f"tools_dir={tmp_path / 't'}" in msg
    assert "$LPJROOT is not set" in msg
    assert "set LPJROOT" in msg and "tools_dir=" in msg
    assert not (tmp_path / "out").exists()


def test_missing_tool_message_names_lpjroot_bin_when_set(tmp_path, monkeypatch):
    monkeypatch.setenv("LPJROOT", str(tmp_path / "lpjml"))
    conv = CLMConverter()
    soil = _grid_nc(tmp_path / "temperature.nc")
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    with pytest.raises(RuntimeError, match="'cdf2clm' was not found") as err:
        conv.convert_climate_file(soil, str(grid), str(tmp_path / "out"))
    assert f"$LPJROOT/bin ({tmp_path / 'lpjml' / 'bin'})" in str(err.value)


# ----------------------------------------------------------- building the commands


@pytest.fixture
def tools(tmp_path):
    return _install(tmp_path / "tools", "cdf2clm", "cdf2soil")


def test_soil_conversion_command_and_outputs(tmp_path, tools, isolated_env):
    (tmp_path / "in").mkdir()
    soil = _grid_nc(tmp_path / "in" / "soil_code_halfdeg.nc")
    out = tmp_path / "out"
    result = CLMConverter(tools_dir=str(tools)).convert_soil_code(soil, str(out))

    grid, soilbin = str(out / "soil_code_halfdeg.grid.clm"), str(out / "soil_code_halfdeg.soil.bin")
    assert result == {"grid_file": grid, "soil_file": soilbin}
    exe, args = _called(isolated_env, "cdf2soil")
    assert exe == str(tools / "cdf2soil")
    # -float keeps coordinates exact; the tools' integer path truncates them.
    assert args == ["-float", "-var", "soil_code", soil, grid, soilbin]
    assert os.path.exists(grid)


def test_soil_conversion_honours_variable_name_and_prefix(tmp_path, tools, isolated_env):
    soil = _grid_nc(tmp_path / "soil.nc", var="texture")
    result = CLMConverter(tools_dir=str(tools)).convert_soil_code(
        soil, str(tmp_path / "out"), var_name="texture", output_prefix="run1"
    )
    assert result["grid_file"].endswith("run1.grid.clm")
    _, args = _called(isolated_env, "cdf2soil")
    assert args[:3] == ["-float", "-var", "texture"]


@pytest.mark.parametrize(
    ("stem", "var", "units"),
    [
        ("temperature_2000", "temperature", "celsius"),
        ("precipitation", "precipitation", "mm/day"),
        ("short_wave_radiation", "short_wave_radiation", "W/m2"),
        ("long_wave_radiation", "long_wave_radiation", "W/m2"),
    ],
)
def test_climate_variable_and_units_are_read_from_the_file_name(
    tmp_path, tools, isolated_env, stem, var, units
):
    nc = _grid_nc(tmp_path / f"{stem}.nc", var=var)
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    out = tmp_path / "out"
    clm_file = CLMConverter(tools_dir=str(tools)).convert_climate_file(nc, str(grid), str(out))

    assert clm_file == str(out / f"{stem}.clm")
    _, args = _called(isolated_env, "cdf2clm")
    assert args == ["-float", "-var", var, "-units", units, "-o", clm_file, str(grid), nc]


def test_explicit_variable_units_and_prefix_win_over_the_file_name(tmp_path, tools, isolated_env):
    nc = _grid_nc(tmp_path / "temperature.nc", var="tas")
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    clm_file = CLMConverter(tools_dir=str(tools)).convert_climate_file(
        nc, str(grid), str(tmp_path), var_name="tas", units="K", output_prefix="tas_k"
    )
    assert clm_file == str(tmp_path / "tas_k.clm")
    _, args = _called(isolated_env, "cdf2clm")
    assert args[:5] == ["-float", "-var", "tas", "-units", "K"]


def test_an_unrecognised_file_name_passes_no_variable_or_units(tmp_path, tools, isolated_env):
    nc = _grid_nc(tmp_path / "wind.nc", var="sfcwind")
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    clm_file = CLMConverter(tools_dir=str(tools)).convert_climate_file(nc, str(grid), str(tmp_path))
    _, args = _called(isolated_env, "cdf2clm")
    assert args == ["-float", "-o", clm_file, str(grid), nc]


def test_soil_depth_file_name_is_recognised(tools):
    assert CLMConverter(tools_dir=str(tools))._detect_variable_info("soil_depth_v2") == (
        "soil_depth",
        "m",
    )


def test_a_tool_not_found_directly_is_run_through_a_login_shell(tmp_path, monkeypatch):
    monkeypatch.setattr(CLMConverter, "_command_exists_login", lambda self, name: True)
    conv = CLMConverter()
    calls = []

    def fake_run(args, **kw):
        calls.append((args, kw))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(clm.subprocess, "run", fake_run)
    (tmp_path / "my data").mkdir()
    nc = _grid_nc(tmp_path / "my data" / "temperature.nc")
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    conv.convert_climate_file(nc, str(grid), str(tmp_path / "out"))

    ((args, kw),) = calls
    assert args[:2] == ["/bin/bash", "-lc"]
    # The path with a space survives the shell as one argument.
    assert args[2].startswith("cdf2clm -float -var temperature -units celsius -o ")
    assert f"'{nc}'" in args[2]
    assert kw["check"] is True and kw["cwd"] == str(tmp_path / "out")


# ------------------------------------------------------------------- failures


def test_a_failing_tool_raises_with_the_tools_own_message(tmp_path, tools, monkeypatch):
    monkeypatch.setenv("CCP_FAKE_FAIL", "1")
    conv = CLMConverter(tools_dir=str(tools))
    nc = _grid_nc(tmp_path / "temperature.nc")
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    with pytest.raises(RuntimeError, match="cdf2clm conversion failed") as err:
        conv.convert_climate_file(nc, str(grid), str(tmp_path / "out"))
    assert "cdf2clm said:" in str(err.value)
    assert "error while loading shared libraries: libnetcdf.so.19" in str(err.value)
    assert isinstance(err.value.__cause__, subprocess.CalledProcessError)

    with pytest.raises(RuntimeError, match="cdf2soil said: error while loading shared libraries"):
        conv.convert_soil_code(_grid_nc(tmp_path / "soil_code.nc"), str(tmp_path / "out"))


def test_missing_input_and_grid_files_are_reported(tmp_path, tools):
    conv = CLMConverter(tools_dir=str(tools))
    with pytest.raises(FileNotFoundError, match="Input file not found"):
        conv.convert_soil_code(str(tmp_path / "nope.nc"), str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Input file not found"):
        conv.convert_climate_file(str(tmp_path / "nope.nc"), "g", str(tmp_path))
    nc = _grid_nc(tmp_path / "temperature.nc")
    with pytest.raises(FileNotFoundError, match="Grid file not found"):
        conv.convert_climate_file(nc, str(tmp_path / "missing.grid.clm"), str(tmp_path))


def test_an_uneven_axis_is_refused_before_the_tool_runs(tmp_path, tools, isolated_env):
    uneven = _grid_nc(tmp_path / "soil_code.nc", lats=(50.0, 50.5, 51.25, 51.75))
    with pytest.raises(ValueError, match="not uniformly spaced"):
        CLMConverter(tools_dir=str(tools)).convert_soil_code(uneven, str(tmp_path / "out"))
    assert _called(isolated_env, "cdf2soil") is None


# ------------------------------------------------------- convert_netcdf_to_clm


def test_round_trip_converts_the_soil_grid_first_and_climate_against_it(
    tmp_path, tools, isolated_env
):
    soil = _grid_nc(tmp_path / "soil_code.nc")
    tas = _grid_nc(tmp_path / "temperature.nc", var="temperature")
    pr = _grid_nc(tmp_path / "precipitation.nc", var="precipitation")
    out = tmp_path / "out"
    result = convert_netcdf_to_clm([tas, soil, pr], str(out), tools_dir=str(tools))

    grid = str(out / "soil_code.grid.clm")
    assert result == {
        soil: grid,
        tas: str(out / "temperature.clm"),
        pr: str(out / "precipitation.clm"),
    }
    _, clm_args = _called(isolated_env, "cdf2clm")
    assert clm_args[-2] == grid  # the last climate conversion used the soil grid


def test_against_an_existing_grid_no_soil_file_is_needed(tmp_path, tools, isolated_env):
    tas = _grid_nc(tmp_path / "temperature.nc", var="temperature")
    grid = tmp_path / "given.grid.clm"
    grid.touch()
    result = convert_netcdf_to_clm(tas, str(tmp_path / "out"), str(grid), tools_dir=str(tools))
    assert result == {tas: str(tmp_path / "out" / "temperature.clm")}
    assert _called(isolated_env, "cdf2soil") is None


def test_missing_inputs_are_listed(tmp_path, tools):
    with pytest.raises(FileNotFoundError, match=r"nope\.nc"):
        convert_netcdf_to_clm([str(tmp_path / "nope.nc")], str(tmp_path), tools_dir=str(tools))


def test_grid_file_and_soil_code_file_together_are_refused(tmp_path, tools):
    tas = _grid_nc(tmp_path / "temperature.nc")
    with pytest.raises(ValueError, match="not both"):
        convert_netcdf_to_clm(
            tas, str(tmp_path), grid_file=tas, soil_code_file=tas, tools_dir=str(tools)
        )


def test_no_grid_source_is_refused(tmp_path, tools):
    tas = _grid_nc(tmp_path / "temperature.nc")
    with pytest.raises(RuntimeError, match="No soil-code file"):
        convert_netcdf_to_clm(tas, str(tmp_path), tools_dir=str(tools))
    with pytest.raises(FileNotFoundError, match="soil_code_file not found"):
        convert_netcdf_to_clm(
            tas, str(tmp_path), soil_code_file=str(tmp_path / "x.nc"), tools_dir=str(tools)
        )


def test_strict_failure_names_the_file(tmp_path, tools, monkeypatch):
    tas = _grid_nc(tmp_path / "temperature.nc")
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    monkeypatch.setenv("CCP_FAKE_FAIL", "1")
    with pytest.raises(RuntimeError, match=r"Failed to convert .*temperature\.nc to CLM"):
        convert_netcdf_to_clm(tas, str(tmp_path / "out"), str(grid), tools_dir=str(tools))


def test_non_strict_failure_leaves_a_gap_and_converts_the_rest(tmp_path, tools, monkeypatch):
    tas = _grid_nc(tmp_path / "temperature.nc")
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    monkeypatch.setenv("CCP_FAKE_FAIL", "1")
    result = convert_netcdf_to_clm(
        [tas], str(tmp_path / "out"), str(grid), strict=False, tools_dir=str(tools)
    )
    assert result == {tas: None}


def test_an_uneven_climate_axis_raises_value_error_as_documented(tmp_path, tools):
    tas = _grid_nc(tmp_path / "temperature.nc", lons=(10.0, 10.5, 11.25, 11.75))
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    with pytest.raises(ValueError, match="not uniformly spaced"):
        convert_netcdf_to_clm(tas, str(tmp_path / "out"), str(grid), tools_dir=str(tools))


def test_an_uneven_axis_is_never_swallowed_even_when_not_strict(tmp_path, tools):
    tas = _grid_nc(tmp_path / "temperature.nc", lons=(10.0, 10.5, 11.25, 11.75))
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    with pytest.raises(ValueError, match="not uniformly spaced"):
        convert_netcdf_to_clm(
            tas, str(tmp_path / "out"), str(grid), strict=False, tools_dir=str(tools)
        )


# ---------------------------------------------------- convert_netcdf_directory


def test_directory_conversion_uses_its_soil_code_file_as_the_grid(tmp_path, tools, isolated_env):
    src = tmp_path / "in"
    src.mkdir()
    soil = _grid_nc(src / "soil_code.nc")
    tas = _grid_nc(src / "temperature.nc", var="temperature")
    out = tmp_path / "out"
    result = CLMConverter(tools_dir=str(tools)).convert_netcdf_directory(str(src), str(out))
    assert result == {soil: str(out / "soil_code.grid.clm"), tas: str(out / "temperature.clm")}


def test_directory_conversion_errors(tmp_path, tools, monkeypatch):
    conv = CLMConverter(tools_dir=str(tools))
    src = tmp_path / "in"
    src.mkdir()
    with pytest.raises(FileNotFoundError, match="No NetCDF files"):
        conv.convert_netcdf_directory(str(src), str(tmp_path / "out"))

    tas = _grid_nc(src / "temperature.nc")
    with pytest.raises(RuntimeError, match="No soil_code file found"):
        conv.convert_netcdf_directory(str(src), str(tmp_path / "out"))
    with pytest.raises(FileNotFoundError, match="grid_file not found"):
        conv.convert_netcdf_directory(str(src), str(tmp_path / "out"), grid_file="missing.clm")

    grid = tmp_path / "g.grid.clm"
    grid.touch()
    monkeypatch.setenv("CCP_FAKE_FAIL", "1")
    conv = CLMConverter(tools_dir=str(tools))  # the child environment is taken at creation
    with pytest.raises(RuntimeError, match=r"Failed to convert .*temperature\.nc to CLM") as err:
        conv.convert_netcdf_directory(str(src), str(tmp_path / "out"), grid_file=str(grid))
    assert tas in str(err.value)


def test_directory_conversion_refuses_an_uneven_axis_before_writing(tmp_path, tools):
    src = tmp_path / "in"
    src.mkdir()
    _grid_nc(src / "soil_code.nc")
    _grid_nc(src / "temperature.nc", lons=(10.0, 10.5, 11.25, 11.75))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="not uniformly spaced"):
        CLMConverter(tools_dir=str(tools)).convert_netcdf_directory(str(src), str(out))
    assert not out.exists()


# ------------------------------------------- soil variable name and relative paths


def test_soil_variable_is_read_from_the_file_when_not_named_soil_code(
    tmp_path, tools, isolated_env
):
    """A generic input's soil field keeps its own name (here ``soil``) in the reduced file."""
    soil = _grid_nc(tmp_path / "soil_2000_clusters.nc", var="soil")
    result = convert_netcdf_to_clm(
        [], str(tmp_path / "out"), soil_code_file=soil, tools_dir=str(tools)
    )
    _, args = _called(isolated_env, "cdf2soil")
    assert args[:3] == ["-float", "-var", "soil"]
    assert result[soil].endswith("soil_2000_clusters.grid.clm")


def test_soil_code_is_preferred_and_soil_variable_overrides(tmp_path, tools, isolated_env):
    lats, lons = np.array([50.0, 50.5, 51.0]), np.array([10.0, 10.5, 11.0])
    grid = (("lat", "lon"), np.ones((3, 3), "float32"))
    path = str(tmp_path / "two.nc")
    xr.Dataset({"soil_code": grid, "depth": grid}, coords={"lat": lats, "lon": lons}).to_netcdf(
        path
    )
    convert_netcdf_to_clm([], str(tmp_path / "a"), soil_code_file=path, tools_dir=str(tools))
    assert _called(isolated_env, "cdf2soil")[1][2] == "soil_code"
    convert_netcdf_to_clm(
        [], str(tmp_path / "b"), soil_code_file=path, soil_variable="depth", tools_dir=str(tools)
    )
    assert _called(isolated_env, "cdf2soil")[1][2] == "depth"


def test_ambiguous_soil_variable_is_refused(tmp_path, tools):
    lats, lons = np.array([50.0, 50.5, 51.0]), np.array([10.0, 10.5, 11.0])
    grid = (("lat", "lon"), np.ones((3, 3), "float32"))
    path = str(tmp_path / "two.nc")
    xr.Dataset({"texture": grid, "depth": grid}, coords={"lat": lats, "lon": lons}).to_netcdf(path)
    with pytest.raises(ValueError, match="cannot tell which variable holds the soil code"):
        convert_netcdf_to_clm([], str(tmp_path / "o"), soil_code_file=path, tools_dir=str(tools))


def test_relative_paths_reach_the_tools_as_absolute_paths(
    tmp_path, tools, isolated_env, monkeypatch
):
    """The tools run inside ``output_dir``; a relative path would be resolved there."""
    monkeypatch.chdir(tmp_path)
    _grid_nc(tmp_path / "soil_code_x.nc")
    _grid_nc(tmp_path / "temperature_x.nc", var="temperature")
    result = convert_netcdf_to_clm(
        ["soil_code_x.nc", "temperature_x.nc"], "clustered_inputs/clm", tools_dir=str(tools)
    )
    out = tmp_path / "clustered_inputs" / "clm"
    assert result == {
        "soil_code_x.nc": str(out / "soil_code_x.grid.clm"),
        "temperature_x.nc": str(out / "temperature_x.clm"),
    }
    for tool in ("cdf2soil", "cdf2clm"):
        _, args = _called(isolated_env, tool)
        paths = [a for a in args if a.endswith((".nc", ".clm", ".bin"))]
        assert paths and all(os.path.isabs(a) for a in paths), args
    assert (out / "soil_code_x.grid.clm").exists() and (out / "temperature_x.clm").exists()


_REAL_TOOLS = os.path.join(os.environ.get("LPJROOT", ""), "bin")


def _real_tools_run() -> bool:
    exe = os.path.join(_REAL_TOOLS, "cdf2soil")
    if not os.path.isfile(exe):
        return False
    try:  # exit status 127 = a shared library is missing (no LPJmL module loaded)
        return subprocess.run([exe], capture_output=True, check=False).returncode != 127
    except OSError:
        return False


@pytest.mark.skipif(not _real_tools_run(), reason="LPJmL's cdf2soil is not installed/runnable")
def test_real_cdf2soil_with_generic_soil_name_and_relative_output(tmp_path, monkeypatch):
    """With the real tool: a soil variable called ``soil`` and a relative output folder."""
    monkeypatch.chdir(tmp_path)
    lats, lons = np.arange(50.25, 52, 0.5), np.arange(10.25, 12, 0.5)
    xr.Dataset(
        {"soil": (("lat", "lon"), np.ones((lats.size, lons.size), "float32"))},
        coords={"lat": lats, "lon": lons},
    ).to_netcdf("soil_small.nc")
    result = convert_netcdf_to_clm(
        [], "clustered_inputs/clm", soil_code_file="soil_small.nc", tools_dir=_REAL_TOOLS
    )
    grid = result["soil_small.nc"]
    assert os.path.isabs(grid) and os.path.getsize(grid) > 0


def test_only_the_missing_tool_is_named(tmp_path, monkeypatch):
    """cdf2soil present, cdf2clm missing: soil conversion is not refused, climate names cdf2clm (2.18)."""
    tools = tmp_path / "t"
    tools.mkdir()
    (tools / "cdf2soil").write_text("#!/bin/bash\nexit 0\n")
    (tools / "cdf2soil").chmod(0o755)
    monkeypatch.setattr(CLMConverter, "_command_exists_login", lambda self, name: False)
    conv = CLMConverter(tools_dir=str(tools))
    assert conv.tool_available == {"cdf2soil": True, "cdf2clm": False}
    clim = _grid_nc(tmp_path / "temperature.nc")
    grid = tmp_path / "g.grid.clm"
    grid.touch()
    with pytest.raises(RuntimeError, match="'cdf2clm' was not found"):
        conv.convert_climate_file(clim, str(grid), str(tmp_path / "out"))
