import importlib

from typer.testing import CliRunner

from climclusterpy.cli import app


def test_cli_help_displays_commands():
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])  # explicit help shows commands
    assert result.exit_code == 0
    text = result.stdout
    for cmd in [
        "version",
        "create-clusters",
        "reconstruct-grid",
        "cluster",
        "supervision",
    ]:
        assert cmd in text


def test_version_command_prints_version():
    runner = CliRunner()
    result = runner.invoke(app, ["version"])  # prints version
    assert result.exit_code == 0
    expected = importlib.import_module("climclusterpy").__version__
    assert result.stdout.strip() == expected
