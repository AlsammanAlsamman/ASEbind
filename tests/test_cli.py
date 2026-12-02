import json

import pytest
import yaml
from click.testing import CliRunner

from asebind.cli import cli


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    for k in [k for k in __import__("os").environ if k.startswith("ASEBIND_")]:
        monkeypatch.delenv(k)
    runner = CliRunner()
    return lambda *args: runner.invoke(cli, list(args), catch_exceptions=False)


def test_version(run):
    r = run("--version")
    assert r.exit_code == 0 and "asebind" in r.output


def test_config_show_sources(run, monkeypatch):
    monkeypatch.setenv("ASEBIND_EXECUTOR__WORKERS", "7")
    r = run("--set", "model.name=test", "config", "show")
    assert r.exit_code == 0
    lines = {ln.split()[0]: ln for ln in r.output.splitlines() if ln and not ln.startswith("#")}
    assert "[cli]" in lines["model.name"]
    assert "[env:ASEBIND_EXECUTOR__WORKERS]" in lines["executor.workers"]
    assert "[default]" in lines["input.kind"]


def test_config_show_yaml_roundtrip(run):
    r = run("config", "show", "--format", "yaml")
    assert yaml.safe_load(r.output)["executor"]["kind"] == "local"


def test_config_init_then_used(run, tmp_path):
    assert run("config", "init").exit_code == 0
    assert (tmp_path / "asebind.yaml").exists()
    assert run("config", "init").exit_code != 0  # refuses to overwrite
    r = run("config", "show")
    assert "yaml:" in r.output.splitlines()[0]


def test_invalid_config_is_a_clean_error(run):
    r = run("--set", "executor.kind=pbs", "config", "show")
    assert r.exit_code == 1
    assert "executor.kind" in r.output and "[set by cli]" in r.output


def test_doctor_writes_run_record(run, tmp_path):
    r = run(
        "--tool",
        "fimo=/no/such/fimo",
        "--set",
        f"resources.dir={tmp_path / 'res'}",
        "doctor",
        "--out",
        str(tmp_path / "out"),
    )
    assert r.exit_code == 0, r.output
    assert "tools" in r.output and "fimo" in r.output
    rec = json.loads((tmp_path / "out" / "asebind_run.json").read_text())
    assert rec["config"]["tools"]["fimo"]["path"] == "/no/such/fimo"
    assert rec["config_sources"]["tools.fimo.path"] == "cli"
    assert {t["name"] for t in rec["tools"]} >= {"fimo", "bedtools", "samtools"}
    assert "pydantic" in rec["packages"]


def test_doctor_strict_fails_on_missing_tool(run):
    r = run("--set", "tools={ghost: {executable: asebind-no-such-tool}}", "doctor", "--strict")
    assert r.exit_code == 1


@pytest.mark.parametrize("cmd", ["fetch", "predict", "ase", "compare", "report"])
def test_planned_commands_say_so(run, cmd):
    r = run(cmd, "--anything")
    assert r.exit_code == 2
