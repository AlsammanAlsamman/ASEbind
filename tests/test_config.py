from pathlib import Path

import pytest
import yaml

from asebind.config import (
    AsebindConfig,
    ConfigError,
    example_yaml,
    find_yaml,
    parse_value,
    resolve,
)

REPO = Path(__file__).resolve().parents[1]


def _resolve(tmp_path, **kw):
    kw.setdefault("environ", {})
    kw.setdefault("cwd", tmp_path)
    kw.setdefault("home", tmp_path / "home")
    return resolve(**kw)


def test_defaults_only(tmp_path):
    rc = _resolve(tmp_path)
    assert rc.config == AsebindConfig()
    assert rc.yaml_path is None
    assert all(src == "default" for _, _, src in rc.leaves())


def test_precedence_yaml_env_cli(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text("executor:\n  workers: 8\n  kind: slurm\nmodel:\n  min_motif_p: 0.05\n")
    rc = _resolve(
        tmp_path,
        config_path=y,
        environ={"ASEBIND_EXECUTOR__WORKERS": "16", "ASEBIND_MODEL__NAME": "x", "OTHER": "1"},
        sets=["executor.workers=32"],
    )
    c = rc.config
    assert c.executor.workers == 32
    assert c.executor.kind == "slurm"
    assert c.model.name == "x"
    assert c.model.min_motif_p == 0.05
    src = {k: s for k, _, s in rc.leaves()}
    assert src["executor.workers"] == "cli"
    assert src["executor.kind"] == f"yaml:{y}"
    assert src["model.name"] == "env:ASEBIND_MODEL__NAME"
    assert src["input.kind"] == "default"


def test_yaml_discovery_order(tmp_path):
    home = tmp_path / "home"
    (home / ".config" / "asebind").mkdir(parents=True)
    user = home / ".config" / "asebind" / "config.yaml"
    user.write_text("tmp_dir: /u\n")
    assert find_yaml(None, cwd=tmp_path, home=home) == user
    local = tmp_path / "asebind.yaml"
    local.write_text("tmp_dir: /l\n")
    assert find_yaml(None, cwd=tmp_path, home=home) == local
    with pytest.raises(ConfigError, match="not found"):
        find_yaml(tmp_path / "nope.yaml")


def test_tool_flags_and_new_tool(tmp_path):
    rc = _resolve(tmp_path, tools=["fimo=/opt/meme/bin"], tool_modules=["bcftools=bcftools/1.19"])
    assert rc.config.tools["fimo"].path == "/opt/meme/bin"
    assert rc.config.tools["fimo"].module == "meme/5.1.1"  # default kept
    assert rc.config.tools["bcftools"].module == "bcftools/1.19"


def test_env_tool_module(tmp_path):
    rc = _resolve(tmp_path, environ={"ASEBIND_TOOLS__FIMO__MODULE": "meme/5.5.0"})
    assert rc.config.tools["fimo"].module == "meme/5.5.0"


def test_lists_replace_and_inherit_source(tmp_path):
    rc = _resolve(tmp_path, sets=["tfs.include=[IRF1, IRF4]", "output.formats=[tsv]"])
    assert rc.config.tfs.include == ["IRF1", "IRF4"]
    assert rc.config.output.formats == ["tsv"]
    src = {k: s for k, _, s in rc.leaves()}
    assert src["tfs.include"] == "cli"


def test_parse_value():
    assert parse_value("null") is None
    assert parse_value("4") == 4
    assert parse_value("true") is True
    assert parse_value("02:00:00") == "02:00:00"
    assert parse_value("C:/data/x") == "C:/data/x"
    assert parse_value("meme/5.1.1") == "meme/5.1.1"
    assert parse_value("[a, b]") == ["a", "b"]


@pytest.mark.parametrize(
    "override, key",
    [
        ("executor.kind=pbs", "executor.kind"),
        ("input.window=50", "input.window"),
        ("model.min_motif_p=0", "model.min_motif_p"),
        ("input.typo=1", "input.typo"),
    ],
)
def test_invalid_values_name_key_and_source(tmp_path, override, key):
    with pytest.raises(ConfigError) as e:
        _resolve(tmp_path, sets=[override])
    assert key in str(e.value)
    assert "[set by cli]" in str(e.value)


def test_bad_yaml(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text("- just\n- a list\n")
    with pytest.raises(ConfigError, match="mapping"):
        _resolve(tmp_path, config_path=y)


def test_slurm_time_from_env_stays_text(tmp_path):
    rc = _resolve(tmp_path, environ={"ASEBIND_EXECUTOR__SLURM__TIME": "12:00:00"})
    assert rc.config.executor.slurm.time == "12:00:00"


def test_example_yaml_is_valid_and_matches_repo_copy(tmp_path):
    text = example_yaml()
    assert text == (REPO / "config" / "asebind.example.yaml").read_text(encoding="utf-8")
    AsebindConfig.model_validate(yaml.safe_load(text))
