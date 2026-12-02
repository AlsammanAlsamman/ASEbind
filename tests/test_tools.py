import subprocess

from asebind.config import ToolConfig
from asebind.tools import resolve_tool


def _runner(responses):
    """Fake subprocess runner: maps a predicate on the argv to (returncode, stdout)."""
    calls = []

    def run(cmd, timeout):
        calls.append(list(cmd))
        for pred, (rc, out) in responses:
            if pred(cmd):
                return subprocess.CompletedProcess(cmd, rc, out, "")
        return subprocess.CompletedProcess(cmd, 127, "", "not found")

    run.calls = calls
    return run


def test_explicit_path_wins(tmp_path):
    exe = tmp_path / "fimo"
    exe.write_text("")
    run = _runner([(lambda c: c[0] == str(exe), (0, "5.1.1\n"))])
    t = resolve_tool(
        "fimo",
        ToolConfig(path=str(tmp_path), module="meme/5.1.1"),
        runner=run,
        which=lambda n: "/usr/bin/" + n,
    )
    assert t.found and t.method == "path" and t.executable == str(exe) and t.version == "5.1.1"


def test_bad_path_falls_back_to_module():
    run = _runner(
        [
            (lambda c: "command -v" in c[-1], (0, "/sw/meme/bin/fimo\n")),
            (lambda c: "--version" in c[-1], (0, "5.1.1\n")),
        ]
    )
    t = resolve_tool(
        "fimo",
        ToolConfig(path="/no/such/dir", module="meme/5.1.1"),
        runner=run,
        which=lambda n: "/bin/bash" if n == "bash" else None,
    )
    assert t.found and t.method == "module"
    assert t.version == "5.1.1"
    assert any("has no fimo" in x for x in t.tried)
    argv = t.argv(["--text", "m.meme", "s.fa"])
    assert argv[:2] == ["/bin/bash", "-lc"]
    assert "module load meme/5.1.1" in argv[2]
    assert "unset PYTHONPATH PYTHONHOME" in argv[2]
    assert argv[2].endswith("fimo --text m.meme s.fa")


def test_module_without_bash_then_path():
    run = _runner([(lambda c: True, (0, "bedtools v2.31.0\n"))])
    t = resolve_tool(
        "bedtools",
        ToolConfig(module="bedtools/2.31"),
        runner=run,
        which=lambda n: "/usr/bin/bedtools" if n == "bedtools" else None,
    )
    assert t.method == "PATH"
    assert t.version == "bedtools v2.31.0"
    assert "no bash" in t.tried[0]


def test_conda_prefix_vs_name():
    run = _runner([(lambda c: c[:2] == ["/c/conda", "run"], (0, "samtools 1.19\n"))])
    which = lambda n: "/c/conda" if n == "conda" else None  # noqa: E731
    by_name = resolve_tool("samtools", ToolConfig(conda_env="bio"), runner=run, which=which)
    by_prefix = resolve_tool("samtools", ToolConfig(conda_env="/envs/bio"), runner=run, which=which)
    assert by_name.prefix == ["/c/conda", "run", "-n", "bio"]
    assert by_prefix.prefix == ["/c/conda", "run", "-p", "/envs/bio"]
    assert by_name.argv(["view"]) == ["/c/conda", "run", "-n", "bio", "samtools", "view"]


def test_container_apptainer():
    run = _runner([(lambda c: c[1] == "exec", (0, "MEME 5.5\n"))])
    t = resolve_tool(
        "fimo",
        ToolConfig(container="meme.sif"),
        runner=run,
        which=lambda n: "/usr/bin/apptainer" if n == "apptainer" else None,
    )
    assert t.method == "container"
    assert t.argv(["x"]) == ["/usr/bin/apptainer", "exec", "meme.sif", "fimo", "x"]


def test_not_found_reports_every_attempt():
    t = resolve_tool(
        "fimo",
        ToolConfig(path="/x", module="meme/5.1.1", conda_env="e"),
        runner=_runner([]),
        which=lambda n: None,
    )
    assert not t.found
    assert len(t.tried) == 4
    try:
        t.argv([])
    except RuntimeError as e:
        assert "not found" in str(e)
    else:
        raise AssertionError("argv should fail for a missing tool")


def test_custom_executable_name():
    t = resolve_tool(
        "meme_fimo",
        ToolConfig(executable="fimo"),
        runner=_runner([]),
        which=lambda n: "/bin/fimo" if n == "fimo" else None,
    )
    assert t.found and t.executable == "/bin/fimo"
