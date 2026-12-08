import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_wntr_graph_compatibility_prefers_current_api():
    from ptsnet.utils.wntr_compat import get_network_graph

    sentinel = object()

    class CurrentWntr:
        def to_graph(self):
            return sentinel

        def get_graph(self):
            raise AssertionError("deprecated graph API should not be called")

    assert get_network_graph(CurrentWntr()) is sentinel


def test_wntr_graph_compatibility_falls_back_for_older_api():
    from ptsnet.utils.wntr_compat import get_network_graph

    sentinel = object()

    class OlderWntr:
        def get_graph(self):
            return sentinel

    assert get_network_graph(OlderWntr()) is sentinel


def test_core_package_and_resources_do_not_require_pkg_resources():
    code = r"""
import importlib.abc
import sys

class BlockPkgResources(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pkg_resources" or fullname.startswith("pkg_resources."):
            raise ModuleNotFoundError("pkg_resources intentionally blocked")
        return None

sys.meta_path.insert(0, BlockPkgResources())

from ptsnet.epanet.toolkit import ENepanet
from ptsnet.results.storage import StorageManager
from ptsnet.simulation.sim import PTSNETSimulation
from ptsnet.utils.io import get_example_path, get_root_path

assert get_example_path("TNET3").endswith("ptsnet/examples/TNET3.inp")
assert get_root_path().endswith("/ptsnet")
assert StorageManager("compatibility-test").metadata
assert ENepanet().ENlib is not None
assert PTSNETSimulation
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_environment_targets_modern_supported_python():
    environment = (ROOT / "environment.yml").read_text(encoding="utf-8")
    setup = (ROOT / "setup.py").read_text(encoding="utf-8")

    assert "python=3.12" in environment
    assert 'python_requires=">=3.10"' in setup


def test_live_simulation_does_not_use_wntr_deprecated_graph_api(tmp_path, monkeypatch):
    import warnings

    from ptsnet.simulation.sim import PTSNETSimulation

    input_file = ROOT / "ptsnet" / "examples" / "TNET3.inp"
    monkeypatch.chdir(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulation = PTSNETSimulation(
            workspace_name="modern-python-compatibility",
            inpfile=str(input_file),
            settings={
                "time_step": 0.01,
                "duration": 0.05,
                "default_wave_speed": 1000,
                "warnings_on": False,
                "show_progress": False,
                "save_results": False,
            },
        )
        simulation.run()

    deprecated_graph_warnings = [
        warning
        for warning in caught
        if "get_graph is deprecated" in str(warning.message)
    ]
    assert not deprecated_graph_warnings
