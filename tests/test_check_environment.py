import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_environment",
    Path(__file__).resolve().parents[1] / "scripts" / "check_environment.py",
)
ce = importlib.util.module_from_spec(spec)
sys.modules["check_environment"] = ce  # needed for @dataclass
spec.loader.exec_module(ce)


def test_missing_required_package_is_fail():
    r = ce.check_package("definitely_not_installed_pkg", "definitely-not-installed-pkg")
    assert r.status == ce.FAIL and "pip install" in r.hint


def test_missing_optional_package_is_warn():
    r = ce.check_package("definitely_not_installed_pkg", "x", required=False)
    assert r.status == ce.WARN


def test_present_package_is_ok():
    assert ce.check_package("json", "json").status == ce.OK


def test_render_reports_failure():
    text, failed = ce.render({"S": [ce.Result(ce.FAIL, "a", "bad", "fix it")]})
    assert failed and "fix it" in text


def test_render_all_ok():
    _, failed = ce.render({"S": [ce.Result(ce.OK, "a", "fine")]})
    assert not failed
