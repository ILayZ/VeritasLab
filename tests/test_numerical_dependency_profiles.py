"""Standard-library integrity checks for optional and historical dependency pins."""
from pathlib import Path
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
COMMON = {
    "numpy": "2.3.5", "pandas": "2.2.3", "scikit-learn": "1.8.0",
    "scipy": "1.17.0", "catboost": "1.2.8",
}


def pins(dependencies):
    return dict(item.split("==") for item in dependencies)


class NumericalProfilesTests(unittest.TestCase):
    def test_default_project_has_no_runtime_dependency(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        self.assertEqual(project["dependencies"], [])
        self.assertEqual(pins(project["optional-dependencies"]["experiments"]), COMMON)

    def test_lock_pins_exact_extra_from_official_registry(self):
        lock = tomllib.loads((ROOT / "uv.lock").read_text())
        packages = lock["package"]
        own = next(p for p in packages if p["name"] == "veritaslab")
        self.assertEqual(own.get("dependencies", []), [])
        self.assertEqual(set(d["name"] for d in own["optional-dependencies"]["experiments"]),
                         set(COMMON))
        self.assertEqual({p["name"]: p["version"] for p in packages if p["name"] in COMMON},
                         COMMON)
        self.assertEqual({p["source"]["registry"] for p in packages if "registry" in p["source"]},
                         {"https://pypi.org/simple"})

    def test_historical_question_shift_keeps_distinct_numpy(self):
        requirements = ROOT / "experiments/i3d/question-shift/requirements.txt"
        deps = [line.strip() for line in requirements.read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        self.assertEqual(pins(deps), {**COMMON, "numpy": "2.5.5"})
