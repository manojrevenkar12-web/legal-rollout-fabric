import copy
import pathlib

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
MIX = {"coc_consent": 0.35, "notice_deadline": 0.25, "cap_review": 0.2, "chronology": 0.2}


def load(name):
    return yaml.safe_load((ROOT / "configs" / f"{name}.yml").read_text())


@pytest.fixture
def cfg():
    """World, a short-budget cluster and the designs."""
    c = load("cluster")
    c["budget_s"] = 1200
    return load("world"), c, load("designs")["designs"]


@pytest.fixture
def small(cfg):
    w, c, d = cfg
    return copy.deepcopy(w), copy.deepcopy(c), copy.deepcopy(d)
