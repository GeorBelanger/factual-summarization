"""Tests for factsumm.summarizer.Summarizer.

Heavy ML dependencies (torch, transformers) are not required — model
instantiation is patched out so tests stay fast and run without a GPU.
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest
import yaml

from factsumm.summarizer import Summarizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_config(path: str, overrides: dict | None = None) -> str:
    """Write a minimal valid YAML config to *path* and return the file path."""
    config = {
        "model_name": "citeXtral",
        "dataset_name": "tweetsumm",
        "num_examples_to_evaluate": 5,
        "num_examples_to_train": 5,
        "hf_dataset_format": False,
        "max_new_tokens": 50,
        "learning_rate": 2e-5,
        "max_steps": 10,
        "num_cycles": 1,
        "confidence_threshold": 0.8,
        "assessment_model": "gpt",
    }
    if overrides:
        config.update(overrides)
    cfg_path = os.path.join(path, "test_config.yaml")
    with open(cfg_path, "w") as f:
        yaml.dump(config, f)
    return cfg_path


def _mock_dataset():
    """Return a lightweight mock that satisfies dataset usage in tests."""
    return MagicMock()


# ---------------------------------------------------------------------------
# init_model
# ---------------------------------------------------------------------------


class TestInitModel:
    """Summarizer.init_model selects the correct class without loading weights."""

    def _build(self, model_name, tmpdir):
        cfg = _write_config(tmpdir)
        with (
            patch("factsumm.summarizer.Summarizer.init_dataset", return_value=(_mock_dataset(), _mock_dataset())),
            patch("factsumm.summarizer.Summarizer.set_model_args"),
            patch("factsumm.models.mixtralsumm.MixtralSumm.__init__", return_value=None),
            patch("factsumm.models.citeXtral.CiteXtral.__init__", return_value=None),
        ):
            s = Summarizer(model_name, "tweetsumm", cfg)
        return s

    def test_citeXtral_creates_citeXtral_instance(self, tmp_path):
        from factsumm.models.citeXtral import CiteXtral
        s = self._build("citeXtral", str(tmp_path))
        assert isinstance(s.model, CiteXtral)

    def test_mixtralsumm_creates_mixtralsumm_instance(self, tmp_path):
        from factsumm.models.mixtralsumm import MixtralSumm
        s = self._build("mixtralsumm", str(tmp_path))
        assert isinstance(s.model, MixtralSumm)

    def test_unknown_model_raises(self, tmp_path):
        cfg = _write_config(str(tmp_path))
        with (
            patch("factsumm.summarizer.Summarizer.init_dataset", return_value=(_mock_dataset(), _mock_dataset())),
            patch("factsumm.summarizer.Summarizer.set_model_args"),
        ):
            with pytest.raises(ValueError, match="Unknown model_name"):
                Summarizer("unknown_model", "tweetsumm", cfg)


# ---------------------------------------------------------------------------
# init_args / save_dir
# ---------------------------------------------------------------------------


class TestInitArgs:
    def _make_summarizer(self, model_name, dataset_name, cfg_path):
        with (
            patch("factsumm.summarizer.Summarizer.init_dataset", return_value=(_mock_dataset(), _mock_dataset())),
            patch("factsumm.summarizer.Summarizer.init_model", return_value=MagicMock()),
            patch("factsumm.summarizer.Summarizer.set_model_args"),
        ):
            return Summarizer(model_name, dataset_name, cfg_path)

    def test_args_loaded_from_config(self, tmp_path):
        cfg = _write_config(str(tmp_path), {"max_steps": 42})
        s = self._make_summarizer("citeXtral", "tweetsumm", cfg)
        assert s.args["max_steps"] == 42

    def test_save_dir_includes_model_and_dataset(self, tmp_path):
        cfg = _write_config(str(tmp_path))
        s = self._make_summarizer("citeXtral", "tweetsumm", cfg)
        assert s.save_dir.startswith("citeXtral_tweetsumm_")

    def test_save_dir_hash_deterministic(self, tmp_path):
        cfg1 = _write_config(str(tmp_path))
        s1 = self._make_summarizer("citeXtral", "tweetsumm", cfg1)

        cfg2 = _write_config(str(tmp_path / "sub"), {"max_new_tokens": 50})
        (tmp_path / "sub").mkdir(exist_ok=True)
        cfg2 = _write_config(str(tmp_path / "sub"))
        s2 = self._make_summarizer("citeXtral", "tweetsumm", cfg2)

        assert s1.save_dir == s2.save_dir

    def test_different_configs_give_different_save_dirs(self, tmp_path):
        cfg1 = _write_config(str(tmp_path), {"max_steps": 100})
        s1 = self._make_summarizer("citeXtral", "tweetsumm", cfg1)

        (tmp_path / "sub").mkdir(exist_ok=True)
        cfg2 = _write_config(str(tmp_path / "sub"), {"max_steps": 200})
        s2 = self._make_summarizer("citeXtral", "tweetsumm", cfg2)

        assert s1.save_dir != s2.save_dir


# ---------------------------------------------------------------------------
# init_dataset
# ---------------------------------------------------------------------------


class TestInitDataset:
    def test_unknown_dataset_raises(self, tmp_path):
        cfg = _write_config(str(tmp_path))
        with (
            patch("factsumm.summarizer.Summarizer.init_model", return_value=MagicMock()),
            patch("factsumm.summarizer.Summarizer.set_model_args"),
        ):
            with pytest.raises(ValueError, match="Unknown dataset_name"):
                Summarizer("citeXtral", "unknown_dataset", cfg)
