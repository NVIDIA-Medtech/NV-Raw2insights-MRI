# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checkpoint tests; no model weights, datasets, MONAI, or GPU required."""

import importlib
import random
import sys
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from checkpoint_io import load_checkpoint, load_model_state_dict


class PickledMarker:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        # A harmless sentinel proves that rejected pickle code never ran.
        return (eval, (f"__import__('pathlib').Path({self.marker!r}).write_text('executed')",))


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import the real callers; stub only optional imaging/model dependencies.
        names = (
            "scipy",
            "torchvision",
            "einops",
            "timm",
            "timm.layers",
            "models.varnet",
            "monai",
            "monai.apps",
            "monai.apps.reconstruction",
            "monai.apps.reconstruction.complex_utils",
            "monai.apps.reconstruction.networks",
            "monai.apps.reconstruction.networks.nets",
            "monai.apps.reconstruction.networks.nets.utils",
            "monai.data",
            "monai.data.fft_utils",
            "monai.networks",
            "monai.networks.utils",
        )
        modules = {name: MagicMock() for name in names}
        modules["monai.networks.utils"].copy_model_state.return_value = (None, [], [])
        with patch.dict(sys.modules, modules):
            cls.utils = importlib.import_module("utils")
            cls.restormer = importlib.import_module("models.restormer.restormer")
            cls.latent = importlib.import_module("models.latent_recon")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "checkpoint.pt"
        self.marker = Path(self.temp.name) / "pickle-executed"

    def model_loaders(self):
        loaders = []
        for name in (
            "Cascaded_MRI_Recon",
            "Cascaded_SkipConnected_MRI_Recon",
            "Flow_MRI_Recon",
            "Flow_SkipConnected_MRI_Recon",
        ):
            model = getattr(self.latent, name).__new__(getattr(self.latent, name))
            torch.nn.Module.__init__(model)
            model.pretrain_recon = self.path
            model.cascades = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
            model.recon_model = torch.nn.Linear(2, 2, bias=False)
            loaders.append((name, model.load_recon_model))
        model = self.restormer.restormer_mri.__new__(self.restormer.restormer_mri)
        torch.nn.Module.__init__(model)
        model.args = SimpleNamespace(pretrained_recon=self.path, pretrained_csm=self.path)
        loaders.extend(
            [
                ("restormer_recon", lambda: model.load_recon_model(torch.nn.Linear(2, 2, bias=False))),
                ("restormer_csm", model.load_csm_model),
            ]
        )
        return loaders

    def test_raw_and_wrapped_model_state_dicts(self):
        state = OrderedDict(weight=torch.ones(2, 2))
        for value in (state, {"net_state_dict": state, "epoch": 3}):
            with self.subTest(wrapped="net_state_dict" in value):
                torch.save(value, self.path)
                loaded = load_model_state_dict(self.path)
                torch.testing.assert_close(loaded["weight"], state["weight"])
        for value in (torch.ones(2), {"net_state_dict": None}):
            torch.save(value, self.path)
            with self.assertRaises(TypeError):
                load_model_state_dict(self.path)

    def test_all_pretrained_model_paths_accept_raw_and_wrapped_states(self):
        for name, loader in self.model_loaders():
            key = "weight" if name == "restormer_recon" else "cascades.0.weight"
            state = {key: torch.ones(2, 2)}
            for value in (state, {"net_state_dict": state, "epoch": 3}):
                with self.subTest(loader=name, wrapped="net_state_dict" in value):
                    torch.save(value, self.path)
                    loader()

    def test_all_checkpoint_paths_reject_pickle_without_retry(self):
        torch.save({"net_state_dict": PickledMarker(self.marker)}, self.path)
        loaders = self.model_loaders() + [
            ("load_net", lambda: self.utils.load_net(torch.nn.Linear(2, 2), self.path, "cpu")),
            ("load_checkpoint", lambda: load_checkpoint(self.path)),
        ]
        for name, loader in loaders:
            with self.subTest(loader=name), patch("checkpoint_io.torch.load", wraps=torch.load) as load:
                with self.assertRaisesRegex(ValueError, "weights_only=True"):
                    loader()
                self.assertFalse(self.marker.exists())
                load.assert_called_once()
                self.assertIs(load.call_args.kwargs["weights_only"], True)

    def test_interrupt_and_io_errors_propagate_without_retry(self):
        for error in (KeyboardInterrupt(), SystemExit(), OSError("unreadable")):
            for name, loader in self.model_loaders():
                with (
                    self.subTest(error=type(error).__name__, loader=name),
                    patch("checkpoint_io.torch.load", side_effect=error) as load,
                ):
                    with self.assertRaises(type(error)):
                        loader()
                    load.assert_called_once()

    def test_saved_training_state_and_rng_round_trip_with_restricted_loader(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(model.parameters())
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        scaler = SimpleNamespace(state_dict=lambda: {"scale": 1.0})
        rng = np.random.RandomState(7).get_state()
        python_rng = random.getstate()
        torch_rng = torch.random.get_rng_state()
        self.utils.save_checkpoint(
            2,
            8,
            model,
            optimizer,
            scheduler,
            scaler,
            self.temp.name,
            np.float64(0.75),
            2,
            self.path.name,
            wandb_run_id="example-run",
            python_rng_state=python_rng,
            numpy_rng_state=rng,
            torch_rng_state=torch_rng,
        )
        loaded = load_checkpoint(self.path)
        self.assertIsInstance(loaded["numpy_rng_state"][1], list)
        self.assertIs(type(loaded["best_metric"]), float)
        expected_rng = np.random.RandomState()
        expected_rng.set_state(rng)
        actual_rng = np.random.RandomState()
        actual_rng.set_state(loaded["numpy_rng_state"])
        np.testing.assert_array_equal(actual_rng.rand(5), expected_rng.rand(5))
        restored_optimizer = torch.optim.Adam(model.parameters())
        restored_optimizer.load_state_dict(loaded["optimizer_state_dict"])
        restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, step_size=1)
        restored_scheduler.load_state_dict(loaded["scheduler_state_dict"])

        def copy_state(target, state):
            target.load_state_dict(state)
            return target, list(state), []

        target = torch.nn.Linear(2, 2)
        with (
            patch.object(self.utils, "copy_model_state", side_effect=copy_state),
            patch.object(torch.cuda, "set_rng_state") as set_cuda_rng,
        ):
            restored = self.utils.load_net(target, self.path, "cpu", resume_rng_state=True)
        set_cuda_rng.assert_not_called()
        torch.testing.assert_close(restored[0].weight, model.weight)
        self.assertEqual(restored[4:], (3, 9, 0.75, 2, "example-run"))
        self.assertEqual(random.getstate(), python_rng)
        expected_rng.set_state(rng)
        np.testing.assert_array_equal(np.random.rand(5), expected_rng.rand(5))
        torch.testing.assert_close(torch.random.get_rng_state(), torch_rng)

    def test_legacy_numpy_pickle_is_rejected_without_global_allowlisting(self):
        safe_globals_before = list(torch.serialization.get_safe_globals())
        torch.save({"net_state_dict": {}, "numpy_rng_state": np.random.get_state()}, self.path)
        with self.assertRaisesRegex(ValueError, "weights_only=True"):
            load_checkpoint(self.path)
        self.assertEqual(torch.serialization.get_safe_globals(), safe_globals_before)


if __name__ == "__main__":
    unittest.main()
