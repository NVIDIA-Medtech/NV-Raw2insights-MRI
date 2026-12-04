# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load tensor/state-dictionary checkpoints without unrestricted pickle fallback."""

import pickle
from collections.abc import Mapping

import torch


def load_checkpoint(path, map_location="cpu"):
    """Load a checkpoint once, using PyTorch's restricted weights-only loader."""
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as error:
        raise ValueError(
            f"Cannot load checkpoint {path!s} with weights_only=True. "
            "Use a checkpoint containing tensors and primitive state dictionaries; "
            "legacy pickled objects are not loaded automatically."
        ) from error
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Checkpoint {path!s} must contain a state dictionary.")
    return checkpoint


def load_model_state_dict(path, map_location="cpu"):
    """Accept either a raw state dictionary or a training checkpoint wrapper."""
    checkpoint = load_checkpoint(path, map_location=map_location)
    state_dict = checkpoint.get("net_state_dict", checkpoint)
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"Checkpoint {path!s} has an invalid net_state_dict.")
    return state_dict
