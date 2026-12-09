# This file is part of tad-multicharge.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2024 Grimme Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Testing the charges module
==========================

The tests surrounding the EEQ charge model include:
 - single molecule
 - batched
 - ghost atoms
 - autograd via `gradcheck`

In PR #22, problems with double precision also appeared and tests failed for
a few matrix elements on Linux and Windows (notably not on macOS). Locally,
all tests were passing.

Due to the above inconsistencies, loose tolerances are adapted in the EEQ tests.
"""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from tad_mctc.batch import pack
from tad_mctc.ncoord import cn_eeq
from tad_mctc.typing import DD

from tad_multicharge.model import eeq

from ..conftest import DEVICE
from ..utils import load_batch, load_structure
from .samples import samples


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("solve_mode", ["linear", "schur", "cg"])
def test_single(
    dtype: torch.dtype, solve_mode: Literal["schur", "linear", "cg"]
) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}
    tol = 1e-4 if dtype == torch.float32 else 1e-6

    sample = samples["NH3-dimer"]
    total_charge = sample["total_charge"].to(**dd)
    structure = load_structure("NH3-dimer", dd, total_charge)

    qref = sample["q"].to(**dd)
    eref = sample["energy"].to(**dd)

    cn = torch.tensor([3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], **dd)
    eeq_model = eeq.EEQModel.param2019(**dd)
    qat, energy = eeq_model.solve(
        structure, cn, return_energy=True, solve_mode=solve_mode
    )
    tot = torch.sum(qat, -1)

    assert qat.dtype == energy.dtype == dtype
    torch.testing.assert_close(
        tot.cpu(), total_charge.cpu(), rtol=0.0, atol=1e-6
    )
    torch.testing.assert_close(qat.cpu(), qref.cpu(), rtol=0.0, atol=tol)
    torch.testing.assert_close(energy.cpu(), eref.cpu(), rtol=0.0, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name", ["AmF3"])
def test_single_with_cn(dtype: torch.dtype, name: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}
    tol = 1e-4 if dtype == torch.float32 else 1e-6

    sample = samples[name]
    total_charge = sample["total_charge"].to(**dd)
    structure = load_structure(name, dd, total_charge)

    qref = sample["q"].to(**dd)
    eref = sample["energy"].to(**dd)

    cn = cn_eeq(structure)
    eeq_model = eeq.EEQModel.param2019(**dd)
    qat, energy = eeq_model.solve(structure, cn, return_energy=True)

    # `__call__` computes the same CN itself
    qat2, energy2 = eeq_model(structure, return_energy=True)
    assert torch.equal(qat, qat2)
    assert torch.equal(energy, energy2)
    tot = torch.sum(qat, -1)

    assert qat.dtype == energy.dtype == dtype
    torch.testing.assert_close(
        tot.cpu(), total_charge.cpu(), rtol=0.0, atol=1e-6
    )
    torch.testing.assert_close(qat.cpu(), qref.cpu(), rtol=0.0, atol=tol)
    torch.testing.assert_close(energy.cpu(), eref.cpu(), rtol=0.0, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("solve_mode", ["linear", "schur", "cg"])
def test_ghost(
    dtype: torch.dtype, solve_mode: Literal["linear", "schur", "cg"]
) -> None:
    """Ghost atoms keep zero charges and energies with every backend."""
    dd: DD = {"device": DEVICE, "dtype": dtype}
    tol = 1e-4 if dtype == torch.float32 else 1e-6

    sample = samples["NH3-dimer"]
    total_charge = sample["total_charge"].to(**dd)
    structure = load_structure("NH3-dimer", dd, total_charge)
    numbers = structure.numbers.clone()
    numbers[[1, 5, 6, 7]] = 0
    structure = structure.replace(numbers=numbers)
    cn = torch.tensor([3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], **dd)

    qref = torch.tensor(
        [
            -0.8189238943,
            +0.0000000000,
            +0.2730378155,
            +0.2728482633,
            +0.2730378155,
            +0.0000000000,
            +0.0000000000,
            +0.0000000000,
        ],
        **dd,
    )
    eref = torch.tensor(
        [
            -1.0891341309,
            +0.0000000000,
            +0.3345037494,
            +0.3342715255,
            +0.3345037494,
            +0.0000000000,
            +0.0000000000,
            +0.0000000000,
        ],
        **dd,
    )

    eeq_model = eeq.EEQModel.param2019(**dd)
    qat, energy = eeq_model.solve(
        structure, cn, return_energy=True, solve_mode=solve_mode
    )
    tot = torch.sum(qat, -1)

    assert qat.dtype == energy.dtype == dtype
    torch.testing.assert_close(
        tot.cpu(), total_charge.cpu(), rtol=0.0, atol=1e-6
    )
    torch.testing.assert_close(qat.cpu(), qref.cpu(), rtol=0.0, atol=tol)
    torch.testing.assert_close(energy.cpu(), eref.cpu(), rtol=0.0, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("solve_mode", ["linear", "schur", "cg"])
def test_batch(
    dtype: torch.dtype, solve_mode: Literal["linear", "schur", "cg"]
) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}
    tol = 1e-4 if dtype == torch.float32 else 1e-6

    sample1, sample2 = (
        samples["PbH4-BiH3"],
        samples["C6H5I-CH3SH"],
    )
    total_charge = torch.tensor([0.0, 0.0], **dd).view(-1, 1)
    structure = load_batch(["PbH4-BiH3", "C6H5I-CH3SH"], dd, [0.0, 0.0])
    eref = pack(
        (
            sample1["energy"].to(**dd),
            sample2["energy"].to(**dd),
        )
    )
    qref = pack(
        (
            sample1["q"].to(**dd),
            sample2["q"].to(**dd),
        )
    )

    cn = torch.tensor(
        [
            [
                3.9195758978,
                0.9835975866,
                0.9835977083,
                0.9835977083,
                0.9832391350,
                2.9579090955,
                0.9874520816,
                0.9874522118,
                0.9874520816,
                0.0000000000,
                0.0000000000,
                0.0000000000,
                0.0000000000,
                0.0000000000,
                0.0000000000,
                0.0000000000,
                0.0000000000,
                0.0000000000,
            ],
            [
                3.0173754479,
                3.0134898523,
                3.0173773978,
                3.1580192128,
                3.0178688039,
                3.1573804880,
                1.3525004230,
                0.9943449208,
                0.9943846525,
                0.9942776053,
                0.9943862103,
                0.9942779112,
                2.0535643452,
                0.9956985559,
                3.9585744304,
                0.9940553724,
                0.9939077317,
                0.9939362885,
            ],
        ],
        **dd,
    )
    eeq_model = eeq.EEQModel.param2019(**dd)
    qat, energy = eeq_model.solve(
        structure, cn, return_energy=True, solve_mode=solve_mode
    )
    tot = torch.sum(qat, -1).view(-1, 1)

    assert qat.dtype == energy.dtype == dtype
    torch.testing.assert_close(
        tot.cpu(), total_charge.cpu(), rtol=0.0, atol=5e-6
    )
    torch.testing.assert_close(qat.cpu(), qref.cpu(), rtol=0.0, atol=tol)
    torch.testing.assert_close(energy.cpu(), eref.cpu(), rtol=0.0, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_linear_no_energy(dtype: torch.dtype) -> None:
    """Covers _solve_linear with return_energy=False (charges-only path)."""
    dd: DD = {"device": DEVICE, "dtype": dtype}
    tol = 1e-4 if dtype == torch.float32 else 1e-6

    sample = samples["NH3-dimer"]
    structure = load_structure("NH3-dimer", dd, sample["total_charge"])
    qref = sample["q"].to(**dd)

    cn = torch.tensor([3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], **dd)
    eeq_model = eeq.EEQModel.param2019(**dd)
    qat = eeq_model.solve(
        structure, cn, return_energy=False, solve_mode="linear"
    )
    assert isinstance(qat, torch.Tensor)
    assert qat.dtype == dtype
    torch.testing.assert_close(qat.cpu(), qref.cpu(), rtol=0.0, atol=tol)
