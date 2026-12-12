# SPDX-License-Identifier: Apache-2.0

"""Errors raised when parameters or a layout call break the v1 contract."""


class ContractError(ValueError):
    """The parameter file or a layout call does not match the v1 contract."""
