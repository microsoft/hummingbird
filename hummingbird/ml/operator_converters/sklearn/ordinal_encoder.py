# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

"""
Converter for scikit-learn ordinal encoder.
"""

import numpy as np
import torch
from onnxconverter_common.registration import register_converter

from hummingbird.ml._utils import from_strings_to_ints
from .. import constants
from .._physical_operator import PhysicalOperator


class OrdinalEncoder(PhysicalOperator, torch.nn.Module):
    """
    Class implementing OrdinalEncoder operators in PyTorch. Each value becomes its position in the categories of its column.
    """

    def __init__(self, logical_operator, categories, is_string, unknown_value, encoded_missing_value, extra_config={}):
        super(OrdinalEncoder, self).__init__(logical_operator, transformer=True)

        self.is_string = is_string
        self.unknown_value = unknown_value
        self.encoded_missing_value = encoded_missing_value
        self.has_missing = [not is_string and bool(np.isnan(c).any()) for c in categories]

        if is_string:
            # One more byte than the longest category, so that a longer unknown string doesn't match its first characters.
            max_length = max(len(value) for c in categories for value in c) + 1
            # Strings are casted to int32, therefore the length has to be dividable by 4.
            max_length += -max_length % 4
            extra_config[constants.MAX_STRING_LENGTH] = max(max_length, extra_config.get(constants.MAX_STRING_LENGTH, 0))
            categories = [from_strings_to_ints(c, max_length) for c in categories]

        self.categories = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.from_numpy(np.array(c)), requires_grad=False) for c in categories]
        )

    def forward(self, *x):
        # The columns of a DataFrame are separate inputs.
        columns = x if len(x) > 1 else torch.split(x[0], 1, dim=1)
        assert len(columns) == len(self.categories)

        encoded_columns = []
        for column, categories, has_missing in zip(columns, self.categories, self.has_missing):
            if self.is_string:
                matches = torch.eq(column[:, :, : categories.shape[1]], categories).all(dim=2)
            else:
                matches = torch.eq(column, categories)
            encoded = torch.argmax(matches.int(), dim=1, keepdim=True).float()
            encoded = torch.where(matches.any(dim=1, keepdim=True), encoded, self.unknown_value)
            if has_missing:
                encoded = torch.where(torch.isnan(column), self.encoded_missing_value, encoded)
            encoded_columns.append(encoded)

        return torch.cat(encoded_columns, dim=1)


def convert_sklearn_ordinal_encoder(operator, device, extra_config):
    """
    Converter for `sklearn.preprocessing.OrdinalEncoder`

    With `handle_unknown="error"`, scikit-learn raises an error for unknown values. The converted model returns NaN for them.

    Args:
        operator: An operator wrapping a `sklearn.preprocessing.OrdinalEncoder` model
        device: String defining the type of device the converted operator should be run on
        extra_config: Extra configuration used to select the best conversion strategy

    Returns:
        A PyTorch model
    """
    assert operator is not None, "Cannot convert None operator"

    model = operator.raw_operator
    # These parameters don't exist in older versions of scikit-learn.
    if getattr(model, "min_frequency", None) is not None or getattr(model, "max_categories", None) is not None:
        raise NotImplementedError("OrdinalEncoder with min_frequency or max_categories is not supported.")

    categories = model.categories_
    is_string = all(isinstance(value, (str, bytes)) for c in categories for value in c)
    if not is_string:
        if not all(c.dtype.kind in "biuf" for c in categories):
            raise NotImplementedError("OrdinalEncoder only supports numbers, or strings without missing values.")
        # The executor casts float64 inputs to float32.
        categories = [c.astype(np.float32) if c.dtype.kind == "f" else c for c in categories]
        if any(len(np.unique(c)) < len(c) for c in categories):
            raise NotImplementedError("OrdinalEncoder has categories that are equal as float32.")

    unknown_value = float("nan") if model.handle_unknown == "error" else model.unknown_value
    encoded_missing_value = getattr(model, "encoded_missing_value", float("nan"))
    return OrdinalEncoder(operator, categories, is_string, unknown_value, encoded_missing_value, extra_config)


register_converter("SklearnOrdinalEncoder", convert_sklearn_ordinal_encoder)
