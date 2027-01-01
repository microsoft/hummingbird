"""
Tests sklearn OrdinalEncoder converter
"""

import unittest

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

import hummingbird.ml
from hummingbird.ml._utils import pandas_installed

if pandas_installed():
    import pandas


class TestSklearnOrdinalEncoderConverter(unittest.TestCase):
    def _test_ordinal_encoder(self, model, train, test):
        model.fit(train)
        expected = model.transform(test)

        for backend in ["pytorch", "torchscript"]:
            with self.subTest(backend=backend):
                hb_model = hummingbird.ml.convert(model, backend, train[:1])
                np.testing.assert_array_equal(expected, hb_model.transform(test))

    def test_ordinal_encoder_int(self):
        for dtype in [np.int32, np.int64]:
            data = np.array([[1, 7, 3], [4, 7, 0], [0, 7, 4], [0, 7, 6]], dtype=dtype)
            self._test_ordinal_encoder(OrdinalEncoder(), data, data)

    def test_ordinal_encoder_float(self):
        for dtype in [np.float32, np.float64]:
            data = np.array([[1.25, 0.1], [1.5, 0.3], [1.0, 0.2]], dtype=dtype)
            self._test_ordinal_encoder(OrdinalEncoder(), data, data)

    def test_ordinal_encoder_string(self):
        data = np.array([["a", "r"], ["aaaa", "x"], ["aaaaa", "r"], ["b", "xx"]])
        self._test_ordinal_encoder(OrdinalEncoder(), data, data)

    def test_ordinal_encoder_given_categories(self):
        model = OrdinalEncoder(categories=[["low", "medium", "high"], ["red", "blue"]])
        data = np.array([["high", "blue"], ["low", "red"], ["medium", "red"]])
        self._test_ordinal_encoder(model, data, data)

    def test_ordinal_encoder_unknown_value(self):
        model = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self._test_ordinal_encoder(model, np.array([[1, 2], [3, 4]]), np.array([[3, 1], [0, 4], [1, 2]]))

        # An unknown string can be longer than the categories and start with one of them.
        train = np.array([["blue", "L"], ["red", "XL"]])
        test = np.array([["blues", "L"], ["bluebird", "XLLLLLL"], ["", "X"], ["red", "XL"]])
        self._test_ordinal_encoder(model, train, test)

    def test_ordinal_encoder_missing_value(self):
        train = np.array([[1.0, 2.0], [np.nan, 3.0]], dtype=np.float32)
        test = np.array([[np.nan, 3.0], [4.0, np.nan], [1.0, 2.0]], dtype=np.float32)
        for encoded_missing_value in [np.nan, -2]:
            model = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=encoded_missing_value
            )
            self._test_ordinal_encoder(model, train, test)

    # Scikit-learn raises an error for an unknown value by default. This is not possible in the converted model.
    def test_ordinal_encoder_unknown_is_nan_by_default(self):
        model = OrdinalEncoder().fit(np.array([[1], [2]]))

        for backend in ["pytorch", "torchscript"]:
            hb_model = hummingbird.ml.convert(model, backend, np.array([[1]]))
            np.testing.assert_array_equal([[1], [np.nan]], hb_model.transform(np.array([[2], [3]])))

    @unittest.skipIf(not pandas_installed(), reason="Test requires pandas installed")
    def test_ordinal_encoder_dataframe(self):
        data = pandas.DataFrame({"a": [5, 1, 3], "b": [0.5, 0.25, 0.5]}).astype({"b": np.float32})
        model = OrdinalEncoder().fit(data)

        hb_model = hummingbird.ml.convert(model, "pytorch", data)
        np.testing.assert_array_equal(model.transform(data), hb_model.transform(data))

    # The pipeline of issue #671.
    def test_ordinal_encoder_pipeline(self):
        train = np.array([["red", "L"], ["green", "S"], ["blue", "M"], ["red", "M"]])
        test = np.array([["red", "S"], ["gold", "L"], ["blue", "XL"]])
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        model = Pipeline(
            [
                ("preprocessor", ColumnTransformer([("cat", encoder, [0, 1])])),
                ("classifier", DecisionTreeClassifier(random_state=0)),
            ]
        )
        model.fit(train, [1, 0, 0, 1])

        for backend in ["pytorch", "torchscript"]:
            hb_model = hummingbird.ml.convert(model, backend, train[:1])
            np.testing.assert_allclose(model.predict_proba(test), hb_model.predict_proba(test), rtol=1e-06, atol=1e-06)

    def test_ordinal_encoder_strings_of_different_length(self):
        data = np.array([["a", "strawberry"], ["b", "blueberries"], ["a", "strawberries"]])

        for columns in [[0, 1], [1, 0]]:
            model = ColumnTransformer([(str(column), OrdinalEncoder(), [column]) for column in columns])
            self._test_ordinal_encoder(model, data, data)

    def test_ordinal_encoder_raises(self):
        models = [
            # The groups of infrequent categories are not supported.
            OrdinalEncoder(min_frequency=2).fit([[1], [2], [2]]),
            OrdinalEncoder(max_categories=2).fit([[1], [2], [3]]),
            # Strings with a missing value, and strings together with numbers.
            OrdinalEncoder().fit(np.array([["a"], [None]], dtype=object)),
            OrdinalEncoder().fit(np.array([["a", 1], ["b", 2]], dtype=object)),
            # These two numbers are equal after the conversion of the input to float32.
            OrdinalEncoder().fit(np.array([[1e8], [1e8 + 1]])),
        ]
        for model in models:
            with self.subTest(model=model):
                self.assertRaises(NotImplementedError, hummingbird.ml.convert, model, "pytorch")


if __name__ == "__main__":
    unittest.main()
