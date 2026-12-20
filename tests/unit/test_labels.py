import numpy as np
import pandas as pd
from fintorch.deep.transform.label.trend import UpDownLabelTransform
from fintorch.enum import TimeFrame


def test_exact_label_alignment():
    label = UpDownLabelTransform("TEST", TimeFrame.MIN1, 2)
    frame = pd.DataFrame(
        {"open": [1.0, 3.0, 1.0], "close": [2.0, 2.0, 2.0]}, index=[0, 60, 180]
    )
    labels = label.transform_df(frame)
    np.testing.assert_array_equal(
        label._transform_df_to_sf(labels, 0), [[0, 1], [1, 0]]
    )
    assert np.isnan(label._transform_df_to_sf(labels, 60)).all()


def test_invalid_class_does_not_index_from_end():
    label = UpDownLabelTransform("TEST", TimeFrame.MIN1, 1)
    assert np.isnan(
        label._transform_df_to_sf(pd.DataFrame({"label": [-1]}, index=[0]), 0)
    ).all()
