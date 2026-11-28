import numpy as np


def _features(small_df):
    drop = ["price", "snapshot_date", "listing_id"]
    return small_df[[c for c in small_df.columns if c not in drop]]


def test_preprocessor_transform_shape(fitted_pipeline, small_df):
    Xt = fitted_pipeline.named_steps["preprocessor"].transform(_features(small_df))
    assert Xt.shape[0] == len(small_df)
    assert np.isfinite(Xt).all()


def test_predict_one_per_row(fitted_pipeline, small_df):
    preds = fitted_pipeline.predict(_features(small_df))
    assert preds.shape == (len(small_df),)
    assert np.isfinite(preds).all()