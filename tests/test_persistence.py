import pickle

import numpy as np


def _features(small_df):
    drop = ["price", "snapshot_date", "listing_id"]
    return small_df[[c for c in small_df.columns if c not in drop]]


def test_save_load_predictions_match(fitted_pipeline, tmp_path, small_df):
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(fitted_pipeline, f)
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    X = _features(small_df)
    np.testing.assert_allclose(fitted_pipeline.predict(X), loaded.predict(X))