import numpy as np
from scipy.io import savemat

import post_process_base as post


def test_periodic_comparison(tmp_path, monkeypatch):
    cells = np.empty((1, 1), dtype=object)
    cells[0, 0] = np.eye(3, 4)
    savemat(tmp_path / "cells.mat", {"imgList": cells})
    grid = np.ones((2, 2, 1), dtype=int)
    savemat(tmp_path / "pred.mat", {"generated_indices": grid})
    savemat(tmp_path / "gt.mat", {"grid": grid.transpose(2, 0, 1)})
    monkeypatch.setattr(post, "IMG_LIST_PATH", tmp_path / "cells.mat")
    monkeypatch.setattr(post, "VIS_DIR", tmp_path)
    post.visualize_supplementary(
        tmp_path / "pred.mat", tmp_path / "gt.mat", ["Job-1"], 0.95, 1.0
    )
    assert (tmp_path / "p0.95_t1.00" / "Job-1_comparison.png").is_file()
