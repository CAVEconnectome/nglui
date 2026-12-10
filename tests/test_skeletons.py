"""Tests for SkeletonManager uploads against a local precomputed segmentation."""

import json

import numpy as np
import pandas as pd
import pytest

cloudvolume = pytest.importorskip("cloudvolume")

from nglui.segmentprops import SegmentProperties  # noqa: E402
from nglui.skeletons import InfoMismatchException, SkeletonManager  # noqa: E402

VERTICES = np.array([[0.0, 0, 0], [1, 0, 0], [2, 1, 0], [2, -1, 0]])
EDGES = np.array([[1, 0], [2, 1], [3, 1]])


@pytest.fixture
def seg_path(tmp_path):
    path = f"file://{tmp_path}/seg"
    info = cloudvolume.CloudVolume.create_new_info(
        1, "segmentation", "uint64", "raw", [4, 4, 40], [0, 0, 0], [100, 100, 10]
    )
    cloudvolume.CloudVolume(path, info=info).commit_info()
    return path


@pytest.fixture
def skel_path(tmp_path):
    return f"file://{tmp_path}/skel"


@pytest.fixture
def manager(seg_path, skel_path):
    return SkeletonManager(
        seg_path,
        skel_path,
        vertex_attributes=["radius", "compartment"],
        initialize_info=True,
    )


def _data(**overrides):
    data = {
        "vertices": VERTICES,
        "edges": EDGES,
        "vertex_attribute_data": {
            "radius": np.array([3.0, 2.0, 1.0, 1.5]),
            "compartment": np.array([1, 2, 3, 3]),
        },
    }
    data.update(overrides)
    return data


def _read(skel_path, root_id):
    return cloudvolume.CloudVolume(skel_path).skeleton.get(root_id)


def test_upload_and_read_back(manager, skel_path):
    manager.upload_skeleton(5, **_data())
    skel = _read(skel_path, 5)
    np.testing.assert_allclose(skel.vertices, VERTICES)
    np.testing.assert_allclose(skel.radius, [3.0, 2.0, 1.0, 1.5])
    np.testing.assert_array_equal(skel.compartment, [1, 2, 3, 3])
    assert manager.uploaded_root_ids == [5]


def test_reopen_existing_bucket(manager, seg_path, skel_path):
    reopened = SkeletonManager(seg_path, skel_path)
    assert reopened.vertex_attribute_names == ["radius", "compartment"]
    with pytest.raises(InfoMismatchException):
        SkeletonManager(seg_path, skel_path, vertex_attributes=["radius"])


def test_attributes_from_dataframe_and_bool(manager, skel_path):
    attrs = pd.DataFrame({"radius": [1.0, 2, 3, 4], "compartment": [True, False] * 2})
    manager.upload_skeleton(6, VERTICES, EDGES, attrs)
    np.testing.assert_array_equal(_read(skel_path, 6).compartment, [1, 0, 1, 0])


def test_missing_attribute_warns_and_fills_zeros(manager, skel_path):
    with pytest.warns(UserWarning, match="compartment"):
        manager.upload_skeleton(7, VERTICES, EDGES, {"radius": np.ones(4)})
    np.testing.assert_array_equal(_read(skel_path, 7).compartment, np.zeros(4))


def test_unknown_attribute_warns(manager):
    data = _data()
    data["vertex_attribute_data"]["radiuss"] = np.ones(4)
    with pytest.warns(UserWarning, match="radiuss"):
        manager.upload_skeleton(8, **data)


@pytest.mark.parametrize(
    "attrs, error, match",
    [
        ({"radius": np.ones(3), "compartment": np.ones(4)}, ValueError, "shape"),
        (
            {"radius": np.ones(4), "compartment": np.array(["a", "b", "c", "d"])},
            TypeError,
            "numeric",
        ),
        (
            {"radius": np.ones(4), "compartment": np.array([0, 1, 2, 2**24 + 1])},
            ValueError,
            "2\\*\\*24",
        ),
    ],
)
def test_attribute_validation(manager, attrs, error, match):
    with pytest.raises(error, match=match):
        manager.upload_skeleton(9, VERTICES, EDGES, attrs)


def test_vertices_shape_validation(manager):
    with pytest.raises(ValueError, match="vertices"):
        manager.upload_skeleton(
            9, VERTICES[:, :2], EDGES, _data()["vertex_attribute_data"]
        )


@pytest.mark.parametrize("as_mapping", [True, False])
def test_upload_skeletons_batches(manager, skel_path, as_mapping):
    items = {i: _data(vertices=VERTICES + i) for i in range(1, 8)}
    skeletons = items if as_mapping else ((k, v) for k, v in items.items())
    uploaded = manager.upload_skeletons(skeletons, batch_size=3)
    assert uploaded == list(range(1, 8))
    assert sorted(manager.uploaded_root_ids) == list(range(1, 8))
    np.testing.assert_allclose(_read(skel_path, 7).vertices, VERTICES + 7)


def test_upload_skeletons_without_edges_or_attributes(seg_path, skel_path):
    manager = SkeletonManager(seg_path, skel_path, initialize_info=True)
    manager.upload_skeletons([(3, {"vertices": VERTICES})])
    assert len(_read(skel_path, 3).edges) == 0


def test_upload_skeletons_rejects_unknown_keys(manager):
    with pytest.raises(ValueError, match="unexpected keys"):
        manager.upload_skeletons([(1, {**_data(), "radii": np.ones(4)})])
    with pytest.raises(ValueError, match="batch_size"):
        manager.upload_skeletons([], batch_size=0)


def test_upload_segment_properties(manager, seg_path, skel_path, tmp_path):
    df = pd.DataFrame(
        {"pt_root_id": [5, 6], "cell_type": ["L5ET", "BC"], "depth": [1.0, 2.0]}
    )
    props = SegmentProperties.from_dataframe(
        df, label_col="cell_type", number_cols="depth"
    )
    manager.upload_segment_properties(props)
    root_info = json.loads((tmp_path / "skel" / "info").read_text())
    assert root_info["segment_properties"] == "segment_properties"
    written = json.loads(
        (tmp_path / "skel" / "segment_properties" / "info").read_text()
    )
    assert written == props.to_dict()

    # Reopening an existing bucket with linked properties still works.
    SkeletonManager(seg_path, skel_path)

    manager.upload_segment_properties(props.to_dict())
    with pytest.raises(ValueError, match="neuroglancer_segment_properties"):
        manager.upload_segment_properties({"inline": {}})
