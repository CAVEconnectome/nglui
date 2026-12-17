"""Annotation coordinates and per-layer source transforms in the parser.

Neuroglancer stores local annotations in the source (input) space of the layer's
coordinate transform. Input and output dimensions pair by position, the matrix's linear
part works in physical units, and its translation is in output units. See issue #117.
"""

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

from nglui import parser
from nglui.parser.base import _layer_coordinate_transform
from nglui.statebuilder import ViewerState

VIEWER_4NM = {"x": [4e-09, "m"], "y": [4e-09, "m"], "z": [4e-08, "m"]}
SOURCE_8NM = {"0": [8e-09, "m"], "1": [8e-09, "m"], "2": [4e-08, "m"]}


def _state(
    source: Any,
    annotations: Optional[List[Dict[str, Any]]] = None,
    dimensions: Optional[Dict[str, list]] = None,
    name: str = "anno",
) -> Dict[str, Any]:
    layer = {"type": "annotation", "name": name, "annotations": annotations or []}
    if source is not ...:
        layer["source"] = source
    return {"dimensions": dimensions or VIEWER_4NM, "layers": [layer]}


def _local(transform: Dict[str, Any]) -> Dict[str, Any]:
    return {"url": "local://annotations", "transform": transform}


def _point(point: List[float], anno_id: str = "p") -> Dict[str, Any]:
    return {"type": "point", "point": point, "id": anno_id}


def _first_point(state: Dict[str, Any], resolution: Optional[List[float]]) -> list:
    return parser.annotation_dataframe(state, point_resolution=resolution)[
        "point"
    ].iloc[0]


ALL_TYPES = [
    {"type": "point", "point": [10, 20, 3], "id": "pt"},
    {"type": "line", "pointA": [10, 20, 3], "pointB": [12, 22, 4], "id": "ln"},
    {"type": "ellipsoid", "center": [10, 20, 3], "radii": [5, 6, 1], "id": "el"},
    {
        "type": "axis_aligned_bounding_box",
        "pointA": [10, 20, 3],
        "pointB": [12, 22, 4],
        "id": "bb",
    },
    {"type": "polyline", "points": [[10, 20, 3], [12, 22, 4]], "id": "pl"},
]


class TestIssue117Workflow:
    """The layout of the state in issue #117: points stored at 8 x 8 x 40 nm, in
    source dimensions named 0, 1, 2, shown in a 4 x 4 x 40 nm viewer."""

    @pytest.fixture
    def state(self) -> Dict[str, Any]:
        transform = {"outputDimensions": VIEWER_4NM, "inputDimensions": SOURCE_8NM}
        return _state(_local(transform), ALL_TYPES)

    def test_viewer_resolution_rescales_every_annotation_type(self, state):
        df = parser.annotation_dataframe(state, point_resolution=[4, 4, 40])
        rows = df.set_index("anno_id")
        assert rows.loc["pt", "point"] == [20, 40, 3]
        assert rows.loc["ln", "point"] == [20, 40, 3]
        assert rows.loc["ln", "pointB"] == [24, 44, 4]
        assert rows.loc["el", "point"] == [20, 40, 3]
        assert rows.loc["el", "pointB"] == [10, 12, 1]  # radii scale too
        assert rows.loc["bb", "pointB"] == [24, 44, 4]
        assert rows.loc["pl", "point"] == [[20, 40, 3], [24, 44, 4]]

    def test_source_resolution_returns_stored_values(self, state):
        assert _first_point(state, [8, 8, 40]) == [10, 20, 3]

    def test_nanometers(self, state):
        assert _first_point(state, [1, 1, 1]) == [80, 160, 120]

    def test_no_resolution_returns_stored_values(self, state):
        assert _first_point(state, None) == [10, 20, 3]

    def test_state_parser_matches_function(self, state):
        parsed = parser.StateParser(state).annotation_dataframe(
            point_resolution=[4, 4, 40]
        )
        assert parsed["point"].iloc[0] == [20, 40, 3]

    def test_split_points(self, state):
        df = parser.annotation_dataframe(
            state, point_resolution=[4, 4, 40], split_points=True
        )
        rows = df.set_index("anno_id")
        pt, ln = rows.loc["pt"], rows.loc["ln"]
        assert (pt["point_x"], pt["point_y"], pt["point_z"]) == (20, 40, 3)
        assert np.isnan(pt["pointB_x"])
        assert (ln["pointB_x"], ln["pointB_y"], ln["pointB_z"]) == (24, 44, 4)


class TestStatebuilderRoundTrip:
    """States written by nglui itself must parse back to the coordinates put in."""

    @staticmethod
    def _built(data_resolution: Optional[List[float]]) -> Dict[str, Any]:
        df = pd.DataFrame({"x": [100], "y": [200], "z": [30]})
        vs = ViewerState(dimensions=[4, 4, 40])
        vs.add_points(
            df,
            point_column=["x", "y", "z"],
            name="pts",
            linked_segmentation=None,
            data_resolution=data_resolution,
        )
        return vs.to_dict()

    def test_source_is_a_list(self):
        # The case that used to raise TypeError: list indices must be integers.
        state = self._built([8, 8, 40])
        assert isinstance(state["layers"][0]["source"], list)
        assert _first_point(state, [4, 4, 40]) == [200, 400, 30]

    def test_round_trip_at_data_resolution(self):
        assert _first_point(self._built([8, 8, 40]), [8, 8, 40]) == [100, 200, 30]

    def test_round_trip_without_data_resolution(self):
        assert _first_point(self._built(None), [4, 4, 40]) == [100, 200, 30]


class TestLayerCoordinateTransform:
    def _transform(self, state: Dict[str, Any]):
        return _layer_coordinate_transform(state, "anno")

    @pytest.mark.parametrize(
        "source",
        [..., None, "local://annotations", {"url": "local://annotations"}, []],
        ids=["missing", "null", "string", "no-transform", "empty-list"],
    )
    def test_without_transform_uses_global_dimensions(self, source):
        A, b = self._transform(_state(source))
        np.testing.assert_array_equal(A, np.diag([4, 4, 40]))
        np.testing.assert_array_equal(b, 0)

    def test_output_dimensions_only(self):
        dims = {"x": [8, "nm"], "y": [8, "nm"], "z": [40, "nm"]}
        A, _ = self._transform(_state(_local({"outputDimensions": dims})))
        np.testing.assert_array_equal(A, np.diag([8, 8, 40]))

    def test_list_source_prefers_local_entry(self):
        source = [
            {
                "url": "precomputed://gs://bucket/anno",
                "transform": {"outputDimensions": VIEWER_4NM},
            },
            _local({"outputDimensions": VIEWER_4NM, "inputDimensions": SOURCE_8NM}),
        ]
        A, _ = self._transform(_state(source))
        np.testing.assert_array_equal(A, np.diag([8, 8, 40]))

    @pytest.mark.parametrize(
        "names", [("x", "y", "z"), ("0", "1", "2"), ("i", "j", "k")]
    )
    def test_input_dimensions_pair_by_position(self, names):
        inputs = {n: v for n, v in zip(names, SOURCE_8NM.values())}
        transform = {"outputDimensions": VIEWER_4NM, "inputDimensions": inputs}
        A, _ = self._transform(_state(_local(transform)))
        np.testing.assert_array_equal(A, np.diag([8, 8, 40]))

    def test_units_other_than_meters(self):
        dims = {"x": [8, "nm"], "y": [8, "nm"], "z": [0.04, "um"]}
        transform = {"outputDimensions": VIEWER_4NM, "inputDimensions": dims}
        A, _ = self._transform(_state(_local(transform)))
        np.testing.assert_array_equal(A, np.diag([8, 8, 40]))

    def test_scale_float_noise_is_rounded(self):
        dims = {"x": [8e-09, "m"], "y": [3e-09, "m"], "z": [4.4e-08, "m"]}
        A, _ = self._transform(_state(_local({"outputDimensions": dims})))
        assert list(np.diag(A)) == [8.0, 3.0, 44.0]

    def test_output_dimensions_out_of_order(self):
        # Rows are picked by name, so a z, y, x output space still yields x, y, z.
        out = {"z": [40, "nm"], "y": [4, "nm"], "x": [4, "nm"]}
        state = _state(_local({"outputDimensions": out}), [_point([3, 20, 10])])
        assert _first_point(state, [4, 4, 40]) == [10, 20, 3]

    def test_permutation_matrix(self):
        # Stored as (z, y, x) in input space; the matrix routes input 2 to x.
        matrix = [[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]]
        inputs = {"0": [40, "nm"], "1": [8, "nm"], "2": [8, "nm"]}
        transform = {
            "outputDimensions": VIEWER_4NM,
            "inputDimensions": inputs,
            "matrix": matrix,
        }
        state = _state(_local(transform), [_point([3, 20, 10])])
        assert _first_point(state, [4, 4, 40]) == [20, 40, 3]

    def test_translation_is_in_output_units(self):
        matrix = [[1, 0, 0, 100], [0, 1, 0, -50], [0, 0, 1, 2]]
        transform = {
            "outputDimensions": VIEWER_4NM,
            "inputDimensions": SOURCE_8NM,
            "matrix": matrix,
        }
        state = _state(_local(transform), [_point([10, 20, 3])])
        # out = p * s_in / s_out + t  ->  (20 + 100, 40 - 50, 3 + 2)
        assert _first_point(state, [4, 4, 40]) == [120, -10, 5]
        assert _first_point(state, [1, 1, 1]) == [480, -40, 200]

    def test_rotation_moves_points_and_bounds_radii(self):
        # 90 degrees about z: x_out = -y_in, y_out = x_in.
        matrix = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]]
        iso = {"x": [1, "nm"], "y": [1, "nm"], "z": [1, "nm"]}
        transform = {"outputDimensions": iso, "matrix": matrix}
        annos = [
            {"type": "ellipsoid", "center": [10, 20, 3], "radii": [5, 2, 1], "id": "e"}
        ]
        df = parser.annotation_dataframe(
            _state(_local(transform), annos, dimensions=iso), point_resolution=[1, 1, 1]
        )
        assert df["point"].iloc[0] == [-20, 10, 3]
        assert df["pointB"].iloc[0] == [2, 5, 1]

    def test_extra_non_spatial_dimension(self):
        dims = {**VIEWER_4NM, "t": [1, "s"]}
        state = _state(
            _local({"outputDimensions": dims}), [_point([10, 20, 3, 7])], dims
        )
        assert _first_point(state, [4, 4, 40]) == [10, 20, 3]
        # Stored coordinates keep their full rank, with a warning that they are
        # not plain x, y, z.
        with pytest.warns(UserWarning, match="do not store plain x, y, z"):
            assert _first_point(state, None) == [10, 20, 3, 7]

    def test_missing_spatial_output_dimension_raises(self):
        dims = {"a": [4, "nm"], "b": [4, "nm"], "c": [40, "nm"]}
        state = _state(_local({"outputDimensions": dims}), [_point([1, 2, 3])], dims)
        with pytest.raises(ValueError, match="no output dimension named"):
            parser.annotation_dataframe(state, point_resolution=[4, 4, 40])

    def test_rank_mismatch_raises(self):
        transform = {
            "outputDimensions": VIEWER_4NM,
            "inputDimensions": {"0": [8, "nm"], "1": [8, "nm"]},
        }
        with pytest.raises(ValueError, match="input dimensions"):
            self._transform(_state(_local(transform)))

    def test_bad_matrix_shape_raises(self):
        transform = {"outputDimensions": VIEWER_4NM, "matrix": [[1, 0, 0], [0, 1, 0]]}
        with pytest.raises(ValueError, match="matrix of shape"):
            self._transform(_state(_local(transform)))

    def test_point_of_wrong_rank_raises(self):
        state = _state(_local({"outputDimensions": VIEWER_4NM}), [_point([1, 2])])
        with pytest.raises(ValueError, match="3-dimensional coordinate space"):
            parser.annotation_dataframe(state, point_resolution=[4, 4, 40])


class TestLegacyStates:
    @staticmethod
    def _legacy(layer_voxel_size: Optional[List[float]]) -> Dict[str, Any]:
        layer = {
            "type": "annotation",
            "name": "anno",
            "annotations": [_point([10, 20, 3])],
        }
        if layer_voxel_size is not None:
            layer["voxelSize"] = layer_voxel_size
        return {
            "layers": [layer],
            "navigation": {"pose": {"position": {"voxelSize": [4, 4, 40]}}},
        }

    def test_layer_voxel_size_takes_precedence(self):
        assert _first_point(self._legacy([8, 8, 40]), [4, 4, 40]) == [20, 40, 3]

    def test_falls_back_to_navigation_voxel_size(self):
        assert _first_point(self._legacy(None), [4, 4, 40]) == [10, 20, 3]


class TestMixedCoordinateWarning:
    @staticmethod
    def _two_layers(second_inputs: Dict[str, list]) -> Dict[str, Any]:
        def layer(name: str, inputs: Dict[str, list]) -> Dict[str, Any]:
            transform = {"outputDimensions": VIEWER_4NM, "inputDimensions": inputs}
            return {
                "type": "annotation",
                "name": name,
                "source": _local(transform),
                "annotations": [_point([10, 20, 3], name)],
            }

        return {
            "dimensions": VIEWER_4NM,
            "layers": [layer("a", VIEWER_4NM), layer("b", second_inputs)],
        }

    def test_warns_when_layers_differ(self):
        with pytest.warns(UserWarning, match="different spaces") as record:
            parser.annotation_dataframe(self._two_layers(SOURCE_8NM))
        message = str(record[0].message)
        assert "'a' (resolution 4 x 4 x 40 nm)" in message
        assert "'b' (resolution 8 x 8 x 40 nm)" in message

    def test_warns_on_transformed_layer(self):
        matrix = [[1, 0, 0, 100], [0, 1, 0, 0], [0, 0, 1, 0]]
        transform = {"outputDimensions": VIEWER_4NM, "matrix": matrix}
        state = _state(_local(transform), [_point([1, 2, 3])])
        with pytest.warns(UserWarning, match="do not store plain x, y, z"):
            parser.annotation_dataframe(state)

    @pytest.mark.parametrize(
        "kwargs, second_inputs",
        [
            ({}, VIEWER_4NM),
            ({"point_resolution": [4, 4, 40]}, SOURCE_8NM),
        ],
        ids=["same-spaces", "resolution-given"],
    )
    def test_silent(self, kwargs, second_inputs):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            parser.annotation_dataframe(self._two_layers(second_inputs), **kwargs)

    def test_layers_without_annotations_are_ignored(self):
        state = self._two_layers(SOURCE_8NM)
        state["layers"][1]["annotations"] = []
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            parser.annotation_dataframe(state)

    def test_unresolvable_layer_does_not_break_raw_parsing(self):
        dims = {"a": [4, "nm"], "b": [4, "nm"], "c": [40, "nm"]}
        state = _state(_local({"outputDimensions": dims}), [_point([1, 2, 3])], dims)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _first_point(state, None) == [1, 2, 3]


class TestPerTypeFunctions:
    """The per-type accessors take the same point_resolution as the dataframe."""

    @pytest.fixture
    def state(self) -> Dict[str, Any]:
        transform = {"outputDimensions": VIEWER_4NM, "inputDimensions": SOURCE_8NM}
        return _state(_local(transform), ALL_TYPES)

    def test_point(self, state):
        assert parser.point_annotations(state, "anno", point_resolution=[4, 4, 40]) == [
            [20, 40, 3]
        ]

    @pytest.mark.parametrize("func", ["line_annotations", "bbox_annotations"])
    def test_two_point_types(self, state, func):
        pt_a, pt_b = getattr(parser, func)(state, "anno", point_resolution=[4, 4, 40])
        assert pt_a == [[20, 40, 3]]
        assert pt_b == [[24, 44, 4]]

    def test_sphere_radii_scale_without_translation(self, state):
        state["layers"][0]["source"]["transform"]["matrix"] = [
            [1, 0, 0, 100],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
        ]
        centers, radii = parser.sphere_annotations(
            state, "anno", point_resolution=[4, 4, 40]
        )
        assert centers == [[120, 40, 3]]
        assert radii == [[10, 12, 1]]

    def test_polyline(self, state):
        assert parser.polyline_annotations(
            state, "anno", point_resolution=[4, 4, 40]
        ) == [[[20, 40, 3], [24, 44, 4]]]

    def test_extra_outputs_are_unchanged(self, state):
        pts, ids = parser.point_annotations(
            state, "anno", anno_id=True, point_resolution=[4, 4, 40]
        )
        assert pts == [[20, 40, 3]]
        assert ids == ["pt"]

    def test_no_resolution_returns_stored_values(self, state):
        assert parser.point_annotations(state, "anno") == [[10, 20, 3]]

    def test_matches_dataframe(self, state):
        df = parser.annotation_dataframe(state, point_resolution=[1, 1, 1])
        pts = parser.point_annotations(state, "anno", point_resolution=[1, 1, 1])
        assert df.set_index("anno_id").loc["pt", "point"] == pts[0]

    def test_resolution_is_keyword_only(self, state):
        with pytest.raises(TypeError):
            parser.point_annotations(
                state, "anno", False, False, False, False, False, [4, 4, 40]
            )

    def test_legacy_group_sources(self):
        state = {
            "layers": [
                {
                    "type": "annotation",
                    "name": "anno",
                    "voxelSize": [8, 8, 40],
                    "annotations": [
                        {"type": "collection", "source": [10, 20, 3], "id": "g1"},
                        {"type": "collection", "id": "g2"},
                    ],
                }
            ],
            "navigation": {"pose": {"position": {"voxelSize": [4, 4, 40]}}},
        }
        sources, ids = parser.group_annotations(
            state, "anno", point_resolution=[4, 4, 40]
        )
        assert sources == [[20, 40, 3], None]
        assert ids == ["g1", "g2"]
