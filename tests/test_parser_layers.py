"""Parser layer, view, and selection helpers on modern and legacy states."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from nglui import parser

DIMS = {"x": [4e-09, "m"], "y": [4e-09, "m"], "z": [4e-08, "m"]}


def _modern(layers: List[Dict[str, Any]], **extra: Any) -> Dict[str, Any]:
    return {"dimensions": DIMS, "layers": layers, **extra}


def _seg(name: str = "seg", **extra: Any) -> Dict[str, Any]:
    return {"type": "segmentation", "name": name, **extra}


class TestModernStateWorkflow:
    """A modern state with typical layers parses end to end."""

    @pytest.fixture
    def state(self) -> Dict[str, Any]:
        return _modern(
            [
                {"type": "image", "name": "img", "source": "precomputed://img"},
                _seg("segmentation", segments=["101", "!102"]),
                _seg("cleft"),  # nothing selected: no segments key
                {"type": "annotation", "name": "anno", "annotations": []},
            ],
            position=[100.5, 200.5, 30.5],
            crossSectionScale=1.5,
            projectionScale=4000,
            projectionOrientation=[0, 0, 0, 1],
        )

    def test_view_settings(self, state):
        view = parser.view_settings(state)
        assert view["position"] == [100.5, 200.5, 30.5]
        assert view["voxelSize"] == [4, 4, 40]
        assert view["crossSectionScale"] == 1.5
        assert view["projectionScale"] == 4000
        assert view["projectionOrientation"] == [0, 0, 0, 1]
        assert view["crossSectionOrientation"] is None

    def test_selection_dataframe(self, state):
        df = parser.selection_dataframe(state)
        assert df.to_dict("list") == {
            "layer": ["segmentation", "segmentation"],
            "id": [101, 102],
            "visible": [True, False],
        }

    def test_state_parser(self, state):
        sp = parser.StateParser(state)
        assert len(sp.selection_dataframe()) == 2
        assert sp.annotation_dataframe().empty


class TestViewSettings:
    def test_legacy_keys_unchanged(self, test_state):
        view = parser.view_settings(test_state)
        assert set(view) == {
            "position",
            "zoomFactor",
            "perspectiveOrientation",
            "perspectiveZoom",
            "voxelSize",
        }

    def test_modern_minimal_state(self):
        view = parser.view_settings(_modern([]))
        assert view["position"] is None
        assert view["voxelSize"] == [4, 4, 40]

    def test_modern_units_and_float_noise(self):
        dims = {"x": [8, "nm"], "y": [3e-09, "m"], "z": [0.044, "um"]}
        assert parser.view_settings({"dimensions": dims, "layers": []})[
            "voxelSize"
        ] == [8, 3, 44]


class TestSelectedIds:
    @pytest.mark.parametrize(
        "segments, visible, hidden",
        [
            (["1", "!2", "3"], [1, 3], [2]),
            ([1, 3], [1, 3], []),  # numbers, as other tools may write
            ([], [], []),
        ],
        ids=["strings", "numbers", "empty"],
    )
    def test_formats(self, segments, visible, hidden):
        state = _modern([_seg(segments=segments)])
        assert parser.get_selected_ids(state, "seg", return_nonvisible=True) == (
            visible,
            hidden,
        )

    def test_missing_segments_key(self):
        assert parser.get_selected_ids(_modern([_seg()])) == []

    def test_large_ids_keep_precision(self):
        state = _modern([_seg(segments=["864691135351159255"])])
        assert parser.get_selected_ids(state) == [864691135351159255]


class TestLayerSource:
    @pytest.mark.parametrize(
        "source, expected",
        [
            ("precomputed://a", "precomputed://a"),
            ({"url": "precomputed://a"}, "precomputed://a"),
            (
                ["precomputed://a", {"url": "precomputed://b"}],
                ["precomputed://a", "precomputed://b"],
            ),
            (None, None),
        ],
        ids=["string", "object", "mixed-list", "none"],
    )
    def test_shapes(self, source, expected):
        state = _modern([{"type": "image", "name": "img", "source": source}])
        assert parser.layer_source(state, "img") == expected


class TestGetLayer:
    def test_missing_layer_names_the_layers(self):
        state = _modern([_seg("seg"), _seg("cleft")])
        with pytest.raises(ValueError, match=r"No layer named 'nope'.*'seg', 'cleft'"):
            parser.get_layer(state, "nope")


class TestEmptyAnnotationDataframe:
    @pytest.mark.parametrize("split_points", [False, True])
    def test_matches_columns_of_an_empty_layer(self, split_points):
        no_layers = parser.annotation_dataframe(
            _modern([_seg()]), split_points=split_points
        )
        empty_layer = parser.annotation_dataframe(
            _modern([{"type": "annotation", "name": "a", "annotations": []}]),
            split_points=split_points,
        )
        assert len(no_layers) == 0
        assert list(no_layers.columns) == list(empty_layer.columns)

    def test_state_parser(self):
        df = parser.StateParser(_modern([])).annotation_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert df.empty


class TestExtractMulticut:
    @staticmethod
    def _marker() -> List[Dict[str, Any]]:
        return [
            {
                "annotations": [
                    {"point": [1, 2, 3], "segments": ["5", "9"]},
                    {"point": [7, 8, 9], "segments": ["9", "9"]},  # no supervoxel
                ]
            },
            {"annotations": [{"point": [4, 5, 6], "segments": ["6", "9"]}]},
        ]

    def test_single_layer_any_name(self):
        state = _modern([_seg("segmentation", graphOperationMarker=self._marker())])
        pts, side, svids, root_id = parser.extract_multicut(state)
        np.testing.assert_array_equal(pts, [[1, 2, 3], [7, 8, 9], [4, 5, 6]])
        assert list(side) == ["source", "source", "sink"]
        assert svids[0] == 5 and np.isnan(svids[1]) and svids[2] == 6
        assert root_id == 9

    def test_explicit_layer_among_several(self):
        state = _modern(
            [_seg("other"), _seg("chosen", graphOperationMarker=self._marker())]
        )
        assert parser.extract_multicut(state, seg_layer="chosen")[3] == 9

    def test_several_layers_require_a_name(self):
        state = _modern([_seg("a"), _seg("b")])
        with pytest.raises(ValueError, match="multiple segmentation layers"):
            parser.extract_multicut(state)

    def test_layer_without_multicut(self):
        with pytest.raises(ValueError, match="no multicut points"):
            parser.extract_multicut(_modern([_seg("seg")]))
