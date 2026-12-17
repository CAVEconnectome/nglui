import re
import warnings
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from box import Box
from neuroglancer.coordinate_space import parse_unit

SEGMENTATION_LAYER_TYPES = ["segmentation", "segmentation_with_graph"]


def _is_spelunker_state(state) -> bool:
    """Check if a state is a spelunker state or not."""
    return "dimensions" in state.keys()


_SPATIAL_AXES = ("x", "y", "z")


def _dimension_scales(dims: dict) -> np.ndarray:
    """Scale of each dimension of a Neuroglancer coordinate space, in order.

    Lengths come back in nanometers. Any other unit (time, unitless) is left in its
    base unit, since it never takes part in a spatial conversion.
    """
    scales = []
    for scale, unit in dims.values():
        value, base_unit = parse_unit(scale, unit)
        if base_unit == "m":
            # Rounding drops float noise such as 8e-9 * 1e9 == 8.000000000000002.
            value = round(value * 1e9, 9)
        scales.append(value)
    return np.array(scales, dtype=float)


def _local_source_transform(layer: dict) -> Optional[dict]:
    """The coordinate transform of an annotation layer's local source, if it has one.

    A layer's source can be a URL string, a source object, or a list of either.
    Only a source object carries a transform.
    """
    source = layer.get("source")
    candidates = source if isinstance(source, list) else [source]
    sources = [s for s in candidates if isinstance(s, dict)]
    local = [s for s in sources if str(s.get("url", "")).startswith("local://")]
    for s in local or sources:
        if s.get("transform"):
            return s["transform"]
    return None


def _layer_coordinate_transform(
    state: dict, layer_name: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Affine map from an annotation layer's stored coordinates to physical x, y, z.

    Neuroglancer stores local annotations in the source (input) space of the layer's
    coordinate transform, and only converts them to the viewer's space for display.
    For a transform with input scales ``s_in``, output scales ``s_out`` and matrix
    ``[M | t]``, an annotation at ``p`` is shown at output coordinate
    ``out_i = sum_j M[i, j] * p_j * s_in[j] / s_out[i] + t_i``. Input and output
    dimensions are paired by position, not by name: the input dimensions are often
    named ``0, 1, 2``.

    Parameters
    ----------
    state : dict
        Neuroglancer state dictionary
    layer_name : str
        Name of an annotation layer

    Returns
    -------
    A : np.ndarray
        Array of shape (3, rank) mapping stored coordinates to x, y, z in nanometers.
    b : np.ndarray
        Translation of shape (3,), in nanometers.
        A stored point ``p`` lies at ``A @ p + b`` nanometers.
    """
    layer = get_layer(state, layer_name)
    if not _is_spelunker_state(state):
        # Legacy states store annotations in the layer's own voxel size, which falls
        # back to the navigation voxel size.
        voxel_size = (
            layer.get("voxelSize")
            or (state["navigation"]["pose"]["position"]["voxelSize"])
        )
        return np.diag(np.array(voxel_size, dtype=float)), np.zeros(3)

    transform = _local_source_transform(layer) or {}
    out_dims = transform.get("outputDimensions") or state["dimensions"]
    in_dims = transform.get("inputDimensions") or out_dims
    rank = len(out_dims)
    if len(in_dims) != rank:
        raise ValueError(
            f"Layer '{layer_name}' has {len(in_dims)} input dimensions but {rank} "
            "output dimensions."
        )
    matrix = transform.get("matrix")
    if matrix is None:
        matrix = np.hstack([np.eye(rank), np.zeros((rank, 1))])
    else:
        matrix = np.array(matrix, dtype=float)
        if matrix.shape != (rank, rank + 1):
            raise ValueError(
                f"Layer '{layer_name}' has a transform matrix of shape "
                f"{matrix.shape}; expected {(rank, rank + 1)}."
            )

    out_names = list(out_dims.keys())
    missing = [ax for ax in _SPATIAL_AXES if ax not in out_names]
    if missing:
        raise ValueError(
            f"Layer '{layer_name}' has no output dimension named {missing}; "
            f"found {out_names}, so its points cannot be placed in x, y, z."
        )
    rows = [out_names.index(ax) for ax in _SPATIAL_AXES]

    s_in = _dimension_scales(in_dims)
    s_out = _dimension_scales(out_dims)
    A = matrix[rows, :rank] * s_in[np.newaxis, :]
    b = matrix[rows, rank] * s_out[rows]
    return A, b


def _is_axis_aligned_xyz(A: np.ndarray, b: np.ndarray) -> bool:
    """Whether stored coordinates are already x, y, z, each at a fixed scale."""
    return (
        A.shape == (3, 3)
        and np.allclose(A, np.diag(np.diag(A)))
        and bool(np.all(np.diag(A) > 0))
        and np.allclose(b, 0)
    )


def layer_names(state: dict, include_archived: bool = True) -> list:
    """Get all layer names in the state

    Parameters
    ----------
    state : dict
        Neuroglancer state as a JSON dict
    include_archived : bool, optional
        If True, include archived layers. By default True

    Returns
    -------
    names : list
        List of layer names
    """
    if include_archived:
        return [l["name"] for l in state["layers"]]
    else:
        return [l["name"] for l in state["layers"] if not l.get("archived", False)]


def image_layers(state: dict, include_archived: bool = True) -> list:
    """Get all image layer names in the state

    Parameters
    ----------
    state : dict
        Neuroglancer state as a JSON dict
    include_archived : bool, optional
        If True, include archived layers. By default True

    Returns
    -------
    names : list
        List of layer names
    """
    if include_archived:
        return [l["name"] for l in state["layers"] if l["type"] == "image"]
    else:
        return [
            l["name"]
            for l in state["layers"]
            if l["type"] == "image"
            if not l.get("archived", False)
        ]


def segmentation_layers(state: dict, include_archived: bool = True) -> list:
    """Get all segmentation layer names in the state

    Parameters
    ----------
    state : dict
        Neuroglancer state as a JSON dict

    Returns
    -------
    names : list
        List of layer names
    """
    if include_archived:
        return [
            l["name"] for l in state["layers"] if l["type"] in SEGMENTATION_LAYER_TYPES
        ]
    else:
        return [
            l["name"]
            for l in state["layers"]
            if l["type"] in SEGMENTATION_LAYER_TYPES
            if not l.get("archived", False)
        ]


def annotation_layers(state: dict, include_archived: bool = True) -> list:
    """Get all annotation layer names in the state

    Parameters
    ----------
    state : dict
        Neuroglancer state as a JSON dict
    include_archived : bool, optional
        If True, include archived layers. By default True

    Returns
    -------
    names : list
        List of layer names
    """
    if include_archived:
        return [l["name"] for l in state["layers"] if l["type"] == "annotation"]
    else:
        return [
            l["name"]
            for l in state["layers"]
            if l["type"] == "annotation"
            if not l.get("archived", False)
        ]


def layer_source(state: dict, layer_name: str) -> Union[str, list]:
    """Get url source or list of sources for a layer

    Parameters
    ----------
    state : dict
        Neuroglancer state as a JSON dict
    layer_name : str
        Name of layer

    Returns
    -------
    str
        URL source or list of URL sources
    """
    l = get_layer(state, layer_name)
    source = l.get("source", None)
    if isinstance(source, list):
        source = [s.get("url", None) if isinstance(s, dict) else s for s in source]
    elif isinstance(source, dict):
        source = source.get("url", None)
    return source


def _tag_indices_and_labels(layer: dict, spelunker: bool) -> dict:
    """Map the index of each tag-like property to its label.

    Three dialects have to be read here, all keyed by position in the annotation
    property list, which is how an annotation's ``props`` array is indexed:

    - main Neuroglancer, where a tag is a property of ``type: "bool"`` and the label
      is the id, with ``description`` holding the original if it had to be sanitized;
    - seung-lab forks, where a tag is a ``uint8`` property named ``tagN`` carrying the
      label in a non-standard ``tag`` key;
    - older states, which list tags separately under ``annotationTags``.
    """
    if not spelunker:
        return {t["id"]: t["label"] for t in layer.get("annotationTags", [])}

    tags = {}
    for index, prop in enumerate(layer.get("annotationProperties", [])):
        if prop.get("type") == "bool":
            tags[index] = prop.get("description") or prop.get("id")
        elif (label := prop.get("tag")) is not None:
            if re.match(r"^tag(\d+)$", prop.get("id", "")):
                tags[index] = label
    return tags


def annotation_property_dictionary(state: dict, layer_name: str) -> dict:
    """Get all annotation property specifications for a layer, keyed by id.

    Unlike `tag_dictionary` this reports every property, not only tag-like ones, so
    it also covers numeric and enum properties.

    Parameters
    ----------
    state : dict
        Neuroglancer state as a JSON dict.
    layer_name : str
        Name of the annotation layer.

    Returns
    -------
    dict
        Mapping of property id to its full specification.
    """
    layer = get_layer(state, layer_name)
    return {
        prop["id"]: prop
        for prop in layer.get("annotationProperties", [])
        if "id" in prop
    }


def tag_dictionary(state: dict, layer_name: str) -> dict:
    """Get the tag id to label dictionary for a layer.

    Parameters
    ----------
    state : dict
        Neuroglancer state as a JSON dict.
    layer_name : str
        Name of the annotation layer.

    Returns
    -------
    dict
        Mapping of tag id to tag label. For states that store tags as annotation
        properties, the tag id is the property's position in the property list,
        which is also how each annotation's ``props`` array is indexed.

    Examples
    --------
    >>> tag_dictionary(state, "annotations")  # doctest: +SKIP
    {0: 'axon', 1: 'dendrite'}
    """
    return _tag_indices_and_labels(
        get_layer(state, layer_name), _is_spelunker_state(state)
    )


def get_layer(state: dict, layer_name: str) -> dict:
    """Gets the contents of the layer based on the layer name.

    Parameters
    ----------
    state : dict
        Neuroglancer state as a JSON dict
    layer_name : str
        Name of layer

    Returns
    -------
    layer : dict
        Layer data contents
    """
    names = layer_names(state)
    if layer_name not in names:
        raise ValueError(f"No layer named '{layer_name}'. Layers in state: {names}")
    return state["layers"][names.index(layer_name)]


def _global_voxel_size(state: dict) -> list:
    """The x, y, z scale of a state's global coordinate space, in nanometers."""
    dims = state["dimensions"]
    return [round(parse_unit(*dims[ax])[0] * 1e9, 9) for ax in ("x", "y", "z")]


def view_settings(state: dict) -> dict:
    """Get all data about the view state in neuroglancer.

    Modern and legacy states describe the view differently, and the keys returned
    follow the state's own format rather than translating between them, since zoom
    levels do not convert one to one.

    Parameters
    ----------
    state : dict
        Neuroglancer state as JSON dict

    Returns
    -------
    view : dict
        For both formats, ``position`` (in voxels of ``voxelSize``) and ``voxelSize``
        (x, y, z in nanometers). Modern states (with a top-level ``dimensions``) add
        ``crossSectionScale``, ``crossSectionOrientation``, ``projectionScale``, and
        ``projectionOrientation``. Legacy states add ``zoomFactor``,
        ``perspectiveOrientation``, and ``perspectiveZoom``. Values missing from the
        state are None.
    """
    if _is_spelunker_state(state):
        return {
            "position": state.get("position"),
            "voxelSize": _global_voxel_size(state),
            "crossSectionScale": state.get("crossSectionScale"),
            "crossSectionOrientation": state.get("crossSectionOrientation"),
            "projectionScale": state.get("projectionScale"),
            "projectionOrientation": state.get("projectionOrientation"),
        }
    view = {}
    view["position"] = state["navigation"]["pose"]["position"]["voxelCoordinates"]
    view["zoomFactor"] = state["navigation"].get("zoomFactor", None)
    view["perspectiveOrientation"] = state.get("perspectiveOrientation")
    view["perspectiveZoom"] = state.get("perspectiveZoom")
    view["voxelSize"] = state["navigation"]["pose"]["position"]["voxelSize"]
    return view


def get_selected_ids(
    state: dict, layer: Optional[str] = None, return_nonvisible: bool = False
) -> Union[list, Tuple[list, list]]:
    """Get a list of selected ids in a segmentation layer

    Parameters
    ----------
    state : dict
        State dict
    layer : str, optional
        Segmentation layer name, if needed. If None and only one segmentation layer
        is present, default to it. By default None
    return_nonvisible : bool, optional
        If True, also return non-visible ids. By default False

    Returns
    -------
    list
        List of root ids.
    """
    seg_layers = segmentation_layers(state)
    if layer is None:
        if len(seg_layers) == 1:
            layer = seg_layers[0]
        else:
            raise ValueError(
                "Segmentation layer must be specified since the state has more than one"
            )
    l = get_layer(state, layer)
    # A layer with nothing selected has no segments key. Neuroglancer writes ids as
    # strings, with "!" marking hidden ones, but also accepts plain numbers.
    segments = [str(s) for s in l.get("segments", [])]
    selected_ids = [int(s) for s in segments if not s.startswith("!")]
    invisible_ids = [int(s[1:]) for s in segments if s.startswith("!")]
    if return_nonvisible:
        return selected_ids, invisible_ids
    else:
        return selected_ids


def _get_type_annotations(state, layer_name, type):
    l = get_layer(state, layer_name)
    annos = l.get("annotations", [])
    return [anno for anno in annos if anno["type"] == type]


def _get_point_annotations(state, layer_name):
    return _get_type_annotations(state, layer_name, "point")


def _get_sphere_annotations(state, layer_name):
    return _get_type_annotations(state, layer_name, "ellipsoid")


def _get_line_annotations(state, layer_name):
    return _get_type_annotations(state, layer_name, "line")


def _get_bbox_annotations(state, layer_name):
    return _get_type_annotations(state, layer_name, "axis_aligned_bounding_box")


def _get_group_annotations(state, layer_name):
    return _get_type_annotations(state, layer_name, "collection")


def _get_polyline_annotations(state, layer_name):
    return _get_type_annotations(state, layer_name, "polyline")


def _extract_point_data(annos):
    return [[anno.get("point") for anno in annos]]


def _extract_polyline_data(annos):
    return [[anno.get("points") for anno in annos]]


def _extract_sphere_data(annos):
    pt = [anno.get("center") for anno in annos]
    rad = [anno.get("radii") for anno in annos]
    return [pt, rad]


def _extract_line_data(annos):
    ptA = [anno.get("pointA") for anno in annos]
    ptB = [anno.get("pointB") for anno in annos]
    return [ptA, ptB]


def _extract_bbox_data(annos):
    ptA = [anno.get("pointA") for anno in annos]
    ptB = [anno.get("pointB") for anno in annos]
    return [ptA, ptB]


def _extract_group_data(annos):
    pt = [anno.get("source") for anno in annos]
    anno_id = [anno.get("id") for anno in annos]
    return [pt, anno_id]


_get_map = {
    "point": _get_point_annotations,
    "line": _get_line_annotations,
    "sphere": _get_sphere_annotations,
    "bbox": _get_bbox_annotations,
    "group": _get_group_annotations,
    "polyline": _get_polyline_annotations,
}

_extraction_map = {
    "point": _extract_point_data,
    "line": _extract_line_data,
    "sphere": _extract_sphere_data,
    "bbox": _extract_bbox_data,
    "polyline": _extract_polyline_data,
    "group": _extract_group_data,
}


def _flatten_list_of_strings(l):
    out = []
    for x in l:
        if isinstance(x, list):
            out.extend(x)
        else:
            out.append(x)
    return out


def _extract_segments(anno):
    seg_data = anno.get("segments", [])
    seg_list = _flatten_list_of_strings(seg_data)
    return [int(x) for x in seg_list]


def _convert_geometry(
    state: dict,
    layer_name: str,
    anno_type: str,
    geometry: list,
    point_resolution: Sequence[float],
) -> list:
    """Convert extracted annotation geometry to viewer x, y, z at a resolution."""
    to_points, to_extents = _layer_point_converters(state, layer_name, point_resolution)
    if anno_type == "point":
        return [to_points(geometry[0])]
    if anno_type in ("line", "bbox"):
        return [to_points(geometry[0]), to_points(geometry[1])]
    if anno_type == "sphere":
        return [to_points(geometry[0]), to_extents(geometry[1])]
    if anno_type == "polyline":
        return [[to_points(pts) for pts in geometry[0]]]
    if anno_type == "group":
        sources = [None if p is None else to_points([p])[0] for p in geometry[0]]
        return [sources, geometry[1]]
    raise ValueError(f"Unknown annotation type '{anno_type}'")


def _generic_annotations(
    state,
    layer_name,
    description,
    linked_segmentations,
    tags,
    group,
    anno_type,
    anno_id=False,
    point_resolution: Optional[Sequence[float]] = None,
):
    annos = _get_map[anno_type](state, layer_name)
    out = _extraction_map[anno_type](annos)
    if point_resolution is not None:
        out = _convert_geometry(state, layer_name, anno_type, out, point_resolution)
    if description:
        desc = [anno.get("description", None) for anno in annos]
        out.append(desc)
    if linked_segmentations:
        out.append([_extract_segments(anno) for anno in annos])
    if tags:
        if not _is_spelunker_state(state):
            tag_list = [anno.get("tagIds", []) for anno in annos]
        else:
            # Only tag-like properties count. Comparing against 1 rather than
            # truthiness matters once numeric properties exist, where a value of
            # 0.5 is data rather than a set tag; True == 1 keeps bool props working.
            tag_indices = set(
                _tag_indices_and_labels(get_layer(state, layer_name), True)
            )
            tag_list = [
                [
                    ii
                    for ii, val in enumerate(anno.get("props", []))
                    if ii in tag_indices and val == 1
                ]
                for anno in annos
            ]
        out.append(tag_list)
    if group:
        group_ids = [anno.get("parentId") for anno in annos]
        out.append(group_ids)
    if anno_id:
        out.append([anno.get("id") for anno in annos])
    if len(out) == 1:
        return out[0]
    else:
        return out


def point_annotations(
    state: dict,
    layer_name: str,
    description: bool = False,
    linked_segmentations: bool = False,
    tags: bool = False,
    group: bool = False,
    anno_id: bool = False,
    *,
    point_resolution: Optional[Sequence[float]] = None,
):
    """Get all point annotation points and other info from a layer.

    Parameters
    ----------
    state : dict
        Neuroglancer state as JSON dict
    layer_name : str
        Layer name
    description : bool, optional
        If True, also returns descriptions as well. By default False
    linked_segmentations : bool, optional
        If True, also returns list of linked segmentations, by default False
    tags : bool, optional
        If True, also returns list of tags, by default False
    point_resolution : Sequence[float], optional
        If provided, coordinates are returned in the viewer's x, y, z at this resolution
        (in nanometers per unit), applying the layer's source transform. By default None,
        which returns coordinates as stored, in the layer's own source space.

    Returns
    -------
    anno_points : list
        List of N 3-element points (as list)
    anno_descriptions : list
        List of N strings (or None), only returned if description=True.
    anno_linked_segmentations : list
        List of N lists of object ids. Only returned if linked_segmentations=True.
    anno_tags : list
        List of N lists of tag ids. Only returned if tags=True.
    anno_group : list
        List of group ids (as string) or None for annotations. Only returned if group=True
    """
    return _generic_annotations(
        state,
        layer_name,
        description=description,
        linked_segmentations=linked_segmentations,
        tags=tags,
        group=group,
        anno_type="point",
        anno_id=anno_id,
        point_resolution=point_resolution,
    )


def line_annotations(
    state: dict,
    layer_name: str,
    description: bool = False,
    linked_segmentations: bool = False,
    tags: bool = False,
    group: bool = False,
    anno_id: bool = False,
    *,
    point_resolution: Optional[Sequence[float]] = None,
):
    """Get all line annotation points and other info from a layer.

    Parameters
    ----------
    state : dict
        Neuroglancer state as JSON dict
    layer_name : str
        Layer name
    description : bool, optional
        If True, also returns descriptions as well. By default False
    linked_segmentations : bool, optional
        If True, also returns list of linked segmentations, by default False
    tags : bool, optional
        If True, also returns list of tags, by default False
    point_resolution : Sequence[float], optional
        If provided, coordinates are returned in the viewer's x, y, z at this resolution
        (in nanometers per unit), applying the layer's source transform. By default None,
        which returns coordinates as stored, in the layer's own source space.

    Returns
    -------
    anno_points_A : list
        List of N 3-element points (as list) of the first point in each line.
    anno_points_B : list
        List of N 3-element points (as list) of the second point in each line.
    anno_descriptions : list
        List of N strings (or None), only returned if description=True.
    anno_linked_segmentations : list
        List of N lists of object ids. Only returned if linked_segmentations=True.
    anno_tags : list
        List of N lists of tag ids. Only returned if tags=True.
    anno_group : list
        List of group ids (as string) or None for annotations. Only returned if group=True
    """
    return _generic_annotations(
        state,
        layer_name,
        description,
        linked_segmentations,
        tags,
        group,
        "line",
        anno_id=anno_id,
        point_resolution=point_resolution,
    )


def bbox_annotations(
    state: dict,
    layer_name: str,
    description: bool = False,
    linked_segmentations: bool = False,
    tags: bool = False,
    group: bool = False,
    anno_id: bool = False,
    *,
    point_resolution: Optional[Sequence[float]] = None,
):
    """Get all bounding box annotation points and other info from a layer.

    Parameters
    ----------
    state : dict
        Neuroglancer state as JSON dict
    layer_name : str
        Layer name
    description : bool, optional
        If True, also returns descriptions as well. By default False
    linked_segmentations : bool, optional
        If True, also returns list of linked segmentations, by default False
    tags : bool, optional
        If True, also returns list of tags, by default False
    point_resolution : Sequence[float], optional
        If provided, coordinates are returned in the viewer's x, y, z at this resolution
        (in nanometers per unit), applying the layer's source transform. By default None,
        which returns coordinates as stored, in the layer's own source space.

    Returns
    -------
    anno_points_A : list
        List of N 3-element points (as list) of the first point in each bbox.
    anno_points_B : list
        List of N 3-element points (as list) of the second point in each bbox.
    anno_descriptions : list
        List of N strings (or None), only returned if description=True.
    anno_linked_segmentations : list
        List of N lists of object ids. Only returned if linked_segmentations=True.
    anno_tags : list
        List of N lists of tag ids. Only returned if tags=True.
    anno_group : list
        List of group ids (as string) or None for annotations. Only returned if group=True
    """
    return _generic_annotations(
        state,
        layer_name,
        description,
        linked_segmentations,
        tags,
        group,
        "bbox",
        anno_id=anno_id,
        point_resolution=point_resolution,
    )


def polyline_annotations(
    state: dict,
    layer_name: str,
    description: bool = False,
    linked_segmentations: bool = False,
    tags: bool = False,
    group: bool = False,
    anno_id: bool = False,
    *,
    point_resolution: Optional[Sequence[float]] = None,
):
    """Get all polyline annotation points and other info from a layer.

    Parameters
    ----------
    state : dict
        Neuroglancer state as JSON dict
    layer_name : str
        Layer name
    description : bool, optional
        If True, also returns descriptions as well. By default False
    linked_segmentations : bool, optional
        If True, also returns list of linked segmentations, by default False
    tags : bool, optional
        If True, also returns list of tags, by default False
    group : bool, optional
        If True, also returns list of group ids, by default False
    anno_id : bool, optional
        If True, also returns list of annotation ids, by default False
    point_resolution : Sequence[float], optional
        If provided, coordinates are returned in the viewer's x, y, z at this resolution
        (in nanometers per unit), applying the layer's source transform. By default None,
        which returns coordinates as stored, in the layer's own source space.

    Returns
    -------
    anno_points : list
        List of N polylines, each a list of 3-element points (as list).
    anno_descriptions : list
        List of N strings (or None), only returned if description=True.
    anno_linked_segmentations : list
        List of N lists of object ids. Only returned if linked_segmentations=True.
    anno_tags : list
        List of N lists of tag ids. Only returned if tags=True.
    anno_group : list
        List of group ids (as string) or None for annotations. Only returned if group=True
    anno_ids : list
        List of N annotation ids. Only returned if anno_id=True.
    """
    return _generic_annotations(
        state,
        layer_name,
        description,
        linked_segmentations,
        tags,
        group,
        "polyline",
        anno_id=anno_id,
        point_resolution=point_resolution,
    )


def sphere_annotations(
    state: dict,
    layer_name: str,
    description: bool = False,
    linked_segmentations: bool = False,
    tags: bool = False,
    group: bool = False,
    anno_id: bool = False,
    *,
    point_resolution: Optional[Sequence[float]] = None,
):
    """Get all sphere annotation points and other info from a layer.

    Parameters
    ----------
    state : dict
        Neuroglancer state as JSON dict
    layer_name : str
        Layer name
    description : bool, optional
        If True, also returns descriptions as well. By default False
    linked_segmentations : bool, optional
        If True, also returns list of linked segmentations, by default False
    tags : bool, optional
        If True, also returns list of tags, by default False
    point_resolution : Sequence[float], optional
        If provided, coordinates are returned in the viewer's x, y, z at this resolution
        (in nanometers per unit), applying the layer's source transform. By default None,
        which returns coordinates as stored, in the layer's own source space.

    Returns
    -------
    anno_points : list
        List of N 3-element center points (as list)
    radius_points : list
        List of N 3-element radii for each axis of the ellipsoid.
    anno_descriptions : list
        List of N strings (or None), only returned if description=True.
    anno_linked_segmentations : list
        List of N lists of object ids. Only returned if linked_segmentations=True.
    anno_tags : list
        List of N lists of tag ids. Only returned if tags=True.
    anno_group : list
        List of group ids (as string) or None for annotations. Only returned if group=True
    """
    return _generic_annotations(
        state,
        layer_name,
        description,
        linked_segmentations,
        tags,
        group,
        "sphere",
        anno_id=anno_id,
        point_resolution=point_resolution,
    )


def group_annotations(
    state: dict,
    layer_name: str,
    description: bool = False,
    linked_segmentations: bool = False,
    tags: bool = False,
    anno_id: bool = False,
    *,
    point_resolution: Optional[Sequence[float]] = None,
):
    """All group annotations and their associated points

    Parameters
    ----------
    state : dict
        Neuroglancer state as JSON dict
    layer_name : str
        Annotation layer name
    description : bool, optional
        If True, also returns descriptions as well. By default False
    linked_segmentations : bool, optional
        If True, also returns list of linked segmentations, by default False
    tags : bool, optional
        If True, also returns list of tags, by default False
    point_resolution : Sequence[float], optional
        If provided, coordinates are returned in the viewer's x, y, z at this resolution
        (in nanometers per unit), applying the layer's source transform. By default None,
        which returns coordinates as stored, in the layer's own source space.

    Returns
    -------
    group_points : list
        List of N 3-element points
    group_id: list
        List of N id strings for groups.
    anno_descriptions : list
        List of N strings (or None), only returned if description=True.
    anno_linked_segmentations : list
        List of N lists of object ids. Only returned if linked_segmentations=True.
    anno_tags : list
        List of N lists of tag ids. Only returned if tags=True.
    """
    return _generic_annotations(
        state,
        layer_name,
        description=description,
        linked_segmentations=linked_segmentations,
        tags=tags,
        group=False,
        anno_type="group",
        anno_id=anno_id,
        point_resolution=point_resolution,
    )


def extract_multicut(
    state: dict, seg_layer: str = None
) -> Tuple[np.array, np.array, np.array, int]:
    """Extract information entered into the multicut graph operation

    Parameters
    ----------
    state : dict
        Neuroglancer state
    seg_layer : str, optional
        Name of a segmentation layer or None. If None, the function will check how many segmentation
        layers there are and, if only one exits, choose it. If more than one segmentation layer is present,
        it errors. By default None

    Returns
    -------
    pts: np.array
        Nx3 array of points selected
    side: np.array
        N array with 'source' or 'sink', depending on which side the point is on.
    svids: np.array
        N array with selected supervoxel. If only points are selected (e.g. via clicking on the mesh),
        the value will be NaN.
    root_id: int
        Root id of the object to split
    """
    if seg_layer is None:
        seg_layers = segmentation_layers(state)
        if len(seg_layers) == 1:
            seg_layer = seg_layers[0]
        else:
            raise ValueError(
                "State has multiple segmentation layers. Please specify the layer to use."
            )
    l = get_layer(state, seg_layer)
    if "graphOperationMarker" not in l:
        raise ValueError(
            f"Segmentation layer '{seg_layer}' has no multicut points "
            "(no graphOperationMarker)."
        )
    pts = []
    svids = []
    side = []
    root_id = None

    source_data = l["graphOperationMarker"][0]
    for anno in source_data["annotations"]:
        pts.append(anno["point"])
        side.append("source")
        if root_id is None:
            root_id = int(anno["segments"][1])
        svid = int(anno["segments"][0])
        if svid != root_id:
            svids.append(svid)
        else:
            # This means that no supervoxel was directly selected
            svids.append(np.nan)

    sink_data = l["graphOperationMarker"][1]
    for anno in sink_data["annotations"]:
        pts.append(anno["point"])
        side.append("sink")
        svid = int(anno["segments"][0])
        if root_id is None:
            root_id = int(anno["segments"][1])
        if svid != root_id:
            svids.append(svid)
        else:
            # This means that no supervoxel was directly selected
            svids.append(np.nan)

    return np.array(pts), np.array(side), np.array(svids), root_id


def _concat_list(d):
    d_out = []
    for x in d:
        for y in x:
            d_out.append(y)
    return d_out


def _layer_point_converters(
    state: dict,
    layer_name: str,
    point_resolution: Optional[Sequence[float]],
) -> Tuple[Callable[[Any], list], Callable[[Any], list]]:
    """Functions converting a layer's stored points and extents for the dataframe.

    Without a ``point_resolution``, both return the stored coordinates unchanged.
    With one, points go through the layer's full coordinate transform into viewer
    x, y, z at that resolution. Extents, such as ellipsoid radii, are lengths, so
    they take the transform's linear part without its translation. That is exact
    for scaling and axis permutations; under a rotation an axis-aligned ellipsoid
    is no longer axis-aligned, and the radii are only its bounding half-widths.
    """
    if point_resolution is None:

        def unchanged(values: Any) -> list:
            return np.array(values).tolist()

        return unchanged, unchanged

    A, b = _layer_coordinate_transform(state, layer_name)
    resolution = np.asarray(point_resolution, dtype=float).reshape(3)
    A = A / resolution[:, np.newaxis]
    b = b / resolution
    rank = A.shape[1]

    def as_rows(values: Any) -> np.ndarray:
        arr = np.array(values, dtype=float)
        if arr.size == 0:
            return arr.reshape(0, rank)
        if arr.ndim != 2 or arr.shape[1] != rank:
            raise ValueError(
                f"Layer '{layer_name}' has a {rank}-dimensional coordinate space, "
                f"but an annotation has coordinates of shape {arr.shape[1:]}."
            )
        return arr

    def to_points(values: Any) -> list:
        return (as_rows(values) @ A.T + b).tolist()

    def to_extents(values: Any) -> list:
        return (as_rows(values) @ np.abs(A).T).tolist()

    return to_points, to_extents


def _parse_layer_dataframe(
    state, ln, expand_tags, point_resolution=None, split_points=False
):
    lns = []
    points = []
    anno_types = []
    pointBs = []
    linked_segs = []
    tags = []
    group_ids = []
    descs = []
    anno_ids = []
    to_points, to_extents = _layer_point_converters(state, ln, point_resolution)
    p_pt, p_desc, p_seg, p_tag, p_grp, p_aid = point_annotations(
        state,
        ln,
        description=True,
        linked_segmentations=True,
        tags=True,
        group=True,
        anno_id=True,
    )
    p_pt = to_points(p_pt)
    n_p_pts = len(p_pt)

    p_type = ["point"] * n_p_pts
    p_ln = [ln] * n_p_pts
    p_ptB = [np.nan] * n_p_pts

    lns.append(p_ln)
    points.append(p_pt)
    anno_types.append(p_type)
    pointBs.append(p_ptB)
    linked_segs.append(p_seg)
    tags.append(p_tag)
    group_ids.append(p_grp)
    descs.append(p_desc)
    anno_ids.append(p_aid)

    # Lines
    l_ptA, l_ptB, l_desc, l_seg, l_tag, l_grp, l_aid = line_annotations(
        state,
        ln,
        description=True,
        linked_segmentations=True,
        tags=True,
        group=True,
        anno_id=True,
    )
    l_ptA = to_points(l_ptA)
    l_ptB = to_points(l_ptB)
    n_l_pts = len(l_ptA)
    l_type = ["line"] * n_l_pts
    l_ln = [ln] * n_l_pts

    lns.append(l_ln)
    points.append(l_ptA)
    anno_types.append(l_type)
    pointBs.append(l_ptB)
    linked_segs.append(l_seg)
    tags.append(l_tag)
    group_ids.append(l_grp)
    descs.append(l_desc)
    anno_ids.append(l_aid)

    # Spheres
    s_ptA, s_ptB, s_desc, s_seg, s_tag, s_grp, s_aid = sphere_annotations(
        state,
        ln,
        description=True,
        linked_segmentations=True,
        tags=True,
        group=True,
        anno_id=True,
    )
    s_ptA = to_points(s_ptA)
    s_ptB = to_extents(s_ptB)
    n_s_pts = len(s_ptA)
    s_type = ["sphere"] * n_s_pts
    s_ln = [ln] * n_s_pts

    lns.append(s_ln)
    points.append(s_ptA)
    anno_types.append(s_type)
    pointBs.append(s_ptB)
    linked_segs.append(s_seg)
    tags.append(s_tag)
    group_ids.append(s_grp)
    descs.append(s_desc)
    anno_ids.append(s_aid)

    # Bboxes
    b_ptA, b_ptB, b_desc, b_seg, b_tag, b_grp, b_aid = bbox_annotations(
        state,
        ln,
        description=True,
        linked_segmentations=True,
        tags=True,
        group=True,
        anno_id=True,
    )
    b_ptA = to_points(b_ptA)
    b_ptB = to_points(b_ptB)
    n_b_pts = len(b_ptA)
    b_type = ["bbox"] * n_b_pts
    b_ln = [ln] * n_b_pts

    lns.append(b_ln)
    points.append(b_ptA)
    anno_types.append(b_type)
    pointBs.append(b_ptB)
    linked_segs.append(b_seg)
    tags.append(b_tag)
    group_ids.append(b_grp)
    descs.append(b_desc)
    anno_ids.append(b_aid)

    # Polylines
    pl_pts, pl_desc, pl_seg, pl_tag, pl_grp, pl_aid = polyline_annotations(
        state,
        ln,
        description=True,
        linked_segmentations=True,
        tags=True,
        group=True,
        anno_id=True,
    )
    pl_pts = [to_points(pts) for pts in pl_pts]
    n_pl_pts = len(pl_pts)
    pl_type = ["polyline"] * n_pl_pts
    pl_ln = [ln] * n_pl_pts
    pl_ptB = [np.nan] * n_pl_pts

    lns.append(pl_ln)
    points.append(pl_pts)
    anno_types.append(pl_type)
    pointBs.append(pl_ptB)
    linked_segs.append(pl_seg)
    tags.append(pl_tag)
    group_ids.append(pl_grp)
    descs.append(pl_desc)
    anno_ids.append(pl_aid)

    df = pd.DataFrame(
        {
            "layer": _concat_list(lns),
            "anno_type": _concat_list(anno_types),
            "point": _concat_list(points),
            "pointB": _concat_list(pointBs),
            "linked_segmentation": _concat_list(linked_segs),
            "tags": _concat_list(tags),
            "anno_id": _concat_list(anno_ids),
            "group_id": _concat_list(group_ids),
            "description": _concat_list(descs),
        }
    )
    if split_points:
        non_polyline = df["anno_type"] != "polyline"
        df.loc[non_polyline, "point_x"] = df.loc[non_polyline, "point"].apply(
            lambda x: x[0]
        )
        df.loc[non_polyline, "point_y"] = df.loc[non_polyline, "point"].apply(
            lambda x: x[1]
        )
        df.loc[non_polyline, "point_z"] = df.loc[non_polyline, "point"].apply(
            lambda x: x[2]
        )
        df.loc[non_polyline, "pointB_x"] = df.loc[non_polyline, "pointB"].apply(
            lambda x: x[0] if isinstance(x, list) else np.nan
        )
        df.loc[non_polyline, "pointB_y"] = df.loc[non_polyline, "pointB"].apply(
            lambda x: x[1] if isinstance(x, list) else np.nan
        )
        df.loc[non_polyline, "pointB_z"] = df.loc[non_polyline, "pointB"].apply(
            lambda x: x[2] if isinstance(x, list) else np.nan
        )
        df.loc[non_polyline, "point"] = np.nan
        df.drop(columns=["pointB"], inplace=True)

    if expand_tags:
        tag_dict = tag_dictionary(state, ln)
        for k, v in tag_dict.items():
            df[v] = df["tags"].apply(lambda x: k in x)
    return df


def selection_dataframe(state: dict, include_archived: bool = True) -> pd.DataFrame:
    """Return a dataframe with a row for each selected id across segmentation layers.

    Parameters
    ----------
    state : dict
        Neuroglancer state
    include_archived: bool, optional
        If True, include archived layers. By default True

    Returns
    -------
    pd.DataFrame
        Dataframe with columns: layer, id, visible
        Visible only applies in Spelunker states.
    """
    layer_names = segmentation_layers(state, include_archived=include_archived)
    ls = []
    selected_ids = []
    is_visible = []
    for l in layer_names:
        ids_vis, ids_nonvis = get_selected_ids(state, layer=l, return_nonvisible=True)
        ls.extend([l] * len(ids_vis + ids_nonvis))
        selected_ids.extend(ids_vis + ids_nonvis)
        is_visible.extend([True] * len(ids_vis) + [False] * len(ids_nonvis))
    return pd.DataFrame({"layer": ls, "id": selected_ids, "visible": is_visible})


def layer_dataframe(state: dict, include_archived: bool = True) -> pd.DataFrame:
    """Return a dataframe with a row for each layer in the state.

    Parameters
    ----------
    state : dict
        Neuroglancer state
    include_archived : bool, optional
        If True, include archived layers. By default True

    Returns
    -------
    pd.DataFrame
        Dataframe with columns layer, type, source
    """
    names = layer_names(state, include_archived=include_archived)
    types = [get_layer(state, l)["type"] for l in names]
    source = [layer_source(state, l) for l in names]
    archived = [get_layer(state, l).get("archived", False) for l in names]
    return pd.DataFrame(
        {"layer": names, "type": types, "source": source, "archived": archived}
    )


_ANNOTATION_COLUMNS = [
    "layer",
    "anno_type",
    "point",
    "pointB",
    "linked_segmentation",
    "tags",
    "anno_id",
    "group_id",
    "description",
]
_SPLIT_COLUMNS = [c for c in _ANNOTATION_COLUMNS if c != "pointB"] + [
    "point_x",
    "point_y",
    "point_z",
    "pointB_x",
    "pointB_y",
    "pointB_z",
]


def annotation_dataframe(
    state: dict,
    expand_tags: bool = False,
    point_resolution: Optional[Tuple[float, float, float]] = None,
    split_points: bool = False,
    include_archived: bool = True,
) -> pd.DataFrame:
    """Return a dataframe with all annotations across all annotation layers in the state.

    Parameters
    ----------
    state : dict
        Neuroglancer state dictionary
    expand_tags : bool, optional
        If True, expand tags into separate boolean columns named by the tag label. By default False.
        Note that if tag labels are duplicated in multiple layers, the values will appear in the same column.
    point_resolution : Tuple[float, float, float], optional
        If provided, points are returned in the viewer's x, y, z coordinates at this resolution
        (in nanometers per unit). Each layer's source transform is applied, including source
        dimensions that differ from the viewer's and any transform matrix. By default None, which
        returns coordinates as stored in the state: each layer in its own source space, which can
        differ between layers. A warning is raised when it does.
    split_points : bool, optional
        If True, points will be split into separate x, y, z columns. By default False.
    include_archived : bool, optional
        If True, include archived layers. By default True

    Returns
    -------
    pd.DataFrame
        Dataframe with columns: layer, anno_type, point, pointB, linked_segmentation, tags, anno_id, group_id, description.
        If expand_tags is True, an additional boolean column will be added for each tag.
    """
    layers = annotation_layers(state, include_archived=include_archived)
    if point_resolution is None:
        _warn_on_mixed_stored_coordinates(state, layers)
    dfs = [
        _parse_layer_dataframe(
            state,
            ln,
            expand_tags,
            point_resolution=point_resolution,
            split_points=split_points,
        )
        for ln in layers
    ]
    if not dfs:
        return pd.DataFrame(
            columns=_SPLIT_COLUMNS if split_points else _ANNOTATION_COLUMNS
        )
    return pd.concat(dfs, ignore_index=True)


def _warn_on_mixed_stored_coordinates(state: dict, layers: list) -> None:
    """Warn when stored coordinates cannot be read as one x, y, z frame.

    Without a ``point_resolution`` the dataframe holds coordinates as stored, so it is
    only coherent if every layer with annotations stores them the same way, as x, y, z.
    """
    frames = {}
    for ln in layers:
        if not get_layer(state, ln).get("annotations"):
            continue
        try:
            frames[ln] = _layer_coordinate_transform(state, ln)
        except (KeyError, TypeError, ValueError):
            # A layer that cannot be resolved is reported when a resolution is
            # requested; it must not break parsing raw coordinates.
            continue
    if not frames:
        return
    names = list(frames)
    A0, b0 = frames[names[0]]
    differ = any(
        frames[ln][0].shape != A0.shape
        or not np.allclose(frames[ln][0], A0)
        or not np.allclose(frames[ln][1], b0)
        for ln in names[1:]
    )
    unaligned = [ln for ln in names if not _is_axis_aligned_xyz(*frames[ln])]
    if not differ and not unaligned:
        return
    if differ:
        detail = "these layers store coordinates in different spaces: " + ", ".join(
            f"'{ln}' ({_describe_frame(*frames[ln])})" for ln in names
        )
    else:
        detail = (
            "these layers do not store plain x, y, z coordinates (their transform "
            "rotates, permutes, or translates them, or adds dimensions): "
            + ", ".join(f"'{ln}'" for ln in unaligned)
        )
    warnings.warn(
        "annotation_dataframe returned coordinates as stored, but "
        f"{detail}. Pass point_resolution (e.g. [1, 1, 1] for nanometers) to get "
        "every point in the same viewer x, y, z coordinates.",
        UserWarning,
        stacklevel=3,
    )


def _describe_frame(A: np.ndarray, b: np.ndarray) -> str:
    if _is_axis_aligned_xyz(A, b):
        return "resolution " + " x ".join(f"{v:g}" for v in np.diag(A)) + " nm"
    return "transformed"


class StateParser:
    def __init__(self, state: dict):
        """Convenience class for parsing neuroglancer states.

        Parameters
        ----------
        state : dict
            Neuroglancer state as a JSON dict
        """
        self._state = Box(state)

    @property
    def state(self):
        return self._state

    @property
    def layer_names(self) -> list:
        return layer_names(self.state)

    @property
    def is_spelunker_state(self):
        return _is_spelunker_state(self.state)

    @property
    def image_layers(self) -> list:
        return image_layers(self.state)

    @property
    def segmentation_layers(self) -> list:
        return segmentation_layers(self.state)

    @property
    def annotation_layers(self) -> list:
        return annotation_layers(self.state)

    def annotation_dataframe(
        self,
        expand_tags: bool = False,
        point_resolution=None,
        split_points: bool = False,
        include_archived: bool = True,
    ) -> pd.DataFrame:
        """Get a dataframe with all annotations across all annotation layers in the state.

        Parameters
        ----------
        expand_tags : bool, optional
            If True, expand tags into separate boolean columns named by the tag label. By default False.
            Note that if tag labels are duplicated in multiple layers, the values will appear in the same column.
        point_resolution : Tuple[float, float, float], optional
            If provided, points are returned in the viewer's x, y, z coordinates at this resolution
            (in nanometers per unit). Each layer's source transform is applied, including source
            dimensions that differ from the viewer's and any transform matrix. By default None, which
            returns coordinates as stored in the state: each layer in its own source space, which can
            differ between layers. A warning is raised when it does.
        split_points : bool, optional
            If True, points will be split into separate x, y, z columns. By default False.
        include_archived : bool, optional
            If True, include archived layers. By default True

        Returns
        -------
        pd.DataFrame
            Dataframe with columns layer, anno_type, point, pointB, linked_segmentation, tags, anno_id, group_id, description.
            If expand_tags is True, an additional column will be added for each tag.
        """

        return annotation_dataframe(
            self.state,
            expand_tags=expand_tags,
            point_resolution=point_resolution,
            split_points=split_points,
            include_archived=include_archived,
        )

    def layer_dataframe(self, include_archived: bool = True) -> pd.DataFrame:
        """Get a dataframe with a row for each layer in the state.

        Parameters
        ----------
        include_archived : bool, optional
            If True, include archived layers. By default True

        Returns
        -------
        pd.DataFrame
            Dataframe with columns layer, type, source containing layer information.
        """
        return layer_dataframe(self.state, include_archived=include_archived)

    def selection_dataframe(self, include_archived: bool = True) -> pd.DataFrame:
        """Get a dataframe with a row for each selected id across segmentation layers.
        Parameters
        ----------
        include_archived: bool, optional
            If True, include archived layers. By default True

        Returns
        -------
        pd.DataFrame
            Dataframe with columns: layer, id, visible
            Visible only applies in Spelunker states.
        """
        return selection_dataframe(self.state, include_archived=include_archived)
