---
title: Precomputed Annotations
---

Annotations stored inside a Neuroglancer state are convenient for a few hundred points, but every one of them travels with the link.
For larger collections, such as every synapse of a set of cells, Neuroglancer reads annotations from the *precomputed* format instead: files in a cloud bucket that the viewer loads piece by piece as you browse.
The `nglui.precomputed` module writes a DataFrame in this format.

Written annotations can carry:

- **Properties**: numeric or categorical values per annotation, such as synapse size or compartment, which shaders can use for color and size.
- **Relationships**: segment IDs per annotation, such as the pre- and postsynaptic root IDs of a synapse. With a relationship linked to a segmentation layer, Neuroglancer can show only the annotations of the selected segments.

!!! important "Tensorstore required!"

    The `nglui.precomputed` module writes with [tensorstore](https://google.github.io/tensorstore/).
    Install it with `pip install nglui[precomputed]`, or `pip install nglui[full,precomputed]` to also read the coordinate space from a CAVEclient or segmentation source.
    See the tensorstore documentation for [setting up credentials](https://google.github.io/tensorstore/kvstore/gcs/index.html#gcs-authentication) for writing to cloud buckets.

## Writing points

Each annotation type has its own writer: `PointAnnotationWriter`, `LineAnnotationWriter`, `BoundingBoxAnnotationWriter`, and `EllipsoidAnnotationWriter`.
A writer is set up once with the coordinate space and the columns to use, and then writes a DataFrame to a path.

For example, to write the output synapses of a few cells from a CAVE synapse table, with synapse size as a property and both partner root IDs as relationships:

``` py
from nglui.precomputed import PointAnnotationWriter

syn_df = client.materialize.synapse_query(pre_ids=root_ids)

writer = PointAnnotationWriter(
    segmentation_source=client,
    point_column="ctr_pt_position",
    property_columns=["size"],
    relationship_columns=["pre_pt_root_id", "post_pt_root_id"],
    id_column="id",
)
writer.write(syn_df, "gs://my-bucket/annotations/synapses")
```

Positions come from `point_column`, which can be:

- a single column of `[x, y, z]` arrays, such as `"pt_position"`;
- a prefix that expands to `{prefix}_x`, `{prefix}_y`, and `{prefix}_z`, such as `"ctr_pt_position"` for split position columns;
- a list of three column names, such as `["x", "y", "z"]`.

Annotation IDs come from `id_column`, or from the DataFrame index if it is not set.
They must be unique non-negative integers.

The writer will not write over existing annotations: if the path already holds an `info` file, it raises `FileExistsError`.
Remove the old data first to rewrite it.

## Coordinates and resolution

The writer needs the coordinate space of the output, given in one of three ways:

- `segmentation_source`: a CAVEclient, a CloudVolume, or a segmentation source URL, whose resolution is used. This needs `cloud-volume`.
- `resolution`: the size in nm of one unit along each axis, such as `[4, 4, 40]`.
- `coordinate_space`: a Neuroglancer `CoordinateSpace`.

Input positions are taken to be in the units of that resolution.
If they are in different units, set `data_resolution` to their size in nm and they are rescaled before writing.
For example, positions in nm written to a layer at the resolution of the segmentation:

``` py
writer = PointAnnotationWriter(
    segmentation_source=client,
    data_resolution=[1, 1, 1],
    point_column=["x", "y", "z"],
)
```

## Properties

Each column in `property_columns` becomes a typed property:

- Floats become `float32`. Integers keep their size up to 32 bits; 64-bit integers are stored as 32-bit, which works when their values fit.
- Strings, categoricals, and booleans become enum properties, whose labels Neuroglancer shows. Categoricals keep their category order; strings are sorted. Missing values get the label `"null"`.

Neuroglancer properties are at most 32 bits.
Integer values that do not fit, such as root IDs, raise an error rather than wrap silently.
Store IDs as relationships instead.

In the viewer, a shader reads a property with `prop_<name>()`, for example `setPointMarkerSize(prop_size() / 100.0)`.

## Relationships and segment filtering

Each column in `relationship_columns` becomes a relationship, indexed so Neuroglancer can look up the annotations of a segment quickly.
A column holds one segment ID per annotation, or a list of IDs for annotations related to several segments.

To show only the annotations of the segments selected in the viewer, link the relationship to a segmentation layer and turn on filtering:

``` py
from nglui.statebuilder import ViewerState

(
    ViewerState()
    .add_image_layer(client.info.image_source())
    .add_segmentation_layer(client.info.segmentation_source(), name="seg", segments=root_ids)
    .add_annotation_layer(
        source="precomputed://gs://my-bucket/annotations/synapses",
        name="synapses",
        linked_segmentation={"pre_pt_root_id": "seg"},
        filter_by_segmentation=True,
    )
).to_link()
```

## Lines, boxes and ellipsoids

The other writers take two position columns in place of `point_column`, each in any of the forms above:

- `LineAnnotationWriter` and `BoundingBoxAnnotationWriter`: `point_a_column` and `point_b_column`, the two ends or opposite corners.
- `EllipsoidAnnotationWriter`: `center_column` and `radii_column`.

Properties, relationships, IDs, and coordinates work the same way for every type.

## Spatial index

Neuroglancer loads annotations by region through a multi-scale spatial index, which the writer builds automatically.
By default, chunks are split to stay close to cubic until each holds about `limit` annotations (10,000).
Set `chunk_size` to use a uniform grid with a fixed finest chunk size instead.
