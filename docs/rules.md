# Rules

This page lists every rule that rashid applies. For an overview of each validation pass, see the [README](../README.md).

## Understand Findings

Each finding contains a stable rule ID in the form `PTL-<GROUP>-<NNN>`. It also contains a severity, a message, and the path of the affected file.

When applicable, a finding also contains:

- A `json_pointer` that locates the problem in the file.
- An imperative `fix_hint` that describes the repair.
- Structured `expected` and `actual` values for concrete comparisons, such as checksums.

Every metadata error includes a fix hint. If a JSON location exists, the error also includes a pointer. A coverage test enforces these requirements.

These fields support an agent-based repair cycle: check the catalog, apply the hints, and check it again.

Severities follow the Portolan specification. MUST requirements produce errors, and SHOULD requirements produce warnings. The following rules need more context or use a different severity:

- `PTL-CNF-002` produces a warning when a schema URI differs from the root catalog's URI. The specification makes this exception because a mixed-version catalog remains valid.
- `PTL-CNF-004` produces a warning when an extension version is behind the registry. The registry can advance after a catalog pins the current version, so the catalog is behind rather than broken.
- `PTL-TTL-002` produces a warning because its machine-generated title check is heuristic. A severity override can promote it.
- `PTL-PRO-002` produces an info finding when a mirror lacks a `canonical` link. Metadata cannot show whether the upstream publisher provides STAC.
- `PTL-EXT-002` produces an info finding when an object declares an extension the profile's registry does not list. The finding records that rashid did not validate against that schema. It does not claim the object is wrong.
- `PTL-EXT-000` produces a warning when one extension schema cannot be fetched or resolved. rashid reports it once for each URI and validates every other extension.
- `PTL-VIZ-004` produces an info finding when a large vector lacks a visual derivative. The render-path MUST depends on whether source rendering is viable, which metadata cannot prove. The 100 MB threshold is also heuristic.
- `PTL-VIZ-007` applies to a collection when its raster items have two or more distinct bboxes. Each item's bbox must cover at most half of the collection's extent. Metadata cannot show that the items share bands and a time, so rashid reports nothing for fewer or larger items.
- `PTL-MIR-003` produces a warning. The MUST it cites, `PORTO-FMT-041`, already has an error-severity check in `PTL-MIR-002`. Rule `003` reaches an asset that neither the role nor the filename names as a mirror, so its evidence is weaker. See [Unmarked item mirrors](#unmarked-item-mirrors).
- `PTL-MIR-004` produces a warning. The specification names stac-geoparquet as the format of an item mirror, and `PORTO-FMT-040` is a SHOULD. No requirement states the columns. See [Item mirror columns](#item-mirror-columns).
- `PTL-PRT-003` produces a warning. The MUST it cites, `PORTO-FMT-017`, requires the partition extension, which defines the glob as the path to the collection's own files. No sentence states that a glob is unique.
- `PTL-PRV-004` produces a warning. The MUST it cites, `PORTO-CORE-046`, requires providers, and no sentence forbids text in angle brackets in them.

`PTL-CNF-004` reads `src/rashid_core/_schemas/extension-registry.json`. This file contains the profile's registry table from `stac/README.md` in the specification.

At vendor time, `scripts/vendor_spec_fixtures.py` parses that table. The rule ignores extensions that the registry does not list. `PTL-CNF-001` and `PTL-CNF-002` handle the Portolan schema URI's version.

The same file drives `PTL-EXT-001` and the schema vendoring. `scripts/vendor_stac_schemas.py` reads the registry and fetches the `$ref` closure of every pinned extension into `src/rashid_core/_schemas/extensions/`. A version pinned in the specification arrives with its schema on the next spec sync. rashid needs no code change to validate against it.

A registered extension declared at a version the registry does not pin is validated against the schema of the version it declares. rashid fetches that schema over https unless the package retains a compatibility version. Contacts v0.1.1 remains packaged beside v1.0.0. A newer schema would report fields that the declared version never defined. A skip would let a catalog turn its schema errors into a `PTL-CNF-004` warning when it declares an older version.

## Understand Special Cases

An alternate-language tree translates a catalog but is not part of that catalog. The specification defines this behavior in `core.md` under Alternate-Language Trees.

`CatalogGraph.translation_roots()` finds a translation root. It follows the root catalog's `rel:"alternate"` links with the `application/json` media type.

Five rules account for these separate trees:

- `PTL-LNK-001` does not require a translation root to have a `parent` link.
- `PTL-LNK-002` does not require the catalog to have a `child` link to a translation root.
- `PTL-COL-003` checks ID uniqueness within one language tree. A collection can keep the same ID in each language.
- `PTL-PRT-003` compares `partition:glob` values within one language tree. The translations of a collection share its files.
- `PTL-LNK-010` reports a `child` or `item` link that enters a translation tree.

`PTL-COL-001` applies only to the exact structure that the specification prohibits. That structure has one item, one data asset on the item, and no data asset on the collection.

The rule permits several items, several data files, and partitioned collections. If collection assets omit `roles`, rashid cannot decide whether the rule applies. `PTL-AST-001` reports that omission instead.

`PTL-COL-005` reports a collection that owes items but publishes none. Two signals show this fault, and each one is sufficient:

- Two or more raster scene files sit in the collection directory, and no asset of the collection declares them.
- The collection registers an `items.parquet` mirror. That registration is itself a claim that items exist.

The disk signal takes precedence when both apply, so one collection produces one finding. The message names the requirements that the structure breaks.

The mirror signal reads metadata only. It therefore applies when the `data` extra is absent, when the Parquet file is unreadable, and when the asset is remote. `PTL-DAT-016` stands back from a collection with no items and keeps its row-level comparisons for collections that have them.

Any declaration exempts a file, including a `source` original and an alternate representation. The rule counts undeclared files only, so it never overlaps `PTL-COL-004`. The following structures are also exempt:

- A collection with one scene file. The specification makes a lone COG a collection asset with no item directory.
- A partitioned collection. The specification permits partitions that are not items.
- A collection whose items sit under a catalog below it. Containment moves, but ownership does not.
- A collection in an alternate-language tree. Each tree is judged against its own directory and its own items.

`PTL-VIZ-001` reports when metadata cannot identify a collection as geospatial or tabular. The specification identifies tabular data through a Parquet geometry column, which requires the data pass.

If the collection has no thumbnail, the rule produces a warning and names the missing signals. The requirement is a MUST, so silence could imply that the collection passed. A collection with a thumbnail meets the requirement either way and produces no finding.

`PTL-VIZ-004` reports the same uncertainty at info severity when its own recommendation would otherwise apply.

The following metadata signals identify a geospatial collection:

- An item geometry.
- A spatial media type: PMTiles, COG, or COPC.
- A `table:primary_geometry` value on the collection or any non-`source` asset.
- A geometry column in `table:columns` on the collection or any non-`source` asset.

A geometry column has a type that contains `geometry` or `geography`, or one of these names, in any case: `geometry`, `geom`, `geography`, `geog`, `shape`, or a name that starts with `wkb_`. Esri exports use `Shape`, and GDAL/OGR uses `wkb_geometry`. A name does not count when the declared type is text, a number, a boolean, a date, or a time, because those types cannot hold geometry. The quoted labels of an `enum` type are text, so `enum('geometry', 'other')` is not a geometry type.

A declared column list without a geometry column identifies a tabular collection. The collection is then exempt from the thumbnail requirement. A binary column, such as type `binary` or `byte_array`, can hold WKB geometry. If the list has one, metadata cannot decide, and the rule reports the uncertainty. Set `table:primary_geometry` to name the geometry column.

The rule's message reports absent geometry evidence only. `PTL-COL-005` answers whether the collection owes items at all, so a structural fault never reaches the reader through a sentence about thumbnails.

### Raster PMTiles and the GeoParquet reference

`PTL-AST-009` applies `PORTO-FMT-062`, which `formats.md` states under Vector. `PORTO-FMT-062` requires "the GeoParquet data used to create the PMTiles file". A PMTiles archive of rendered raster tiles has no such file, and the rule still reports it. Portolan publishes raster as COG. A raster basemap belongs to a tile service, which renders XYZ tiles from the COGs. The catalog then needs no pyramid of its own.

The hint names that route beside the GeoParquet options. The fix for a raster basemap is removal of the PMTiles asset, with the COG kept in place.

### Unmarked item mirrors

`PTL-MIR-001` and `PTL-MIR-002` find a mirror by the `collection-mirror` role or the `items.parquet` filename. An asset that lacks the role and uses another filename reads as ordinary collection data. Both rules then report nothing. `PTL-MIR-003` warns about a collection Parquet asset that reads as a mirror on other evidence. That evidence comes in two strengths.

Strong evidence, either one of these:

- The `table:columns` list that applies to the asset is a STAC item schema. It declares `id` and `geometry` and `assets`, plus one of `stac_version`, `collection`, or `links`.
- One role is an items-like spelling: `stac-items`, `stac_items`, `items`, `item-mirror`, or `items-mirror`.

Weak evidence, which needs both halves:

- `items` is a whole word of the asset key, of the filename, or of a directory in the path. A separator bounds the word, so `line_items` matches and `lineitems` does not.
- The column list that applies to the asset declares `assets` or `stac_version`. An ordinary table has no reason to use either name.

A name on its own proves nothing, because `sale_items.parquet` is an ordinary table of sales rows. Only strong evidence answers `PTL-MIR-001`. An unrelated Parquet file never hides a missing mirror, and rule `001` never disagrees with rule `003` about one collection.

The rule skips an asset that `PTL-MIR-002` recognizes. One asset then gets one finding. It also skips a `source` asset, which is an upstream original.

A column list on the asset takes priority over a list on the collection. One list on a collection applies to every Parquet asset of that collection, and metadata cannot say which file holds the items. The rule reports each candidate, and its message states that the collection declares the columns.

## Item mirror columns

`PTL-MIR-004` reads the Parquet schema of each item mirror in the data pass, and no rows. It compares the schema with the [stac-geoparquet specification](https://github.com/radiantearth/stac-geoparquet-spec/blob/main/stac-geoparquet-spec.md):

| Column | Type |
|---|---|
| `id` | String |
| `stac_extensions` | List of strings |
| `geometry` | WKB or GeoArrow geometry |
| `bbox` | Struct with the numbers `xmin`, `ymin`, `xmax`, and `ymax` |
| `links` | List of structs with the strings `href` and `rel` |
| `assets` | Struct with one struct for each asset, and a string `href` in each |
| `datetime`, `start_datetime`, `end_datetime` | Timestamp, when the column is present |

Writers such as `stac-geoparquet` and `rustac` leave out a column that is empty in every item. The rule therefore accepts a missing column, or one of any type, when none of the collection's items fills the field. When rashid read no items, it accepts only a `stac_extensions` column that is missing or of the null type.

The rule doesn't compare the values of `links` or `assets` with the items. It doesn't require the `stac-geoparquet` key in the file metadata, because `rustac` and DuckDB don't write it. It doesn't read the files that a `partition:glob` matches.

## Rule Groups

| Group | Rules | Checks |
|---|---|---|
| `PTL-GEN` | 000–002 | Requires a root `catalog.json` and parseable object files. Rule `002` gives one information finding when rashid read the catalog over https by following links. A crawl reads only the documents that links point to, so `PTL-LNK-002` cannot report an object without an inbound link, and `PTL-COL-005` cannot report scene files beside a collection. Rule `002` warns when the crawl stopped at the document limit or when the fetch of a document failed. |
| `PTL-LNK` | 001–003, 006–010 | Checks required structural links, child and item completeness, link types, and resolved target objects. In a local catalog, rule `006` also requires each other relative link to name a file or a directory in the tree. It skips a file that is [absent on purpose](#files-kept-out-of-git), unless a version link names it. A file in a hidden directory counts as absent, because rashid does not read hidden directories. Resolves an absolute link through the published base the root `self` link names. Requires a `rel:"icon"` logo to have a renderable media type, title, and relative `href`. Keeps `child` and `item` links out of alternate-language trees. |
| `PTL-TTL` | 001–004 | Requires non-empty titles and descriptions, human-readable titles, and titles on child and item links. Rule `004` warns when the title of a `child` or `parent` link differs from the title of its target. It ignores case and white space. Links to one target with the same wrong title give one finding, with a count. |
| `PTL-BBX` | 001 | Requires finite, sentinel-free WGS84 bounding boxes with south less than or equal to north. Supports 2D and 3D boxes. |
| `PTL-TMP` | 001–002 | Requires an item datetime or interval, RFC 3339 values, and a start before or equal to the end. A second of `60` is valid only in the last minute of a month in UTC. |
| `PTL-PRV` | 001–004 | Requires at least one producer and exactly one host. The host must appear last and include a URL or email address. Warns when the name, URL, or email address of a provider holds text in angle brackets, as in `Name <url>`. A lone `<` or `>` is valid. |
| `PTL-LIC` | 001–003 | Requires an SPDX identifier or `other`, a license link for `other`, and no `proprietary` value. |
| `PTL-FIL` | 001–006 | Requires `AGENTS.md` and `README.md` on disk. Requires Markdown links with `rel:"agents"` and `rel:"describedby"`. Requires a non-empty README with a title heading. Warns heuristically when a collection README omits license or provenance information. Rule `006` warns when a relative link in `README.md` or `AGENTS.md` leaves the catalog, or names no file or directory, with one finding for each guide. For a catalog URL, the live pass gives its own finding. It skips code, and it accepts a path that an asset, a link, or a `partition:glob` declares, because a git checkout can omit the data. For a catalog URL, the live pass sends a HEAD for each of these links, and a second HEAD when the first answer is an error. It warns when the host answers that the target is absent. Without the live pass, `PTL-GEN-002` says that the links are not checked. |
| `PTL-AST` | 001–010, 012–015 | Checks asset `href`, media type, and roles on assets. Rule `001` skips `item_assets` entries, which are templates. Requires the COG media type for primary raster data. Rule `002` reports an absolute `href` that does not use HTTPS. The finding is an error unless the asset's `alternate` field has an HTTPS URL, and a warning if it does. Requires `file:size` and multihash-encoded `file:checksum`; their absence produces a warning under the SHOULD requirement. A malformed `file:size` or a null `file:checksum` is an error, because no file can match it. The finding for an absent field is information when the asset is on another host than the catalog, because `PORTO-CORE-028` makes both fields optional for data that the publisher does not host. A `source` asset on the catalog's own host still gets the warning. The catalog's host comes from the catalog URL or from the root `self` link. Without one, each `href` that names a host counts as another host. An asset with an HTTPS `alternate` on the catalog's host is not on another host. A Zarr store asset is exempt from the `file:checksum` recommendation, because a store is a key prefix and has no digest of its own. It still needs `file:size`, the total size of the objects in the store. Rule `003` exempts assets that refer to their containing STAC object and reports either field on them as an error. Prohibits assets on catalogs. Rule `007` requires each collection to refer to its data: an asset with the `data` role on the collection or on one of its items, or a `partition:glob`. PMTiles alone does not supply primary data. Rule `008` requires each item to carry an asset with the `data` role. A PMTiles asset with that role counts. Rule `009` requires PMTiles assets to carry `visual` and reference GeoParquet through their collection or its items, or through `partition:glob`. A PMTiles archive of rendered raster tiles has no such GeoParquet, and the rule reports it; see [Raster PMTiles and the GeoParquet reference](#raster-pmtiles-and-the-geoparquet-reference). A declared column list stops a data asset from counting as GeoParquet only when it excludes geometry. A geometry column, as `PTL-VIZ-001` defines it, a binary column, or a `table:primary_geometry` value keeps the reference. Rule `010` warns when an asset has no `title` or `description`. Rule `012` rejects `*` or `[` in a data asset's `href`, because a data asset links to one file. The requirement has no exception for the brackets of an IPv6 host. Rule `013` reports two assets that link the same file and give it a different `file:size`, or a different digest of one hash function. Both values cannot match the bytes (`PORTO-CORE-030`). The rule compares all collections and items of the catalog and gives one finding for each file and size, and one for each file and hash function. It compares relative and http(s) hrefs, and only when they certainly name one object: the same host and the same key. An `alternate` counts as a copy of its asset, unless it gives its own size or digest. Rules `009` and `012` skip an asset with the `source` role. Rule `014` warns when the declared `type` of an asset does not match the suffix of its `href`, such as `application/json` for a `.md` file. It knows Markdown, JSON, CSV, Parquet, PMTiles, TIFF, PNG, JPEG, and WebP, and skips an `href` with a query, a `text/html` page, and a general type such as `application/octet-stream`. It also warns when an asset or a link that declares a file type leads to `source.coop`, which answers with a web page; `data.source.coop` serves the file. In a local catalog, rule `015` reports an error for each asset whose relative `href` names no file on disk, unless the file is [absent on purpose](#files-kept-out-of-git). For a catalog URL, `PTL-LIV-009` asks the host. |
| `PTL-VER` | 001 | Warns about inconsistent version navigation. See [Version chains](#version-chains). |
| `PTL-CNF` | 001–005 | Requires a versioned Portolan schema URI that agrees with the root catalog. Requires the STAC version extension for dataset versioning. Requires each registered extension to use the version in the profile's extension registry. Rule `004` skips the partition extension on a collection, because `PTL-PRT-001` reports its version there. Rule `005` gives information when the root declares a profile version other than the newest one that rashid bundles. See [Which spec version rashid applies](#which-spec-version-rashid-applies). |
| `PTL-PRO` | 001–004 | Checks mirror `via` and `canonical` links plus the `updated` synchronization time. A `via` link's media type matches `text/html` without its parameters, such as `charset`. Rule `003` also requires `updated` on each catalog, the root or a sub-catalog, whose collections are all mirrors. Rule `004` warns about upstream links on official catalogs, because the spec sentence has no requirement keyword. |
| `PTL-VIZ` | 001–008 | Requires thumbnails on geospatial collections, style assets for visual derivatives, and `rel:"pmtiles"` registration for PMTiles. A visual COG without the `data` role needs no style asset. Other visual derivatives and PMTiles still need one. Reports large vectors without a visual derivative. Requires the MapLibre style media type in PMTiles collections. Requires the `default` role on one of several styles. Recommends an overview for a collection of two or more rasters, and a datetime or interval on each overview. An overview is a collection asset typed as COG with both the `visual` and `overview` roles. The `overview` role alone marks a generic STAC preview, which these rules ignore. |
| `PTL-STR` | 000–001 | Checks STAC 1.1.0 core structure offline with the included core schemas. Rule `000` warns when the pass cannot run. |
| `PTL-SCH` | 000–002 | Checks every object against its declared Portolan profile schema. Rule `000` warns when the pass cannot run. Rule `002` warns when a schema map URI applies to no validated document. |
| `PTL-EXT` | 000–002 | Checks every object against the schemas of the STAC extensions it declares. Pinned versions use packaged schemas. A registered extension at another version uses its fetched schema. Rule `000` warns when the pass or one schema cannot load. Rule `002` reports once per catalog that an unregistered extension was not validated. `--schema-allow-network` fetches and validates it instead. |
| `PTL-DAT` | 000–021, 023–034 | Compares asset bytes with metadata and format requirements. Checks `file:checksum`, `file:size`, format signatures, bounding boxes, and coordinate reference systems. An asset whose href uses another scheme, such as `s3`, is read through its HTTPS `alternate`. One `PTL-DAT-000` info lists the assets that have no HTTPS alternate. An asset whose local file is absent gets no finding here, because `PTL-AST-015` reports it. Rule `003` reports an error for a Parquet, PMTiles, PNG, or JPEG file that is empty or does not start as its declared format does. It also does so for a Parquet file that does not end with a footer, and for a version 3 PMTiles file that ends before the data that its header lists. A source asset gets this error only when its bytes are another of these formats or a TIFF. For a remote PMTiles file that rashid does not read in full, it requests the last byte that the header lists. A remote Parquet file that rashid does not read in full is not checked for a cut. Requires valid COGs with internal overviews, down to a level that one tile spans across or down. A file that is not a TIFF is not valid. GDAL reads the TIFF alone, without sidecar files, because a VRT or a sidecar can name files on any host. A COG that ends before its last block is not valid. rashid finds the last block in the block index and checks that the file reaches its end. For a remote COG, it reads at most the last 4,096 index entries and requests one byte. A remote COG whose last 4,096 blocks are all sparse is not checked for a cut. Requires embedded band statistics, and valid percentages for nodata bands. Statistics that no pixels can have are an error: a minimum above the maximum, a negative standard deviation, or a mean outside the range. Requires GeoParquet 1.1 or 2.x, per-row-group statistics, and suitable row-group size. Statistics can use a bounding-box covering column or native 2.x `GeospatialStatistics`. Each native geometry column needs native statistics or a covering column of its own. When the primary column has a covering, another column without them gives a warning only. A GeoParquet 2.x file that relies on native statistics gets a warning that recommends a covering column. Another file, such as one without a `geo` key, does not get this warning. Rule `012` warns, and does not report an error, on a pre-release version such as `1.1.0-rc.1`. It also warns on an outdated `geo` key in a file whose native geometry columns already meet the format rule. Requires square internal tiles no larger than 512 pixels. Requires one Parquet schema across partition files, and accepts different Arrow types that Parquet stores as one type. rashid matches a relative `partition:glob` on local disk, and lists an `s3`, `gs`, or `az` glob without credentials, up to 10,000 objects, or up to 1,000,000 with `--full-scan`. The bucket's `storage:schemes` entry on the collection or a parent sets the endpoint. rashid reads the footers of up to 64 evenly spaced matched files, always the first and the last, and reads boxes or geometry rows for rule `006` in at most 4 of them. In any of the 64, rashid can also read the geometry column of a row group whose footer gives no bounds, to check that each geometry there is null or empty. A `PTL-DAT-000` warning reports a listing that the bucket refuses, that finds no bucket on another service, or that matches no file. A `PTL-DAT-000` info reports a sample, or a bucket that rashid does not list, such as a requester-pays bucket. Applies the tabular SHOULD requirements for `table:columns` and `extent.temporal` to plain-Parquet collection assets with temporal columns. Compares an item mirror's row count, IDs, geometry, datetime, and bounding box with the collection's items. Rule `017` recommends `table:columns` for GeoParquet data assets, on the collection, item properties, or each asset. It also recommends them on a partitioned collection whose first readable partition file has geometry. Rule `018` recommends that the overview, as `PTL-VIZ` defines it, be 8-bit RGB with an optional alpha band. Rule `019` recommends a nodata value, an alpha band, or a mask for each item-level data COG with three or more bands, the imagery scenes that clients draw as photos. An asset with a mask role, such as `cloud` or `data-mask`, is not a scene. Rule `020` warns when a `table:columns` entry of a data asset has no description. For a collection with no data asset, it checks the collection's own `table:columns`. Rule `021` warns when a class `color_hint` differs from the red, green, and blue of the color table entry embedded in the COG band it describes, ignoring case (`PORTO-FMT-054`). It reports an error when the metadata's band count disagrees with the file and the class list is in the wrong place for the file (`PORTO-FMT-050`). Examples are a list on the asset of a multi-band file and a list on a band that the file does not have. It reads only the class lists on the asset itself. Rule `006` warns when rows are not spatially ordered. It measures order with the spec's spatial-order method, which is still a draft and not part of conformance. Rule `023` warns when a native geometry column gives its CRS in a form other than inline PROJJSON or a `projjson:<key>` reference. An absent CRS means OGC:CRS84. Rule `024` runs only with `--full-scan`. It decodes every full-resolution block, and reports an error when a local block does not decode. A raster with a block too large to decode in 256 MiB of memory gives information only. It also reports an error when a band has no valid pixel at full resolution but its coarsest overview has some. In a band with no nodata value or mask, it reports one constant value at full resolution under a coarsest overview that varies. A lossy codec such as JPEG can itself empty a faint base, so under one only an internal mask is compared. Rule `025` compares `table:columns` with the columns of the Parquet files. It warns about a declared column that no data file has, a file column that the list leaves out, a type of another kind, and a `table:primary_geometry` that is not the primary geometry column of the file. A list on a collection or in item properties describes all its data assets together, and an asset can have its own list. A bounding-box covering column and a partition key do not have to be in both. Rule `026` warns when the `bbox` in the `geo` key differs from the extent that the row-group statistics give. The tolerance is 0.01 degrees, or 1 km in a projected CRS. rashid then uses the extent from the statistics to check the STAC bounding box. A null `crs` in the `geo` key means an unknown CRS, and rashid gives information and compares no bounds. Rule `027` warns when the Amazon S3 endpoint has no bucket of the name in an `s3` glob, and no `custom-s3` entry in `storage:schemes` names it. Rule `028` reports an error for each `statistics` object with a minimum of 1.7e308 or more, or a maximum of -1.7e308 or less. An exporter writes such values, close to `DBL_MAX`, when it read no pixel. It reads the object, its assets without the `source` role, `bands`, and `raster:bands`. Rule `029` warns when a collection has `proj:epsg` at its root and declares version 2 or later of the projection extension, without also version 1. Version 2 replaced that field with `proj:code`. Rules `028` and `029` read metadata only, so they also run without the data pass. Rule `030` warns when a Parquet file with rows compresses no column. Any codec passes, and the specification recommends zstd. It applies to plain Parquet and item mirrors too. Rule `031` gives information when one column name has types of different kinds in the Parquet data assets of a collection or an item, such as text in one table and numbers in another. A join or a union on that column may need a cast. Different widths, and integers beside real numbers, count as one kind. Binary, geometry, and nested types are not compared. For an asset that rashid does not read, its own `table:columns` gives the types. The rule does not compare the tables of different items. Rule `032` warns when a Parquet footer has more than one `geo` key, when the Arrow schema in the file has a different one, or when only the Arrow schema has the key. rashid checks the file with the key of the footer, or with the copy when the footer has none. GeoParquet describes one key, and two readers can use different ones. Rules `033` and `034` read every geometry, so they do not run by default. `--full-scan` turns them on. Rule `033` warns when a geometry has a type that the `geometry_types` of its column does not list, such as `Point Z` for points with a z value. It does not report a listed type that no row has. Rule `034` warns when a geometry has a coordinate outside the bbox in the `geo` metadata, outside the statistics of its row group, or outside the bbox of the item or the extent of the collection. A reader that skips row groups by their statistics would lose such a row. The longitude of a geometry that can cross the antimeridian is not compared with the statistics of a covering. Such a geometry reaches past 180 or -180 degrees, or is wider than 180 degrees. It allows 0.01 degrees or 1 kilometer for rounding, or one unit when the CRS is not known and the numbers can be degrees, and it compares x and y, not z or m. Only the primary geometry column is compared with the catalog, and only when its coordinate reference system is known. A projected point on a pole is not compared by longitude, because all meridians meet there. Both rules give one finding with a count and an example row. Rows count from 0 in file order. Null and empty geometries have no type and no coordinates. A geometry that rashid cannot decode, or cannot convert to WGS84, gives information. So do statistics of a row group that rashid cannot read or use. They scan every file that a `partition:glob` matches, so a full scan can read a whole bucket. A glob gets one finding for each comparison, with the number of files and rows and one example. A warning says when rashid could not read a file, or when the listing of the bucket stopped before its end. Rule `000` warns when the geospatial stack cannot load, and when an unexpected error stops the checks of one asset or partition file. Source and alternate assets are exempt from format MUST requirements. A file with native `GEOMETRY`/`GEOGRAPHY` columns and no `geo` key is the third accepted form and gets the same rules. Plain Parquet is exempt from GeoParquet rules. Those rules apply to an item mirror like any other spatial table. |
| `PTL-LIV` | 000–012 | Checks the hosting server's Data Storage MUST requirements for asset URLs on HTTPS hosts. An asset whose href uses another scheme, such as `s3`, is probed through its HTTPS `alternate`. An `href` with a user name or a password gets no request. One `PTL-LIV-000` info lists the assets and the `rel: pmtiles` links with such an `href`, and the assets that have no HTTPS URL on a probed host. A `rel: pmtiles` link to a URL that no asset uses is probed as a partial-read file. Range rules apply only to assets with a partial-read media type: COG, Parquet, PMTiles, and COPC. For each host with such an asset, checks ranged GET support through `206` and `Accept-Ranges: bytes`, `Content-Length` on HEAD, exposed `Content-Range`, `Accept-Ranges`, and `ETag`, and preflight support. The preflight must answer `2xx` and permit the origin. It must also allow `Range` and the conditional-request headers. HEAD size must match `file:size`. Rule `001` also asks for a range from the middle of the file, which must come back with the exact `Content-Range`. No ranged answer may have a `Content-Encoding` other than `identity` or `aws-chunked`, which only describes an upload. Rule `003` checks the CORS origin of a GET and a HEAD on every probed host, including a publish host that serves only metadata. That host gets no preflight. A response permits the read only with `Access-Control-Allow-Origin: *` or the exact origin of the request. Each redirect must permit the read too, as in a browser. After a redirect to another origin, the request origin is `null`, and a partial-read file needs a preflight answer from the redirect target. The publish base comes from the catalog URL, from `--live-base-url`, or from the root catalog's absolute `self` link. With a base, absolute asset hrefs on other hosts are upstream copies and are not probed. Without a base, rashid cannot tell its own hosts from upstream hosts, so rules `001` to `005`, `008`, `009`, and `012` give warnings, and one `PTL-LIV-000` info asks for a base. With a base, relative asset hrefs are probed too, and rule `006` sends one HEAD for each distinct link target under the base and reports each target that does not answer `2xx`. This covers `child`, `item`, `parent`, `root`, `self`, `agents`, `describedby`, and every other link that resolves under the base. For `via`, `canonical`, `license`, and `describedby` links to other hosts, rule `006` sends one HEAD for each URL, for at most 64 URLs in a run. It sends nothing to a host that has a private, loopback, or other non-global address, and it does not follow a redirect to one, so a catalog cannot lead rashid into a private network. It gives an info when a HEAD and a GET both answer `404` or `410`. Any other answer appears only in the `live` block of the `--json` report, counted by relation and host. Other links to other hosts are not probed. Rule `007` needs a base from the caller: the URL that you check, or `--live-base-url` with `--live`. It warns when the root has no absolute `self` link, or when that link names a location other than that base. A root that declares profile `v0.1.0`, `v0.1.1`, or `v0.1.2` gets no warning for a missing link, because those profiles forbid it. Rule `008` reports an asset or link target that redirects to a URL that is not `https`. The probe does not follow that redirect, so no request leaves `https`. Rule `009` reports an asset that answers `404` or `410`, and rule `006` does not repeat it for a link to the same URL. Rule `010` is a warning for a host that meets the requirements and still fails requests that browsers and range readers send: a range from the end of the file, a range past the end, an `If-None-Match` with the current `ETag`, and a HEAD with a `Range`. It also warns when an answer with a `304`, `404`, or `416` lacks the CORS headers. The specification does not require these answers. Rule `011` warns when a HEAD answers with a `Content-Type` that names another format than the declared `type`, such as `application/octet-stream` for PMTiles. It gives one finding for each host and declared type. Parameters such as the charset do not count, and every JSON type matches every other JSON type. Rule `012` reports a host that answers the ranged GET, or the GET of a Zarr store, with HTTP/1.0. It is a warning for a host that only a redirect leads to, and for one whose only HTTP/1.0 answer is a redirect, because a proxy can send that. An answer of `429` or `5xx`, except `501`, gives a `PTL-LIV-000` "unreachable" warning. So does a redirect to a host that does not answer; the warning names that host. With `--live-strict`, a file under the publish base that does not answer is an error, so the run fails. A denied asset stays a warning, but a link target must answer `2xx`, so rule `006` reports a denied link target as an error. An answer of `401` or `403` gives one `PTL-LIV-000` warning for each host and status, which counts the files and names the first ten with their roles. When HEAD succeeds but no ranged GET on the host gets past a `5xx`, rule `001` reports the host. Only a `2xx` answer has its size compared. When the first asset on a host redirects off `https`, is missing, denies access, or is unreachable, the range and CORS probes use the next asset of the same kind that answers, and try at most five. When no partial-read asset qualifies, the first other asset gets the CORS check. Rule `000` names the checks that did not run. Rule `000` warns when no asset is available to probe or a host is unavailable. A denial gives no size or range error; [#267](https://github.com/portolan-sdi/rashid/issues/267) tracks authenticated checking. |
| `PTL-PRT` | 001–003 | Requires a partitioned collection to declare the partition extension at v1.x and provide `partition:scheme`, `partition:keys`, and `partition:glob`. Rejects a relative or HTTP `partition:glob`, which clients cannot list. It also rejects a `file` URL and a bucket URL with no key pattern. Warns when the scheme is not `s3`, `gs`, or `az`. Warns when two collections of one language tree declare the same absolute `partition:glob`. |
| `PTL-CLS` | 001–003, 005–006 | Checks every `classification:classes` list, whether it is on a STAC 1.1 `bands` entry, a legacy `raster:bands` entry, an asset, an `item_assets` template, or an item's properties. A legacy `raster:bands` list that repeats the class list and `nodata` of its `bands` entry, or of the asset of a single-band raster, is not checked again. Rule `001` warns when the object does not declare the classification extension, which the profile's extension registry lists at SHOULD for classified rasters. Rule `002` requires each class to have a `title` (`PORTO-FMT-052`). The classification extension's own schema never reaches a list inside core `bands`, so rule `002` also applies the extension's class object there; `PTL-EXT-001` reports it everywhere else. Rule `003` requires a class to be marked `nodata` if and only if its value is the band's `nodata` value (`PORTO-FMT-057`). It skips a list in the wrong place, even when rule `005` is disabled, because the `nodata` beside a list in the wrong place is not the band's. Rule `005` requires the list to be on the data asset of a single-band raster, or on the band it describes in STAC 1.1 `bands` for a multi-band raster (`PORTO-FMT-050`). A legacy `raster:bands` list alone is in the wrong place. Rule `006` warns when a collection's items have a class list that its `item_assets` template does not have in the same place (`PORTO-FMT-051`); an item list in the wrong place is left to rule `005`. Source assets are exempt from the `title` requirement of rule `002` and from rules `003` to `006`. A band inherits `nodata` from its asset. |
| `PTL-COL` | 001–005 | Requires a single-file collection to expose data through a collection asset instead of one item. Prohibits nested collections. Requires collection IDs to follow the naming convention and remain unique within their language tree. Requires raster scenes to appear on items instead of the collection. Requires a collection to publish the items that its scene files or its item mirror imply. |
| `PTL-CAT` | 001 | Recommends subcatalogs when a catalog or collection has at least 20 ungrouped collections or items. Subcatalogs do not count as ungrouped children. |
| `PTL-ZAR` | 001–020 | Checks a Zarr store asset against the Zarr profile of the specification. Reads only Zarr metadata, never chunk data. Requires Zarr v3, the `spatial` and `proj` conventions, the `multiscales` convention when the store has or needs a pyramid, the `application/vnd.zarr; version=3` media type on an asset whose `href` names a group, an affine `spatial:transform` on every renderable array with the spatial axes last and Y before X, row-major storage, `proj:code` or `proj:projjson` in the store attributes, a multiscale pyramid whose coarsest level fits in 4 chunks, `cube:variables` for more than one data variable, a display range, a declared `nodata`, chunking that reads no more than 8 samples per drawn sample, chunks of 256 to 1024 samples on X and Y, and codecs with a JavaScript implementation. A band dimension is exempt from the chunk-length rule but still counts toward the 8-sample bound. The lower chunk bound does not apply to a spatial axis shorter than 256 samples. An 8-bit array with three or more bands needs no display range, and an array with an alpha band needs no `nodata`. A convention counts as declared only when `zarr_conventions` carries its UUID. An asset counts as a Zarr store when its media type names Zarr however it is spelled, or when a `data` asset at a `.zarr` prefix has no media type or `application/octet-stream`; rule `004` then names the media type the profile requires. Rule `003` probes the store's cross-origin policy from the live pass, for every store on any host, and exempts a `source` asset. The probe reads the store's `zarr.json`. The live pass does not probe a store `href` as an asset, because a store `href` names a key prefix and a host returns no object for it. A store whose `href` uses another scheme, such as `s3`, is read and probed through its HTTPS `alternate`. Rule `001` reports a store root without `zarr.json` as a warning, because a Zarr v2 store has none. This applies to a remote 404 and to a local Zarr v2 directory. Rule `001` reports a store that it cannot read for another reason as information. It also reports information when it finds no data variable, because the checks for each array then do not run. Rule `020` warns when `proj:shape`, on the asset or its object, is the height and width of no data array at any level. It gives nothing when the consolidated metadata, the declared names, or the axis names do not show every shape. No profile sentence requires this agreement. See [Checks that only warn](#checks-that-only-warn). |
| `PTL-MIR` | 001–004 | Recommends an `items.parquet` mirror for a raster collection with scene items. Requires a published mirror to be a collection asset with the `collection-mirror` role and `application/vnd.apache.parquet` media type, as the stac-geoparquet specification defines. Rules `001` and `002` find a mirror by that role or by the `items.parquet` filename. Rule `003` warns about a collection Parquet asset that reads as an item mirror on other evidence, without the role and without that filename. Only its strong evidence answers rule `001`. See [Unmarked item mirrors](#unmarked-item-mirrors). Rule `004` runs in the data pass and warns about a mirror without the stac-geoparquet columns. See [Item mirror columns](#item-mirror-columns). |

`rashid_core.registry.CHECKS` provides the same list in machine-readable form. It maps each check ID to its description, highest possible severity, specification requirements, and validation pass. Checks without a manifest requirement record the reason in `spec_note`.

The per-rule summary and JSON `summary.by_rule` object read this registry. Call `rashid_core.describe(rule_id)` to get a rule's description.

The catalog tree loads from a local directory. `CatalogGraph` in `src/rashid_core/catalog.py` provides the only metadata I/O layer and loads the tree in one pass. For a catalog URL, `src/rashid_core/remote.py` first fetches the tree into a temporary directory by following the `child`, `item`, and JSON `alternate` links from the root, and by fetching `AGENTS.md` and `README.md` beside each catalog and collection. `CatalogGraph` then loads that directory. The graph records the URL as `base_url`, so the data pass reads relative asset hrefs from the host and the live pass probes under the same base.

### Checks that only warn

The specification gives some requirements the status `incubating`. Today all of them are in the Zarr profile. Such a requirement is not part of the conformance rules of the current Portolan version, so a store that breaks one is still conformant.

A `PTL-ZAR` check gives a warning at most, also for a MUST requirement. `rashid_core.registry` rejects a `PTL-ZAR` check that declares an error severity. Before rashid builds the report, the runner changes an error finding from such a check to a warning. The cap runs after severity overrides, so `severity` configuration cannot make a `PTL-ZAR` finding an error. A Zarr store with broken metadata gives warnings, and the run still passes.

## Which spec version rashid applies

rashid checks every catalog against the requirements of the newest Portolan profile version that it bundles. `rashid --version` lists the bundled versions and the portolan-spec commit they come from. A root catalog can declare an older or a newer version. Then `PTL-CNF-005` gives one information finding on the root. The finding states the declared version and the version that rashid applies.

The `validator` block of the `--json` report gives the same facts. Its fields are `bundled_profiles`, `applied_profile`, `declared_profile`, `spec_commit`, and `passes`. The `$schema` field names the JSON Schema of the report, and `report_version` gives its version. Each GitHub release of rashid carries that schema as `rashid-report-v1.1.0.schema.json`, and the wheel carries it too. The `data` block says which files the data pass could read: `scope` is `all`, `local`, or `none`. With a reader or a validator of your own, it is null, because rashid does not know what it reads. The `not_checked` list says what the run left out. Each entry gives `what`, a `count`, a `reason`, `names`, which holds the ids of the rules that a `RulesConfig` disables or the URIs of the schemas that `--offline` leaves out, and `total`, which is the number of collections when `--collection` leaves some out. The text report gives the same facts in the lines that start with `Not checked:`. `passed` and the exit code do not depend on this list. The `live` block is present when the live pass ran. It says for how many declared assets the host served the file, had no such file, denied access, or did not answer, and how many were not probed. Its `hosting` field gives the publish base, the time of the check, and whether each hosting check ran on every file, on a sample, or not at all. The text report gives the same counts in its last line. The `$schema` URI resolves only after the specification site publishes the schema.

The `--schema` pass is different. It validates each object against the schema of the version that the root declares. It uses a bundled copy when one exists. Otherwise it fetches the schema with `--schema-allow-network`, or it uses a schema from `--schema-map`.

## Files Kept Out of Git

Every link in a catalog must resolve (`PORTO-CORE-035`), and a relative one resolves against the catalog's own files (`PORTO-CORE-036`). A catalog in git can still leave its data files out of the repository. rashid accepts an absent file, for an asset, its `alternate`, and a link, in four cases:

- Git ignores the path. rashid asks `git check-ignore`, which reads each `.gitignore`, with negated patterns. The ignore file of the user and `.git/info/exclude` do not count, because no clone has them.
- git-annex has a symlink in place of the file.
- DVC has a `.dvc` file for the file or for a directory above it.
- A sparse checkout leaves out the file, and git tracks it. A sparse checkout that leaves out a whole collection still gives an error on the `child` link.

Git does not explain the absence of a file that it tracks, although a pattern matches the file. Outside a git repository, no file is ignored. The same is true when git ignores the root `catalog.json`. When git is not installed or does not answer, rashid cannot tell, and one `PTL-AST-015` warning replaces the errors. The same is true below a directory whose `.gitignore` the sparse checkout leaves out.

Git keeps no empty directory. In a repository, an absent path that ends in `/` and that no pattern matches gives a warning, because the author can have files there that git ignores.

Git does not read the configuration of the catalog's repository, which can name programs to run. It sends no request and writes nothing to the repository.

These checks read no data file, so `--no-data` and `--data-scope local` keep them.

## Network Cost

For a directory, only the extension pass and the data pass use the network by default. `--live` adds the live pass. A catalog URL adds the crawl, and turns the live pass on. Only the data pass transfers asset bytes.

| Pass | Requests | Data transferred |
|---|---|---|
| Crawl (catalog URL only) | One GET for each document that a `child`, `item`, or JSON `alternate` link points to, plus two for the `AGENTS.md` and `README.md` beside each catalog and collection. rashid sends up to 8 requests at a time and stops at 10000 documents. | The STAC JSON and Markdown of the tree. |
| Metadata | None | Catalog JSON from the local tree. |
| Structural | None | Nothing. The core schemas ship in the wheel. |
| Extensions | One GET for each declared version of a registered extension whose schema the package does not include. With `--schema-allow-network`, also one for each extension that the registry does not list. `--no-data` does not change this. | One schema document for each request. |
| Schema | Only with `--schema-allow-network` | One schema document when the package does not include the requested version. |
| Data | Zero or more requests for each remote asset | Asset bytes, as described below. |
| Live | At most nine requests for each host with a partial-read asset, and two for each other host, when the first asset answers without a redirect. Each redirect adds a request, and when the first does not answer or denies access, rashid tries up to five other assets of the same kind, and for a partial-read asset then up to five of the other assets. Also one HEAD for each distinct asset URL. With a publish base, one HEAD for each distinct link target under the base that the crawl did not fetch. For a catalog URL, this includes the relative links in `README.md` and `AGENTS.md`. Also one HEAD for each `via`, `canonical`, `license`, or `describedby` URL on another host, for at most 64 URLs, and one GET to confirm each `404` or `410`. | Response headers and a few bytes for the range checks. |

Use [`--offline`](#run-without-requests) to send no request.

Most data checks read only the required bytes at known offsets. Examples include a COG header, a Parquet footer, or one geometry column. These checks use HTTP range requests or `/vsicurl/`.

Two checks can require the complete asset. `PTL-DAT-001` recomputes the multihash, and `PTL-DAT-002` counts the bytes. With `--full-scan`, `PTL-DAT-024` also reads every full-resolution block of each COG, in addition to the bytes that those two read, and `PTL-DAT-033` and `PTL-DAT-034` read every geometry of each GeoParquet file. A full scan also checks the footer and the row order of every partition file in a bucket, where a normal run reads a sample. It can therefore read a whole bucket. No scan runs by default.

rashid reads an asset in full when it has either of these values:

- A `file:checksum` that rashid can compute.
- An integer `file:size`.

If an asset has neither value, rashid reads only the first 128 bytes, for the format. It also reads the end of a local Parquet or PMTiles file, and requests one more byte of a remote PMTiles file. It does not fetch the asset when no media type is available to confirm.

`PORTO-CORE-028` defines `file:size` and `file:checksum` as SHOULD requirements. A publisher can omit them when it cannot process bytes on another host and remain conformant.

When these values exist, rashid verifies them. Therefore, complete byte validation can transfer every byte of large remote assets. The metadata claims require this transfer; the reader implementation does not. If the host compresses the file on the way, only a match counts, and a difference is an information finding. The same is true for a status other than 200, which rashid sees only for a URL that it reads over urllib, such as one with a query.

## Limit Data Checks to Local Assets

A checksum needs every byte of the file, so rashid has no option for a partial check. Check the files before you upload them. When an option leaves files out, the text report says so, and the `not_checked` list of the `--json` report counts them.

`--data-scope all` is the default. It reads local files and remote HTTPS assets.

`--data-scope local` runs every data rule against assets inside the catalog tree. It leaves remote assets untouched and reads none of their bytes.

Use `local` when you own the metadata but do not control the asset host, as with a mirror. This option preserves checks for the catalog's files. Those checks include GeoParquet ordering, row-group statistics, and item-mirror comparisons for a collection's `items.parquet`.

`--no-data` omits all those checks. The catalog in [issue #86](https://github.com/portolan-sdi/rashid/issues/86) prompted the local scope option. Its 924 items identify 1,848 remote assets and declare 1.86 TB. The operator does not control that host. Its three local files total 1.2 MB.

Combine `--data-scope local` with `--live` to recover most checks for remote assets. `PTL-LIV-002` compares the declared `file:size` of each COG, Parquet, PMTiles, or COPC asset with the `Content-Length` from HEAD. This check verifies those sizes without transferring asset bytes. Only `file:checksum` requires the object itself.

The Python API accepts a reader factory instead of a scope flag:

```python
from rashid_core import ValidationOptions, validate
from rashid_core.api import LocalOnlyReader

report = validate("path/to/catalog", options=ValidationOptions(data_reader_factory=LocalOnlyReader))
```

Pass the same factory to run the data pass directly:

```python
from rashid_core import validate_data
from rashid_core.api import LocalOnlyReader

report = validate_data(graph, reader_factory=LocalOnlyReader)
```

Two settings omit the data pass instead of limiting it:

- `--no-data` skips the pass.
- A `RulesConfig` that disables every rule from `PTL-DAT-001` through `PTL-DAT-023`, every rule from `PTL-DAT-025` through `PTL-DAT-027`, every rule from `PTL-DAT-030` through `PTL-DAT-032`, `PTL-MIR-004`, and every `PTL-ZAR` rule except `PTL-ZAR-003`, skips the pass. With `--full-scan`, the list must also include `PTL-DAT-024`, `PTL-DAT-033`, and `PTL-DAT-034`.

If you disable only some data rules, the pass still runs and suppresses only those findings.

## Run Without Requests

`--offline` sends no request. The data pass reads only the files in the catalog directory, as with `--data-scope local`. The extension pass does not fetch the schema of an extension version that the package lacks. PROJ does not download datum grids, also when `PROJ_NETWORK` is `ON`. The report lists the remote assets and the schemas as not checked, and they do not fail the run.

The option is a usage error with a catalog URL, `--live`, or `--schema-allow-network`. In Python, set `ValidationOptions(offline=True)`. A reader or a validator of your own must itself send no request.

## Limit File and Hosting Checks to Collections

`--collection ID` limits the data pass and the live pass to the collections with this `id` and their items. Repeat the option for more collections. rashid still loads the whole catalog, and every other check covers all of it. Findings outside the two passes, and their effect on the exit code, stay the same.

The live pass then checks no links of catalogs. An `id` that no collection has is a usage error. If rashid could not read a file of the catalog, the run goes on, the finding for that file gives the reason, and a `Not checked:` line gives each `id` that no collection has. The option also needs one of the two passes, so `--no-data` without `--live` is an error. An `id` names its collection in each language tree. In Python, set `ValidationOptions(collections=["roads"])`. Both errors are a `ValueError` there.

## Development

Install the development dependencies:

```bash
uv sync
```

Install the repository hooks:

```bash
uv run prek install
```

Commits follow [Conventional Commits](https://www.conventionalcommits.org). The commit message hook uses commitizen to enforce the format.

## Version chains

`PTL-VER-001` checks version links on catalogs, collections, and items, even when the extension declaration is missing. `PTL-CNF-003` checks version field declarations separately.

The [Portolan versioning requirement](https://github.com/portolan-sdi/portolan-spec/blob/main/specs/portolan/core.md#conformance-and-versioning) delegates dataset versioning to the [STAC version extension](https://github.com/stac-extensions/version). Its navigation semantics follow [RFC 5829](https://www.rfc-editor.org/rfc/rfc5829.html).

The rule produces warnings for:

- A predecessor, successor, or latest link within the catalog whose target is a file that is not a readable STAC object.
- A missing reciprocal link between a predecessor and successor, unless the partner link has a target that cannot be resolved.
- A cycle, including a self predecessor or successor.
- A latest link whose target has a successor in the known version graph.
- A deprecated resource whose latest link points to itself. The extension requires the link to name the resource to use instead.
- More than one latest link on the same resource, even when the targets are not loaded.
- A `version-history`, `has-version`, or `is-version-of` link without an `href`.

In a local catalog, `PTL-LNK-006` reports each relative version link whose target file is absent, as an error.

A version history may be a changelog, catalog, or collection. Branches and merges are allowed. A version that is not deprecated may link to itself as latest.

Version labels need not match IDs or dates and may repeat within a collection. Unrelated histories may have different heads. Deprecation does not change the version graph.

Resolution uses the graph's existing href policy, including absolute STAC links under the language root's published self base. The metadata rule cannot check absolute `version-history`, `has-version`, and `is-version-of` links or targets outside that base because it does not fetch them. If an inverse link cannot be judged, the rule leaves that pair unchecked.

In a crawl, `PTL-LNK-006` reports one of these links only when the crawl asked for the document and the host answered that it does not exist. The live pass checks the others.

For remote catalogs, the rule checks reciprocity, cycles, and whether latest points to a head using only targets already loaded in the graph. A predecessor or successor link to any other target leaves its pair unchecked. It enforces the limit of one latest link without fetching missing targets.

`is-version-of` and `has-version` describe an overarching resource rather than predecessor and successor edges. They do not join the version graph.

The rule cites no numbered requirement: the manifest has no entry for the delegated extension's navigation semantics. Its stable ID uses a separate metadata group and does not consume a data-pass ID.
