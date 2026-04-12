# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.6] — 2026-04-12

### Added
- `extract_node_time_history(nodes, components, study, index_base)`: extract full time histories for one or more mesh nodes by 1-based node label (default) or 0-based position index (`index_base=0`). Returns `times`, `node_ids`, `node_indices`, `coords`, `data`, and `units` — reads only the requested HDF5 rows, never the full field.
- `node_ids()`: return the 1-based node labels stored in `/Model/Nodes/Id`.

### Improved
- `probe_point` and `extract_along_line` now use `_read_component_at_time`, reading at most 2 HDF5 timestep slices instead of the full `(N, T)` matrix — substantially lower memory and I/O on large files with node-major chunking.
- `extract_time_history` now queries the KDTree first and loads only the `k` nearest nodes via `_read_component_nodes`, then applies vectorised IDW weights across all timesteps at once — avoids allocating the full field for large models.
- `extract_components_along_line` uses the same single-time slice approach as `extract_along_line`.

## [0.1.0] — 2025-XX-XX

### Added
- Initial release
- **Converter** (`cmslh5-convert`): extract mesh, elements, physical groups, and physics fields from COMSOL `.mph` to `.cmslh5`
- **Parallel extraction** (`--workers N`): distribute field extraction across multiple COMSOL worker processes for large models (millions of nodes)
- **Selective field extraction** (`--fields`): extract only the fields you need
- **Reader** (`CmslH5Reader`): read nodes, elements, studies, fields from `.cmslh5`
- **Line extraction**: sample fields along parametric curves with temporal and spatial interpolation
- **Point probes**: evaluate any component at any point and time
- **Time history**: full time series at monitoring points
- **Multi-component extraction**: multiple fields along the same line in one call
- **Comparison** (`compare_files`): diff two `.cmslh5` files field-by-field
- **Statistics** (`stats`): `time_average`, `time_rms`, `time_min_max`, `fft_at_point`, `field_statistics`
- **Export** (`export`): `to_csv`, `line_to_csv`, `to_vtk`
- **ParaView plugin**: native reader with study selection, animation bar, domain colouring
- Shared internal modules (`_fields`, `_interp`, `_expr`) so converter and reader stay in sync
- Test suite with synthetic fixture
- Documentation: README, user guide, API reference
