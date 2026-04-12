"""
cmslh5.reader — High-level reader for .cmslh5 files.

No COMSOL dependency.  Requires only h5py, numpy, scipy.
"""

import numpy as np
import h5py
from pathlib import Path
from typing import Optional, Union, List, Tuple, Dict

from cmslh5._fields import resolve_component, available_components, COMPONENT_MAP
from cmslh5._interp import interpolate_spatial_idw, interpolate_temporal
from cmslh5._expr import generate_line_points


class CmslH5Reader:

    def __init__(self, path: str):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f'{self.path} not found')
        self._hf: Optional[h5py.File] = h5py.File(str(self.path), 'r')
        self._coords: Optional[np.ndarray] = None
        self._kdtree = None
        self._study_cache: Optional[List[dict]] = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._hf is not None:
            self._hf.close()
            self._hf = None

    def _ensure_open(self):
        if self._hf is None:
            raise RuntimeError('File is closed.')

    def nodes(self) -> np.ndarray:
        self._ensure_open()
        if self._coords is None:
            self._coords = np.array(self._hf['Model/Nodes/Coordinates'], dtype=np.float64)
        return self._coords

    def n_nodes(self) -> int:
        return self._hf['Model/Nodes/Coordinates'].shape[0]

    def bbox(self) -> Tuple[np.ndarray, np.ndarray]:
        c = self.nodes()
        return c.min(axis=0), c.max(axis=0)

    def connectivity(self) -> np.ndarray:
        self._ensure_open()
        return np.array(self._hf['Model/Elements/Connectivity'])

    def element_types(self) -> np.ndarray:
        self._ensure_open()
        return np.array(self._hf['Model/Elements/Type'])

    def domain_legend(self) -> Dict[int, str]:
        self._ensure_open()
        leg = self._hf.get('Model/Elements/DomainLegend')
        if leg is None:
            return {}
        ids = np.array(leg['Id'])
        names = np.array(leg['Name'])
        return {int(i): (n.decode() if isinstance(n, bytes) else str(n))
                for i, n in zip(ids, names)}

    def physical_groups(self) -> List[str]:
        self._ensure_open()
        pg = self._hf.get('Model/Physical_Groups')
        return list(pg.keys()) if pg else []

    def _get_kdtree(self):
        if self._kdtree is None:
            from scipy.spatial import cKDTree
            self._kdtree = cKDTree(self.nodes())
        return self._kdtree

    def studies(self) -> List[dict]:
        self._ensure_open()
        if self._study_cache is not None:
            return self._study_cache
        ag = self._hf.get('Analysis')
        if ag is None:
            self._study_cache = []
            return []
        result = []
        for i, key in enumerate(sorted(ag.keys())):
            sg = ag[key]
            times = np.array(sg['Times']) if 'Times' in sg else np.array([0.0])
            fields = [k for k in sg.keys() if k != 'Times']
            _lbl = sg.attrs.get('comsol_study_label', key)
            label = _lbl.decode() if isinstance(_lbl, bytes) else str(_lbl)
            is_td = bool(sg.attrs.get('is_time_dependent', len(times) > 1))
            field_info = {}
            for fname in fields:
                ds = sg[fname]
                comps = list(ds.attrs.get('components', []))
                unit = str(ds.attrs.get('unit', ''))
                field_info[fname] = {'components': comps, 'unit': unit, 'shape': ds.shape}
            result.append(dict(
                index=i, hdf5_name=key, label=label,
                n_timesteps=len(times), is_time_dependent=is_td,
                fields=fields, field_info=field_info, times=times))
        self._study_cache = result
        return result

    def _resolve_study(self, study: Union[int, str, None] = None) -> dict:
        studies = self.studies()
        if not studies:
            raise ValueError('No studies in file.')
        if study is None:
            return studies[0]
        if isinstance(study, int):
            idx = study if study >= 0 else len(studies) + study
            if 0 <= idx < len(studies):
                return studies[idx]
            raise IndexError(f'Study index {study} out of range.')
        for s in studies:
            if study in s['hdf5_name'] or study in s['label']:
                return s
        raise ValueError(f'Study "{study}" not found.')

    def _read_component_raw(self, component, study=None):
        self._ensure_open()
        field_name, comp_name, comp_idx = resolve_component(component)
        sinfo = self._resolve_study(study)
        sg = self._hf[f'Analysis/{sinfo["hdf5_name"]}']
        times = np.array(sg['Times'], dtype=np.float64)
        if field_name not in sg:
            avail = [k for k in sg.keys() if k != 'Times']
            raise KeyError(f'Field "{field_name}" (for "{component}") not in study "{sinfo["label"]}". Available: {avail}')
        ds = sg[field_name]
        unit = str(ds.attrs.get('unit', ''))
        data = np.array(ds[:, comp_idx, :], dtype=np.float64)
        return data, times, unit, field_name, comp_name

    def _read_component_nodes(self, component, pos_indices, study=None):
        """Load the full time history for a small set of nodes only.

        Unlike _read_component_raw, this never loads the full (N_nodes, T)
        matrix — it reads only the requested rows, making it safe for large
        files when only a handful of nodes are needed (e.g. for IDW probing).
        """
        self._ensure_open()
        field_name, comp_name, comp_idx = resolve_component(component)
        sinfo = self._resolve_study(study)
        sg = self._hf[f'Analysis/{sinfo["hdf5_name"]}']
        times = np.array(sg['Times'], dtype=np.float64)
        if field_name not in sg:
            avail = [k for k in sg.keys() if k != 'Times']
            raise KeyError(
                f'Field "{field_name}" (for "{component}") not in study '
                f'"{sinfo["label"]}". Available: {avail}'
            )
        ds = sg[field_name]
        unit = str(ds.attrs.get('unit', ''))
        # h5py requires strictly increasing indices — sort, read, then remap
        pos_indices = np.asarray(pos_indices, dtype=np.intp)
        unique_pos, inverse = np.unique(pos_indices, return_inverse=True)
        data = np.array(ds[unique_pos, comp_idx, :], dtype=np.float64)  # (k_unique, T)
        data = data[inverse]                                              # (k, T)
        return data, times, unit, field_name, comp_name

    def _read_component_at_time(self, component, time, study=None):
        """Load nodal field values at a single time — reads at most 2 HDF5 timestep slices.

        With node-major chunking (N, 1, T_chunk), reading one timestep slice costs
        1 chunk read (~30 MB compressed) vs loading the full time series which costs
        T/T_chunk chunk reads (~630 MB for T=1001, T_chunk=50).  Use this for any
        operation that only needs data at one specific time (probe, line extraction).
        """
        self._ensure_open()
        field_name, comp_name, comp_idx = resolve_component(component)
        sinfo = self._resolve_study(study)
        sg = self._hf[f'Analysis/{sinfo["hdf5_name"]}']
        times = np.array(sg['Times'], dtype=np.float64)
        if field_name not in sg:
            avail = [k for k in sg.keys() if k != 'Times']
            raise KeyError(
                f'Field "{field_name}" (for "{component}") not in study '
                f'"{sinfo["label"]}". Available: {avail}'
            )
        ds = sg[field_name]
        unit = str(ds.attrs.get('unit', ''))

        tol = 1e-12 * max(1.0, abs(time))
        idx = int(np.argmin(np.abs(times - time)))

        if np.abs(times[idx] - time) < tol:
            vals = np.array(ds[:, comp_idx, idx], dtype=np.float64)
            method = 'exact'
        elif time <= times[0]:
            vals = np.array(ds[:, comp_idx, 0], dtype=np.float64)
            method = f'clamped to t_min={times[0]:.6g}'
        elif time >= times[-1]:
            vals = np.array(ds[:, comp_idx, -1], dtype=np.float64)
            method = f'clamped to t_max={times[-1]:.6g}'
        else:
            ir = int(np.searchsorted(times, time))
            il = ir - 1
            alpha = (time - times[il]) / (times[ir] - times[il])
            vals = (np.array(ds[:, comp_idx, il], dtype=np.float64) * (1.0 - alpha)
                    + np.array(ds[:, comp_idx, ir], dtype=np.float64) * alpha)
            method = f'interpolated between t={times[il]:.6g} and t={times[ir]:.6g}'

        return vals, times, unit, field_name, comp_name, method

    def get_nodal_field(self, component, time, study=None):
        vals, _, unit, _, _, method = self._read_component_at_time(component, time, study)
        return vals, unit, method

    def get_times(self, study=None):
        return self._resolve_study(study)['times'].copy()

    def extract_along_line(self, component, time, x_expr, y_expr, z_expr,
                           n_points=200, study=None, k=8, idw_power=2.0):
        # _read_component_at_time reads at most 2 timestep slices instead of the
        # full (N, T) matrix — much cheaper on large files with node-major chunking.
        node_values, _, unit, field_name, comp_name, time_method = \
            self._read_component_at_time(component, time, study)
        sinfo = self._resolve_study(study)
        line_coords, arc_length, s_values = generate_line_points(x_expr, y_expr, z_expr, n_points)
        values = interpolate_spatial_idw(self._get_kdtree(), node_values, line_coords, k=k, power=idw_power)
        return dict(arc_length=arc_length, coords=line_coords, values=values,
                    s_param=s_values, component=comp_name, field=field_name,
                    unit=unit, time=time, time_method=time_method,
                    study=sinfo['label'], expressions={'x': x_expr, 'y': y_expr, 'z': z_expr})

    def probe_point(self, component, time, point, study=None, k=8, idw_power=2.0):
        pt = np.asarray(point, dtype=np.float64).reshape(1, 3)
        # Load 1-2 timestep slices (all nodes), then do IDW — far fewer chunk reads
        # than loading k nodes × full time series with node-major HDF5 chunking.
        node_values, _, unit, field_name, comp_name, time_method = \
            self._read_component_at_time(component, time, study)
        tree = self._get_kdtree()
        dist, idx = tree.query(pt.squeeze())
        val = interpolate_spatial_idw(tree, node_values, pt, k=k, power=idw_power)
        return dict(value=float(val[0]), unit=unit, component=comp_name,
                    field=field_name, time=time, time_method=time_method,
                    nearest_node_idx=int(idx), nearest_distance=float(dist),
                    nearest_coords=self.nodes()[idx].copy())

    def extract_time_history(self, component, point, study=None, k=8, idw_power=2.0):
        pt = np.asarray(point, dtype=np.float64).reshape(1, 3)
        # Query KDTree first — then load only the k nearest nodes, not the full field.
        # For 1M+ node files this avoids allocating tens of gigabytes.
        tree = self._get_kdtree()
        dists, idxs = tree.query(pt.squeeze(), k=k)
        dists = np.atleast_1d(dists)
        idxs  = np.atleast_1d(idxs)

        data_k, times, unit, field_name, comp_name = self._read_component_nodes(
            component, idxs, study)
        # data_k: (k, T) — apply IDW weights across all timesteps at once

        nonzero = dists[dists > 0]
        cap = float(nonzero.min()) * 1e-6 if len(nonzero) > 0 else 1e-30
        w = 1.0 / (np.maximum(dists, cap) ** idw_power)
        w /= w.sum()                                # (k,)
        values = data_k.T @ w                       # (T,) — vectorised, no Python loop

        return dict(times=times, values=values, unit=unit, component=comp_name,
                    field=field_name, nearest_node_idx=int(idxs[0]),
                    nearest_distance=float(dists[0]))

    def extract_components_along_line(self, components, time, x_expr, y_expr, z_expr,
                                      n_points=200, study=None, k=8, idw_power=2.0):
        line_coords, arc_length, s_values = generate_line_points(x_expr, y_expr, z_expr, n_points)
        tree = self._get_kdtree()
        sinfo = self._resolve_study(study)
        comp_data = {}
        time_methods = {}
        for comp in components:
            node_values, _, unit, field_name, comp_name, t_method = \
                self._read_component_at_time(comp, time, study)
            values = interpolate_spatial_idw(tree, node_values, line_coords, k=k, power=idw_power)
            comp_data[comp_name] = {'values': values, 'unit': unit, 'field': field_name}
            time_methods[comp_name] = t_method
        return dict(arc_length=arc_length, coords=line_coords, s_param=s_values,
                    time=time, time_methods=time_methods, study=sinfo['label'],
                    expressions={'x': x_expr, 'y': y_expr, 'z': z_expr}, data=comp_data)

    def node_ids(self) -> np.ndarray:
        """Return the 1-based node labels stored in the file (shape: (N,))."""
        self._ensure_open()
        return np.array(self._hf['Model/Nodes/Id'], dtype=np.int32)

    def _build_id_index(self) -> np.ndarray:
        """Return a lookup table: lut[node_label] = 0-based position index."""
        ids = self.node_ids()                          # 1-based labels, possibly non-sequential
        max_id = int(ids.max())
        lut = np.full(max_id + 1, -1, dtype=np.intp)  # lut[label] = position_index
        lut[ids] = np.arange(len(ids), dtype=np.intp)
        return lut

    def extract_node_time_history(
        self,
        nodes: Union[int, List[int]],
        components: Union[str, List[str]],
        study=None,
        index_base: int = 1,
    ) -> dict:
        """
        Extract field time histories for one or more mesh nodes.

        Parameters
        ----------
        nodes : int or list of int
            Node number(s). By default 1-based (matching the Id stored in the file).
            Pass ``index_base=0`` to use 0-based position indices directly.
        components : str or list of str
            One or more component names, e.g. ``'ux'`` or ``['vx', 'vy', 'pressure']``.
        study : int, str, or None
            Study selector (index, label substring, or None for first study).
        index_base : int
            Base for the ``nodes`` argument: 1 → 1-based labels, 0 → 0-based indices.

        Returns
        -------
        dict with keys:
            times         – (T,) float64 array of timestep values
            node_ids      – (N,) int32 array of 1-based node labels
            node_indices  – (N,) int array of 0-based position indices
            coords        – (N, 3) float64 array of node coordinates
            data          – dict mapping component name → (N, T) float64 array
            units         – dict mapping component name → unit string
            study         – study label string
        """
        self._ensure_open()

        # Normalise inputs
        if isinstance(nodes, (int, np.integer)):
            nodes = [int(nodes)]
        nodes = [int(n) for n in nodes]

        if isinstance(components, str):
            components = [components]

        # Resolve node numbers → 0-based position indices
        if index_base == 0:
            pos_indices = np.asarray(nodes, dtype=np.intp)
            n_total = self.n_nodes()
            out_of_range = [n for n in pos_indices if n < 0 or n >= n_total]
            if out_of_range:
                raise IndexError(
                    f'Node position indices {out_of_range} are out of range '
                    f'(0 .. {n_total - 1}).'
                )
            ids_1based = np.array(self.node_ids()[pos_indices], dtype=np.int32)
        else:
            lut = self._build_id_index()
            bad = [n for n in nodes if n < 1 or n >= len(lut) or lut[n] < 0]
            if bad:
                raise ValueError(
                    f'Node label(s) {bad} not found in the file. '
                    f'Node labels range from 1 to {len(lut) - 1}.'
                )
            pos_indices = np.array([lut[n] for n in nodes], dtype=np.intp)
            ids_1based = np.array(nodes, dtype=np.int32)

        sinfo = self._resolve_study(study)
        sg = self._hf[f'Analysis/{sinfo["hdf5_name"]}']
        times = np.array(sg['Times'], dtype=np.float64)
        coords = self.nodes()[pos_indices]

        data: Dict[str, np.ndarray] = {}
        units: Dict[str, str] = {}
        for comp in components:
            field_name, comp_name, comp_idx = resolve_component(comp)
            if field_name not in sg:
                avail = [k for k in sg.keys() if k != 'Times']
                raise KeyError(
                    f'Field "{field_name}" (for "{comp}") not in study '
                    f'"{sinfo["label"]}". Available: {avail}'
                )
            ds = sg[field_name]
            # h5py requires fancy indices to be strictly increasing;
            # read unique sorted positions then remap to preserve requested order
            # (and handle duplicates correctly).
            unique_pos, inverse = np.unique(pos_indices, return_inverse=True)
            vals_unique = np.array(ds[unique_pos, comp_idx, :], dtype=np.float64)
            vals = vals_unique[inverse]      # shape (N_requested_nodes, T)
            data[comp_name] = vals
            units[comp_name] = str(ds.attrs.get('unit', ''))

        return dict(
            times=times,
            node_ids=ids_1based,
            node_indices=pos_indices,
            coords=coords,
            data=data,
            units=units,
            study=sinfo['label'],
        )

    def summary(self):
        self._ensure_open()
        c = self.nodes()
        bmin, bmax = c.min(axis=0), c.max(axis=0)
        lines = [f'File    : {self.path.name}', f'Size    : {self.path.stat().st_size / 1_048_576:.1f} MB',
                 '', 'Mesh:', f'  Nodes       : {len(c):,}',
                 f'  BBox min    : [{bmin[0]:.6g}, {bmin[1]:.6g}, {bmin[2]:.6g}]',
                 f'  BBox max    : [{bmax[0]:.6g}, {bmax[1]:.6g}, {bmax[2]:.6g}]']
        if 'Model/Elements/Type' in self._hf:
            et = np.array(self._hf['Model/Elements/Type'])
            utypes = sorted(set(t.decode() if isinstance(t, bytes) else str(t) for t in et))
            lines.append(f'  Elements    : {len(et):,}  ({", ".join(utypes)})')
        dl = self.domain_legend()
        if dl:
            lines.append(f'  Domains     : {len(dl)}')
            for did, dn in sorted(dl.items()):
                lines.append(f'    {did:3d} : {dn}')
        pg = self.physical_groups()
        if pg:
            lines.append(f'  Phys groups : {len(pg)}')
        studies = self.studies()
        lines += ['', f'Studies: {len(studies)}']
        for s in studies:
            kind = 'time-dep' if s['is_time_dependent'] else 'stationary'
            lines.append(f'  [{s["index"]}] "{s["label"]}"  ({kind}, T={s["n_timesteps"]})')
            if s['is_time_dependent']:
                lines.append(f'       t : [{s["times"][0]:.6g} .. {s["times"][-1]:.6g}] s')
            for fname, fi in s['field_info'].items():
                cstr = ', '.join(fi['components'])
                lines.append(f'       {fname:16s}  [{cstr}]  unit={fi["unit"]}  shape={fi["shape"]}')
        lines += ['', 'Available components:']
        for field, comps in available_components().items():
            lines.append(f'  {field:16s}: {", ".join(comps)}')
        return '\n'.join(lines)
