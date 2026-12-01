"""Offline FBX 7700 -> ultra-light indexed .lvmesh baker for LaneVision 3D view.

Run from repo root:
    uv run --python 3.12 --with fast-simplification --with numpy scripts/bake_vehicle_meshes.py
"""

from __future__ import annotations

import io
import math
import pathlib
import struct
import zipfile
import zlib
from collections import defaultdict

import fast_simplification
import numpy as np

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "pc" / "lanevision" / "web" / "assets"

BUCKET_TARGETS: dict[int, int] = {
    0: 5500,  # Body Paint
    5: 2600,  # Dark Exterior Trim / Grille / Cladding
    3: 1400,  # Tires / Dark Spokes
    6: 1200,  # Metallic Silver Alloy Rims
    1: 1400,  # Tinted Glass
    2: 800,   # Emissive Red Taillights
    4: 800,   # Emissive White Headlights
}


def parse_fbx(data: bytes) -> list[tuple]:
    ver = struct.unpack("<I", data[23:27])[0]
    is64 = ver >= 7500
    pos = 27

    def read_prop():
        nonlocal pos
        t = chr(data[pos])
        pos += 1
        if t == "Y":
            v = struct.unpack("<h", data[pos : pos + 2])[0]
            pos += 2
            return v
        if t == "C":
            v = data[pos] != 0
            pos += 1
            return v
        if t == "I":
            v = struct.unpack("<i", data[pos : pos + 4])[0]
            pos += 4
            return v
        if t == "F":
            v = struct.unpack("<f", data[pos : pos + 4])[0]
            pos += 4
            return v
        if t == "D":
            v = struct.unpack("<d", data[pos : pos + 8])[0]
            pos += 8
            return v
        if t == "L":
            v = struct.unpack("<q", data[pos : pos + 8])[0]
            pos += 8
            return v
        if t in ("S", "R"):
            ln = struct.unpack("<I", data[pos : pos + 4])[0]
            pos += 4
            raw = data[pos : pos + ln]
            pos += ln
            return raw.decode("utf-8", "replace") if t == "S" else raw
        if t in ("f", "d", "l", "i", "b"):
            _, enc, cl = struct.unpack("<III", data[pos : pos + 12])
            pos += 12
            raw = data[pos : pos + cl]
            pos += cl
            if enc == 1:
                raw = zlib.decompress(raw)
            dt = {"f": np.float32, "d": np.float64, "l": np.int64, "i": np.int32, "b": np.uint8}[t]
            return np.frombuffer(raw, dtype=dt)
        raise ValueError(f"Unknown FBX property type {t!r} at {pos}")

    def read_node():
        nonlocal pos
        if is64:
            eo, np_, _, nl = struct.unpack("<QQQB", data[pos : pos + 25])
            pos += 25
            ns = 25
        else:
            eo, np_, _, nl = struct.unpack("<IIIB", data[pos : pos + 13])
            pos += 13
            ns = 13
        if eo == 0:
            return None
        nm = data[pos : pos + nl].decode("utf-8", "replace")
        pos += nl
        pr = [read_prop() for _ in range(np_)]
        ch = []
        while pos < eo:
            if pos + ns == eo and data[pos:eo] == b"\x00" * ns:
                pos = eo
                break
            c = read_node()
            if c is None:
                break
            ch.append(c)
        pos = eo
        return (nm, pr, ch)

    out = []
    while pos < len(data) - 25:
        n = read_node()
        if n is None:
            break
        out.append(n)
    return out


def get_props70(ch: list[tuple]) -> dict[str, list]:
    res: dict[str, list] = {}
    for n, _, c in ch:
        if n == "Properties70":
            for _, pp, _ in c:
                if len(pp) >= 5:
                    res[pp[0]] = pp[4:]
    return res


def euler_xyz_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx, ry, rz))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return mz @ my @ mx


def node_mat(props: dict[str, list]) -> np.ndarray:
    t = np.array(props.get("Lcl Translation", [0, 0, 0])[:3], dtype=np.float64)
    r = props.get("Lcl Rotation", [0, 0, 0])[:3]
    pr = props.get("PreRotation", [0, 0, 0])[:3]
    s = np.array(props.get("Lcl Scaling", [1, 1, 1])[:3], dtype=np.float64)
    rot = euler_xyz_mat(*pr) @ euler_xyz_mat(*r)
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot * s[None, :]
    m[:3, 3] = t
    return m


def classify_elantra_material(mat_name: str, tri_center_z: float, wheel_r: float | None) -> int | None:
    ml = mat_name.lower()
    if any(k in ml for k in ("interior", "engine", "calliper", "seatbelt", "windowinside")):
        return None
    if "paint_material" in ml:
        return 0
    if "window_material" in ml:
        return 1
    if "red_glass" in ml:
        return 2
    if "lighta_material" in ml:
        if tri_center_z > 0.8:
            return 4
        if tri_center_z < -0.8:
            return 2
        return 5
    if "wheel" in ml:
        if wheel_r is not None and wheel_r < 0.23:
            return 6
        return 3
    if any(k in ml for k in ("coloured", "grille", "base_material", "carbon", "textured", "badge", "manufacturerplate")):
        return 5
    return None


def classify_tucson_material(mat_name: str, tri_center_z: float) -> int | None:
    ml = mat_name.lower()
    if any(
        k in ml
        for k in (
            "mi_cabin",
            "mi_engine",
            "stitch",
            "mi_suspension",
            "mi_changea_brake",
            "interior_color",
            "mi_dashboard",
            "seats",
            "phong3",
        )
    ):
        return None
    if "mi_1402060001_008" in ml:
        return 0
    if any(k in ml for k in ("mi_glass1", "mi_glass_012", "mi_mirror")):
        return 1
    if "red_glass" in ml:
        return 2
    if any(k in ml for k in ("mi_light1", "mi_glass_light1", "oraange_glass")):
        if tri_center_z > 1.0:
            return 4
        if tri_center_z < -1.0:
            return 2
        return 1
    if "dummy_material_1" in ml or "rim_c1" in ml:
        return 3
    if "rim_c2" in ml:
        return 6
    if "mi_exhaust1" in ml:
        return 5
    return None


def extract_fbx_buckets(outer_zip: str, inner_zip: str, fbx_name: str, kind: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    with zipfile.ZipFile(ROOT_DIR / outer_zip) as z1:
        with zipfile.ZipFile(io.BytesIO(z1.read(inner_zip))) as z2:
            raw = z2.read(fbx_name)

    nodes = parse_fbx(raw)
    objs = next(c for n, _, c in nodes if n == "Objects")
    conns = next(c for n, _, c in nodes if n == "Connections")

    geos: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    mods: dict[int, tuple[str, np.ndarray]] = {}
    mats: dict[int, str] = {}

    for n, p, ch in objs:
        if n == "Geometry" and len(p) >= 3 and p[2] == "Mesh":
            v = next((pp[0] for nn, pp, _ in ch if nn == "Vertices"), None)
            idx = next((pp[0] for nn, pp, _ in ch if nn == "PolygonVertexIndex"), None)
            lm = None
            for nn, pp, cc in ch:
                if nn == "LayerElementMaterial":
                    lm = next((ppp[0] for nnn, ppp, _ in cc if nnn == "Materials"), None)
            if v is not None and idx is not None:
                geos[p[0]] = (v.reshape(-1, 3).astype(np.float64), idx.astype(np.int64), lm)
        elif n == "Model":
            mods[p[0]] = (p[1].split("\x00")[0], node_mat(get_props70(ch)))
        elif n == "Material":
            mats[p[0]] = p[1].split("\x00")[0]

    parent_of: dict[int, int] = {}
    geo_to_mod: dict[int, list[int]] = defaultdict(list)
    mod_mats: dict[int, list[int]] = defaultdict(list)

    for n, p, _ in conns:
        if n == "C" and p[0] == "OO":
            cid, pid = p[1], p[2]
            if cid in geos and pid in mods:
                geo_to_mod[cid].append(pid)
            elif cid in mats and pid in mods:
                mod_mats[pid].append(cid)
            elif cid in mods and pid in mods:
                parent_of[cid] = pid

    def world_mat(mid: int) -> np.ndarray:
        m = mods[mid][1]
        cur = mid
        while cur in parent_of:
            cur = parent_of[cur]
            m = mods[cur][1] @ m
        return m

    bucket_verts: dict[int, list[np.ndarray]] = defaultdict(list)
    bucket_tris: dict[int, list[np.ndarray]] = defaultdict(list)
    bucket_voff: dict[int, int] = defaultdict(int)

    for gid, (verts, pvi, lm) in geos.items():
        if len(verts) == 0 or len(pvi) == 0:
            continue

        # Split polygon vertex index list into polygons (fan-triangulated)
        end_positions = np.where(pvi < 0)[0]
        polys_tris: list[tuple[int, int, int, int]] = []
        start = 0
        for p_idx, end in enumerate(end_positions):
            poly = pvi[start : end + 1].copy()
            poly[-1] = ~poly[-1]
            start = end + 1
            if len(poly) >= 3:
                v0 = int(poly[0])
                for k in range(1, len(poly) - 1):
                    polys_tris.append((p_idx, v0, int(poly[k]), int(poly[k + 1])))
        if not polys_tris:
            continue

        tri_arr = np.array(polys_tris, dtype=np.int64)
        p_indices = tri_arr[:, 0]
        tris_raw = tri_arr[:, 1:]

        for mid in geo_to_mod.get(gid, []):
            wmat = world_mat(mid)
            flip_winding = np.linalg.det(wmat[:3, :3]) < 0.0
            vw = (verts @ wmat[:3, :3].T) + wmat[:3, 3]

            tris_inst = tris_raw[:, [0, 2, 1]] if flip_winding else tris_raw
            mlist = mod_mats.get(mid, [])
            if not mlist:
                continue

            if lm is not None and len(lm) == len(end_positions):
                mat_per_tri = lm[p_indices]
            else:
                mat_per_tri = np.zeros(len(tris_inst), dtype=np.int64)

            is_wheel_node = any("wheel" in mats[m].lower() for m in mlist if m in mats)
            if is_wheel_node:
                w_cy = 0.5 * (vw[:, 1].min() + vw[:, 1].max())
                w_cz = 0.5 * (vw[:, 2].min() + vw[:, 2].max())
            else:
                w_cy, w_cz = 0.0, 0.0

            tri_centers = vw[tris_inst].mean(axis=1)  # (N_tris, 3)

            for mi in np.unique(mat_per_tri):
                m_idx = int(mi)
                if m_idx < 0 or m_idx >= len(mlist):
                    continue
                mname = mats[mlist[m_idx]]
                mask = mat_per_tri == m_idx
                sub_tris = tris_inst[mask]
                sub_centers = tri_centers[mask]

                for t_i in range(len(sub_tris)):
                    cz = float(sub_centers[t_i, 2])
                    if kind == "SEDAN":
                        wr = (
                            math.hypot(float(sub_centers[t_i, 1]) - w_cy, cz - w_cz)
                            if is_wheel_node
                            else None
                        )
                        b_id = classify_elantra_material(mname, cz, wr)
                    else:
                        b_id = classify_tucson_material(mname, cz)
                    if b_id is None:
                        continue
                    bucket_tris[b_id].append(sub_tris[t_i] + bucket_voff[b_id])

                # Note: append vertices only if at least one triangle was kept for any bucket?
                # Simpler: collect per-bucket sub_tris first, then compact vertices per bucket!

    # Re-do cleaner per-bucket compaction directly inside the loop:
    bucket_verts.clear()
    bucket_tris.clear()
    bucket_voff.clear()

    for gid, (verts, pvi, lm) in geos.items():
        if len(verts) == 0 or len(pvi) == 0:
            continue
        end_positions = np.where(pvi < 0)[0]
        polys_tris = []
        start = 0
        for p_idx, end in enumerate(end_positions):
            poly = pvi[start : end + 1].copy()
            poly[-1] = ~poly[-1]
            start = end + 1
            if len(poly) >= 3:
                v0 = int(poly[0])
                for k in range(1, len(poly) - 1):
                    polys_tris.append((p_idx, v0, int(poly[k]), int(poly[k + 1])))
        if not polys_tris:
            continue

        tri_arr = np.array(polys_tris, dtype=np.int64)
        p_indices = tri_arr[:, 0]
        tris_raw = tri_arr[:, 1:]

        for mid in geo_to_mod.get(gid, []):
            wmat = world_mat(mid)
            flip_winding = np.linalg.det(wmat[:3, :3]) < 0.0
            vw = (verts @ wmat[:3, :3].T) + wmat[:3, 3]
            tris_inst = tris_raw[:, [0, 2, 1]] if flip_winding else tris_raw
            mlist = mod_mats.get(mid, [])
            if not mlist:
                continue

            if lm is not None and len(lm) == len(end_positions):
                mat_per_tri = lm[p_indices]
            else:
                mat_per_tri = np.zeros(len(tris_inst), dtype=np.int64)

            is_wheel_node = any("wheel" in mats[m].lower() for m in mlist if m in mats)
            w_cy = 0.5 * (vw[:, 1].min() + vw[:, 1].max()) if is_wheel_node else 0.0
            w_cz = 0.5 * (vw[:, 2].min() + vw[:, 2].max()) if is_wheel_node else 0.0
            tri_centers = vw[tris_inst].mean(axis=1)

            local_bucket_tris: dict[int, list[np.ndarray]] = defaultdict(list)
            for mi in np.unique(mat_per_tri):
                m_idx = int(mi)
                if m_idx < 0 or m_idx >= len(mlist):
                    continue
                mname = mats[mlist[m_idx]]
                mask = mat_per_tri == m_idx
                sub_tris = tris_inst[mask]
                sub_centers = tri_centers[mask]

                # Vectorize when material doesn't depend on per-triangle centroid
                ml = mname.lower()
                if kind == "SEDAN" and "lighta_material" not in ml and "wheel" not in ml:
                    b_id = classify_elantra_material(mname, 0.0, None)
                    if b_id is not None:
                        local_bucket_tris[b_id].append(sub_tris)
                elif kind == "SUV" and not any(k in ml for k in ("mi_light1", "mi_glass_light1", "oraange_glass")):
                    b_id = classify_tucson_material(mname, 0.0)
                    if b_id is not None:
                        local_bucket_tris[b_id].append(sub_tris)
                else:
                    for t_i in range(len(sub_tris)):
                        cz = float(sub_centers[t_i, 2])
                        if kind == "SEDAN":
                            wr = math.hypot(float(sub_centers[t_i, 1]) - w_cy, cz - w_cz) if is_wheel_node else None
                            b_id = classify_elantra_material(mname, cz, wr)
                        else:
                            b_id = classify_tucson_material(mname, cz)
                        if b_id is not None:
                            local_bucket_tris[b_id].append(sub_tris[t_i : t_i + 1])

            for b_id, chunks in local_bucket_tris.items():
                t_cat = np.concatenate(chunks, axis=0)
                used, inv = np.unique(t_cat, return_inverse=True)
                v_sub = vw[used]
                t_sub = inv.reshape(-1, 3) + bucket_voff[b_id]
                bucket_verts[b_id].append(v_sub)
                bucket_tris[b_id].append(t_sub)
                bucket_voff[b_id] += len(v_sub)

    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for b_id in sorted(bucket_verts.keys()):
        v_all = np.concatenate(bucket_verts[b_id], axis=0)
        t_all = np.concatenate(bucket_tris[b_id], axis=0)
        result[b_id] = (v_all, t_all)
    return result


def weld_vertices(verts: np.ndarray, tris: np.ndarray, tol: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident vertices within tol so QEM decimation collapses split seams cleanly."""
    if len(verts) == 0 or len(tris) == 0:
        return verts, tris
    q = np.round(verts / tol).astype(np.int64)
    _, uniq_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    v_w = verts[uniq_idx]
    t_w = inv[tris]
    valid = (t_w[:, 0] != t_w[:, 1]) & (t_w[:, 1] != t_w[:, 2]) & (t_w[:, 0] != t_w[:, 2])
    return v_w, t_w[valid]


def compute_crease_normals(
    verts: np.ndarray, tris: np.ndarray, crease_deg: float = 35.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split sharp creases (> crease_deg) while keeping smooth normals on curved body panels."""
    if len(tris) == 0:
        return (
            verts.astype(np.float32),
            np.zeros_like(verts, dtype=np.float32),
            tris.astype(np.int32),
        )
    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    bad_f = fn_len[:, 0] < 1e-12
    fn_unit = np.zeros_like(fn)
    fn_unit[~bad_f] = fn[~bad_f] / fn_len[~bad_f]
    fn_unit[bad_f] = np.array([0.0, 1.0, 0.0])

    v_faces: list[list[int]] = [[] for _ in range(len(verts))]
    for fi, (a, b, c) in enumerate(tris):
        v_faces[int(a)].append(fi)
        v_faces[int(b)].append(fi)
        v_faces[int(c)].append(fi)

    cos_thresh = math.cos(math.radians(crease_deg))
    vert_map: dict[tuple[int, int, int, int], int] = {}
    new_verts: list[np.ndarray] = []
    new_norms: list[np.ndarray] = []
    new_tris = np.empty_like(tris, dtype=np.int32)

    for fi in range(len(tris)):
        n_fi = fn_unit[fi]
        for k in range(3):
            vi = int(tris[fi, k])
            acc = fn[fi].copy()
            for fj in v_faces[vi]:
                if fj != fi and float(np.dot(n_fi, fn_unit[fj])) >= cos_thresh:
                    acc += fn[fj]
            ln = float(np.linalg.norm(acc))
            n_out = (acc / ln) if ln > 1e-10 else n_fi
            key = (
                vi,
                int(round(float(n_out[0]) * 50.0)),
                int(round(float(n_out[1]) * 50.0)),
                int(round(float(n_out[2]) * 50.0)),
            )
            idx = vert_map.get(key)
            if idx is None:
                idx = len(new_verts)
                vert_map[key] = idx
                new_verts.append(verts[vi])
                new_norms.append(n_out)
            new_tris[fi, k] = idx

    return (
        np.asarray(new_verts, dtype=np.float32),
        np.asarray(new_norms, dtype=np.float32),
        new_tris,
    )


def bake_model(outer_zip: str, inner_zip: str, fbx_name: str, kind: str, out_path: pathlib.Path) -> None:
    buckets = extract_fbx_buckets(outer_zip, inner_zip, fbx_name, kind)

    all_v = np.concatenate([v for v, _ in buckets.values()], axis=0)
    mn = all_v.min(axis=0)
    mx = all_v.max(axis=0)
    cx = 0.5 * (mn[0] + mx[0])
    cz = 0.5 * (mn[2] + mx[2])
    min_y = mn[1]

    final_v_chunks: list[np.ndarray] = []
    final_i_chunks: list[np.ndarray] = []
    v_offset = 0

    print(f"\n=== Baking {kind} ({fbx_name}) ===")
    for b_id in sorted(buckets.keys()):
        v_raw, t_raw = buckets[b_id]
        # Normalize to scene3d.js convention: Forward = -Z_gl, Rear = +Z_gl, Ground = Y=0
        v_norm = np.empty_like(v_raw, dtype=np.float32)
        v_norm[:, 0] = -(v_raw[:, 0] - cx)
        v_norm[:, 1] = v_raw[:, 1] - min_y
        v_norm[:, 2] = -(v_raw[:, 2] - cz)

        target_tris = BUCKET_TARGETS.get(b_id, 1000)
        if len(t_raw) > target_tris:
            v_dec, t_dec = fast_simplification.simplify(
                v_norm.astype(np.float32),
                t_raw.astype(np.int32),
                target_count=target_tris,
                agg=6 if b_id in (0, 1, 2, 4, 6) else 7,
            )
            if b_id == 5 and len(t_dec) > 4500:
                v_dec, t_dec = fast_simplification.simplify(
                    v_dec.astype(np.float32),
                    t_dec.astype(np.int32),
                    target_count=3200,
                    agg=8,
                )
        else:
            v_dec, t_dec = v_norm.astype(np.float32), t_raw.astype(np.int32)

        # Remove any degenerate triangles introduced by decimation
        t_dec = t_dec[(t_dec[:, 0] != t_dec[:, 1]) & (t_dec[:, 1] != t_dec[:, 2]) & (t_dec[:, 0] != t_dec[:, 2])]
        v_dec, normals, t_dec = compute_crease_normals(v_dec, t_dec, crease_deg=35.0)
        mat_col = np.full((len(v_dec), 1), float(b_id), dtype=np.float32)
        v_packed = np.hstack([v_dec.astype(np.float32), normals, mat_col])

        final_v_chunks.append(v_packed)
        final_i_chunks.append((t_dec + v_offset).astype(np.uint16))
        print(
            f"  matId={b_id}: {len(t_raw):6d} -> {len(t_dec):5d} tris | "
            f"verts={len(v_dec):5d} | z_gl=[{v_dec[:,2].min():+.2f}, {v_dec[:,2].max():+.2f}]"
        )
        v_offset += len(v_dec)

    verts_out = np.ascontiguousarray(np.concatenate(final_v_chunks, axis=0), dtype="<f4")
    idx_out = np.ascontiguousarray(np.concatenate(final_i_chunks, axis=0).reshape(-1), dtype="<u2")
    assert len(verts_out) < 65535, f"Vertex count {len(verts_out)} exceeds uint16 limit"
    assert not np.isnan(verts_out).any(), "NaN found in vertices/normals"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIII", b"LVM1", len(verts_out), len(idx_out), 0)
    out_path.write_bytes(header + verts_out.tobytes() + idx_out.tobytes())

    pos = verts_out[:, :3]
    print(
        f"  Wrote {out_path.relative_to(ROOT_DIR)}: {out_path.stat().st_size / 1024:.1f} KB | "
        f"verts={len(verts_out)}, tris={len(idx_out)//3} | "
        f"BBox min={np.round(pos.min(axis=0), 2)} max={np.round(pos.max(axis=0), 2)}"
    )


def main() -> None:
    bake_model(
        "2024-hyundai-elantra-n (1).zip",
        "source/FINAL_MODEL_2.zip",
        "FINAL_MODEL_2.fbx",
        "SEDAN",
        OUT_DIR / "sedan_elantra_n.lvmesh",
    )
    bake_model(
        "2025-hyundai-tucson-plug-in-hybrid.zip",
        "source/FIANL_MODEL_25H.zip",
        "FIANL_MODEL_25H.fbx",
        "SUV",
        OUT_DIR / "suv_tucson.lvmesh",
    )


if __name__ == "__main__":
    main()
