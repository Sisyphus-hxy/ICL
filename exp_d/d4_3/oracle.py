"""D4.3 Offline Physical Oracle Extraction & 4x4 Grid Correspondence Construction.

Strictly OFFLINE diagnostic / upper-bound tool ONLY:
  - NEVER used in formal model training (`d43_dino`) or downstream inference.
  - Reconstructs exact MuJoCo state from raw LIBERO HDF5 (`model_file`, `states`, `bddl`).
  - Uses empirically verified `lag=+1` state-to-obs alignment (`q7_err == 0.00e+00`, RGB MAE ~1-2/255).
  - Resolves Source Object and Goal Container/Region 3D poses from BDDL goals + MuJoCo XML
    (including automatic execution-order & active-subgoal resolution for 2-step Goal Chain tasks).
  - Projects 3D anchor & object poses through exact MuJoCo camera extrinsics/intrinsics into
    upright OpenCV pixel coordinates matching `dinov2/extract_liberogen.py` (`opengl` vertical flip)
    and the 4x4 pooled patch grid (`cell = row * 4 + col` in `0..15`).
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import mujoco
import numpy as np
import robosuite

from exp_d.d4_3 import REPO_ROOT

RS_ASSETS_DIR = Path(robosuite.__file__).resolve().parent / "models" / "assets"
LIBERO_ASSETS_DIR = REPO_ROOT / "bpp" / "src" / "deps" / "LIBERO" / "libero" / "libero" / "assets"
LIBERO_BDDL_DIR = REPO_ROOT / "bpp" / "src" / "deps" / "LIBERO" / "libero" / "libero" / "bddl_files"

CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")
IMG_H = 128
IMG_W = 128
GRID_SIZE = 4
NUM_CELLS = GRID_SIZE * GRID_SIZE  # 16


def fix_xml_asset_paths(xml_str: str) -> str:
    """Rewrite hardcoded robosuite/libero mesh & texture paths to local workspace paths."""
    tree = ET.fromstring(xml_str)
    for elem in tree.iter():
        fp = elem.attrib.get("file")
        if not fp or Path(fp).is_file():
            continue
        for marker, base in (
            ("robosuite/models/assets/", RS_ASSETS_DIR),
            ("libero/libero/assets/", LIBERO_ASSETS_DIR),
            ("libero/assets/", LIBERO_ASSETS_DIR),
            ("chiliocosm/assets/", LIBERO_ASSETS_DIR),
            ("assets/", LIBERO_ASSETS_DIR),
        ):
            if marker in fp:
                cand = base / fp.split(marker, 1)[1]
                if cand.is_file():
                    elem.attrib["file"] = str(cand)
                    break
    return ET.tostring(tree, encoding="unicode")


def load_bddl_text(h5_file: h5py.File) -> str:
    """Load BDDL text from HDF5 `bddl_file_content` attr or local `libero/bddl_files/`."""
    da = h5_file["data"].attrs
    if "bddl_file_content" in da and str(da["bddl_file_content"]).strip():
        return str(da["bddl_file_content"])
    bn = str(da.get("bddl_file_name", ""))
    if "bddl_files/" in bn:
        rel = bn.split("bddl_files/", 1)[1]
        cand = LIBERO_BDDL_DIR / rel
        if cand.is_file():
            return cand.read_text()
    raise FileNotFoundError(f"Cannot resolve BDDL for HDF5 {h5_file.filename} (bddl_file_name={bn!r})")


def parse_bddl_regions(bddl_text: str) -> Dict[str, Tuple[str, Optional[Tuple[float, float, float, float]]]]:
    """Parse `(:regions ...)` -> `{f'{target}_{region}': (target, (x0, y0, x1, y1) or None)}`."""
    idx = bddl_text.find("(:regions")
    if idx < 0:
        return {}
    # Extract balanced (:regions ...)
    depth = 0
    end = idx
    for k in range(idx, len(bddl_text)):
        ch = bddl_text[k]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end = k + 1
                break
    reg_block = bddl_text[idx:end]
    out: Dict[str, Tuple[str, Optional[Tuple[float, float, float, float]]]] = {}

    # Parse each top-level region block inside (:regions ...)
    pos = len("(:regions")
    while pos < len(reg_block):
        start = reg_block.find("(", pos)
        if start < 0:
            break
        d = 0
        stop = start
        for k in range(start, len(reg_block)):
            if reg_block[k] == "(":
                d += 1
            elif reg_block[k] == ")":
                d -= 1
                if d == 0:
                    stop = k + 1
                    break
        sub = reg_block[start:stop]
        pos = stop
        m_name = re.match(r"\(\s*([a-zA-Z0-9_]+)", sub)
        m_tgt = re.search(r"\(:target\s+([a-zA-Z0-9_]+)\s*\)", sub)
        if not (m_name and m_tgt):
            continue
        rname = m_name.group(1)
        tgt = m_tgt.group(1)
        m_rng = re.search(
            r"\(:ranges\s*\(\s*\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)",
            sub,
            re.S,
        )
        rng = tuple(float(m_rng.group(i)) for i in range(1, 5)) if m_rng else None
        out[f"{tgt}_{rname}"] = (tgt, rng)
    return out


def parse_bddl_goals(bddl_text: str) -> List[Tuple[str, List[str]]]:
    """Parse `(:goal ...)` -> list of `(predicate, [arg0, ...])`."""
    idx = bddl_text.find("(:goal")
    if idx < 0:
        return []
    depth = 0
    end = idx
    for k in range(idx, len(bddl_text)):
        ch = bddl_text[k]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end = k + 1
                break
    goal_str = bddl_text[idx:end]
    preds = re.findall(r"\(\s*(On|In|Open|Close|Turnon|Turnoff)\s+([^()]+?)\s*\)", goal_str)
    return [(p, args.split()) for p, args in preds]


def canonical_object_category(name: str) -> str:
    """Normalize body/entity name to canonical physical object category (ignoring instance index)."""
    s = name.lower()
    if "akita_black_bowl" in s or "bowl" in s:
        return "black_bowl"
    if "plate" in s:
        return "plate"
    if "ramekin" in s:
        return "ramekin"
    if "cookie" in s:
        return "cookies"
    if "cream_cheese" in s:
        return "cream_cheese"
    if "wine_bottle" in s:
        return "wine_bottle"
    if "wine_rack" in s:
        return "wine_rack"
    if "cabinet" in s or "drawer" in s:
        return "wooden_cabinet"
    if "stove" in s:
        return "flat_stove"
    if "main_table" in s or "table" in s:
        return "table_region"
    s = re.sub(r"_main$", "", s)
    s = re.sub(r"_\d+$", "", s)
    return s


def project_3d_to_2d(
    p_world: np.ndarray,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    img_h: int = IMG_H,
    img_w: int = IMG_W,
) -> Tuple[float, float, float, bool]:
    """Project 3D world point to upright OpenCV pixel `(u, v)` matching `extract_liberogen.py`.

    MuJoCo camera convention: `+X` right, `+Y` up, `-Z` forward.
    Upright OpenCV image convention: `u in [0, W)` left->right, `v in [0, H)` top->bottom.
    """
    p_cam = cam_mat.T @ (p_world - cam_pos)
    z = float(-p_cam[2])
    if z <= 1e-4:
        return -1.0, -1.0, z, False
    f = 0.5 * float(img_h) / math.tan(math.radians(float(fovy_deg)) * 0.5)
    u = (float(img_w) * 0.5) + f * (float(p_cam[0]) / z)
    v = (float(img_h) * 0.5) - f * (float(p_cam[1]) / z)
    in_bounds = (0.0 <= u < float(img_w)) and (0.0 <= v < float(img_h))
    return u, v, z, in_bounds


def uv_to_cell(u: float, v: float, img_h: int = IMG_H, img_w: int = IMG_W, grid: int = GRID_SIZE) -> int:
    """Convert upright pixel `(u, v)` to 4x4 cell index `row * 4 + col` (`0..15`)."""
    col = min(max(int(u * grid / img_w), 0), grid - 1)
    row = min(max(int(v * grid / img_h), 0), grid - 1)
    return row * grid + col


def uv_to_soft_grid(
    u: float,
    v: float,
    in_bounds: bool,
    *,
    img_h: int = IMG_H,
    img_w: int = IMG_W,
    grid: int = GRID_SIZE,
    sigma_cells: float = 0.55,
) -> np.ndarray:
    """Convert upright pixel `(u, v)` to a soft 4x4 probability distribution `(16,)`."""
    if not in_bounds:
        return np.zeros((grid * grid,), dtype=np.float32)
    gx = u * grid / float(img_w) - 0.5  # cell centers at 0, 1, 2, 3
    gy = v * grid / float(img_h) - 0.5
    ys, xs = np.mgrid[0:grid, 0:grid]
    d2 = (xs - gx) ** 2 + (ys - gy) ** 2
    w = np.exp(-0.5 * d2 / max(sigma_cells ** 2, 1e-4)).reshape(-1).astype(np.float32)
    s = float(w.sum())
    return (w / s) if s > 1e-8 else np.zeros((grid * grid,), dtype=np.float32)


@dataclass
class AnchorSpec:
    predicate: str
    src_name: str
    goal_name: str


class LiberoEpisodeOracle:
    """Exact MuJoCo + BDDL Oracle for a single LIBERO episode (OFFLINE diagnostics only)."""

    def __init__(self, h5_path: str | Path, demo_key: str):
        self.h5_path = Path(h5_path)
        self.demo_key = str(demo_key)
        with h5py.File(self.h5_path, "r") as f:
            self.bddl_text = load_bddl_text(f)
            g = f["data"][self.demo_key]
            xml_raw = g.attrs["model_file"]
            self.states = np.asarray(g["states"][:], dtype=np.float64)
            self.ee_pos_obs = np.asarray(g["obs/ee_pos"][:], dtype=np.float64)
            self.q7_obs = np.asarray(g["obs/joint_states"][:], dtype=np.float64)
        self.T = int(self.states.shape[0])
        self.xml_fixed = fix_xml_asset_paths(xml_raw)
        self.model = mujoco.MjModel.from_xml_string(self.xml_fixed)
        self.data = mujoco.MjData(self.model)

        self.regions = parse_bddl_regions(self.bddl_text)
        self.goals = parse_bddl_goals(self.bddl_text)
        assert len(self.goals) >= 1, f"No goals parsed for {self.h5_path}"

        # Cache table top z from XML/model
        self.table_top_z = self._find_table_top_z()
        self.cam_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
            for cname in CAMERA_NAMES
        ]
        self.cam_fovys = [float(self.model.cam_fovy[cid]) for cid in self.cam_ids]
        self.grip_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"
        )

        # Precompute descendant visual geom indices for each _main object body
        self.scene_bodies: List[Tuple[int, str, str, List[int]]] = []
        for bid in range(1, self.model.nbody):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname.endswith("_main") and not bname.startswith(("robot", "gripper", "mount")):
                desc = self._descendant_bodies(bid)
                vis_geoms = [
                    gid for gid in range(self.model.ngeom)
                    if self.model.geom_bodyid[gid] in desc and self.model.geom_group[gid] == 1
                ]
                self.scene_bodies.append((bid, bname, canonical_object_category(bname), vis_geoms))

        # Parse anchor specs and resolve execution order / switch frame for 2-step Chain tasks
        self.anchor_specs: List[AnchorSpec] = [self._goal_to_anchor_spec(p, args) for p, args in self.goals]
        self.ordered_specs, self.switch_frame = self._resolve_subgoal_schedule()

    def _descendant_bodies(self, root_bid: int) -> set[int]:
        desc = {root_bid}
        for b2 in range(1, self.model.nbody):
            cur = b2
            while cur > 0:
                if cur == root_bid:
                    desc.add(b2)
                    break
                cur = int(self.model.body_parentid[cur])
        return desc

    def _find_table_top_z(self) -> float:
        self._set_state_raw(0)
        # Table collision geom in robosuite is named 'table_collision' or belongs to body 'table'
        tid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "table")
        if tid >= 0:
            z_tops = []
            for gid in range(self.model.ngeom):
                if self.model.geom_bodyid[gid] == tid:
                    z_tops.append(float(self.data.geom_xpos[gid, 2] + self.model.geom_size[gid, 2]))
            if z_tops:
                return max(z_tops)
        return 0.89

    def _goal_to_anchor_spec(self, pred: str, args: List[str]) -> AnchorSpec:
        if pred in ("On", "In") and len(args) >= 2:
            return AnchorSpec(predicate=pred, src_name=args[0], goal_name=args[1])
        if pred in ("Open", "Close") and len(args) >= 1:
            return AnchorSpec(predicate=pred, src_name=args[0], goal_name=args[0])
        if pred in ("Turnon", "Turnoff") and len(args) >= 1:
            return AnchorSpec(predicate=pred, src_name=f"{args[0]}_button", goal_name=f"{args[0]}_button")
        raise ValueError(f"Unsupported BDDL goal: ({pred} {args})")

    def _set_state_raw(self, ts: int) -> None:
        ts_c = min(max(int(ts), 0), self.T - 1)
        st = self.states[ts_c]
        self.data.time = st[0]
        self.data.qpos[:] = st[1 : 1 + self.model.nq]
        self.data.qvel[:] = st[1 + self.model.nq : 1 + self.model.nq + self.model.nv]
        mujoco.mj_forward(self.model, self.data)

    def set_obs_frame(self, obs_t: int) -> None:
        """Synchronize MuJoCo state to `obs[obs_t]` using verified `lag=+1`."""
        ts = min(max(int(obs_t) + 1, 0), self.T - 1)
        self._set_state_raw(ts)

    def resolve_entity_3d(self, entity: str) -> np.ndarray:
        """Resolve any BDDL object/fixture/site/table-region name to exact 3D world position."""
        # 1. Exact body `{entity}_main` (use mean of visual geom centers for geometric accuracy)
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{entity}_main")
        if bid >= 0:
            for b2, _, _, vgs in self.scene_bodies:
                if b2 == bid and vgs:
                    return np.mean([self.data.geom_xpos[g] for g in vgs], axis=0).astype(np.float64)
            return self.data.xpos[bid].copy()

        # 2. Exact body `{entity}` (e.g. `flat_stove_1_button`)
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, entity)
        if bid >= 0:
            return self.data.xpos[bid].copy()

        # 3. Exact site `{entity}` (e.g. `wooden_cabinet_1_top_region`, `flat_stove_1_cook_region`, `wine_rack_1_top_region`)
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, entity)
        if sid >= 0:
            return self.data.site_xpos[sid].copy()

        # 4. BDDL table region `main_table_<region>` (possibly with `_resized` suffix)
        cand_keys = [entity]
        if entity.endswith("_resized"):
            cand_keys.append(entity[: -len("_resized")])
        for key in cand_keys:
            if key in self.regions:
                tgt, rng = self.regions[key]
                if rng is not None:
                    x0, y0, x1, y1 = rng
                    cx = 0.5 * (x0 + x1)
                    cy = 0.5 * (y0 + y1)
                    return np.array([cx, cy, self.table_top_z + 0.03], dtype=np.float64)

        # 5. Fallback: prefix-matched site
        for sid2 in range(self.model.nsite):
            sn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, sid2) or ""
            if sn.startswith(entity):
                return self.data.site_xpos[sid2].copy()

        raise KeyError(f"Cannot resolve 3D position for entity {entity!r} in {self.h5_path}")

    def _resolve_subgoal_schedule(self) -> Tuple[List[AnchorSpec], int]:
        """For 1-step tasks return `([spec], T)`; for 2-step Chain tasks detect order & switch frame."""
        if len(self.anchor_specs) == 1:
            return list(self.anchor_specs), self.T

        # Sample trajectory every 4 frames and track when each subgoal's source object moves
        sample_ts = list(range(0, self.T, 4))
        if sample_ts[-1] != self.T - 1:
            sample_ts.append(self.T - 1)
        n_s = len(sample_ts)
        src_traj = np.zeros((len(self.anchor_specs), n_s, 3), dtype=np.float64)
        ee_traj = np.zeros((n_s, 3), dtype=np.float64)
        for ti, t in enumerate(sample_ts):
            self.set_obs_frame(t)
            ee_traj[ti] = self.data.site_xpos[self.grip_site_id]
            for gi, sp in enumerate(self.anchor_specs):
                src_traj[gi, ti] = self.resolve_entity_3d(sp.src_name)

        # Measure first-activity time (displacement > 2cm from initial pos, or closest EE approach)
        first_move_t = []
        last_move_t = []
        for gi in range(len(self.anchor_specs)):
            disp = np.linalg.norm(src_traj[gi] - src_traj[gi, 0:1], axis=-1)
            step_v = np.linalg.norm(np.diff(src_traj[gi], axis=0), axis=-1)
            moved = np.where(disp > 0.025)[0]
            if len(moved) > 0:
                first_move_t.append(sample_ts[int(moved[0])])
                active_steps = np.where(step_v > 0.004)[0]
                last_move_t.append(sample_ts[int(active_steps[-1]) + 1] if len(active_steps) > 0 else sample_ts[int(moved[-1])])
            else:
                # Fallback (e.g. stove knob rotation where body center barely translates): use EE proximity
                ee_d = np.linalg.norm(ee_traj - src_traj[gi], axis=-1)
                tmin = int(np.argmin(ee_d))
                first_move_t.append(sample_ts[tmin])
                last_move_t.append(sample_ts[min(tmin + 4, n_s - 1)])

        order = sorted(range(len(self.anchor_specs)), key=lambda i: first_move_t[i])
        ordered = [self.anchor_specs[i] for i in order]
        # Switch frame is midpoint between end of subgoal-0 motion and start of subgoal-1 motion
        t_end0 = last_move_t[order[0]]
        t_start1 = first_move_t[order[1]]
        if t_end0 <= t_start1:
            t_switch = (t_end0 + t_start1) // 2
        else:
            t_switch = max(t_start1 - 4, first_move_t[order[0]] + 4)
        return ordered, int(np.clip(t_switch, 1, self.T - 1))

    def active_anchor_spec(self, obs_t: int) -> AnchorSpec:
        if len(self.ordered_specs) == 1 or obs_t < self.switch_frame:
            return self.ordered_specs[0]
        return self.ordered_specs[1]

    def get_frame_oracle(self, obs_t: int, sigma_cells: float = 0.55) -> Dict[str, Any]:
        """Extract complete 3D & 4x4-projected Oracle annotations at observation frame `obs_t`."""
        self.set_obs_frame(obs_t)
        sp = self.active_anchor_spec(obs_t)
        p_src = self.resolve_entity_3d(sp.src_name)
        p_goal = self.resolve_entity_3d(sp.goal_name)
        p_ee = self.data.site_xpos[self.grip_site_id].copy()

        # Scene objects (for secondary object-identity correspondence)
        scene_objs: List[Tuple[str, str, np.ndarray]] = []
        for bid, bname, cat, vgs in self.scene_bodies:
            p3d = (
                np.mean([self.data.geom_xpos[g] for g in vgs], axis=0).astype(np.float64)
                if vgs
                else self.data.xpos[bid].copy()
            )
            scene_objs.append((bname, cat, p3d))

        per_cam: List[Dict[str, Any]] = []
        for ci, cid in enumerate(self.cam_ids):
            cpos = self.data.cam_xpos[cid].copy()
            cmat = self.data.cam_xmat[cid].reshape(3, 3).copy()
            fovy = self.cam_fovys[ci]

            def _proj(p: np.ndarray) -> Dict[str, Any]:
                u, v, z, ok = project_3d_to_2d(p, cpos, cmat, fovy, IMG_H, IMG_W)
                return {
                    "u": u,
                    "v": v,
                    "z": z,
                    "visible": ok,
                    "cell": uv_to_cell(u, v) if ok else -1,
                    "soft_grid": uv_to_soft_grid(u, v, ok, sigma_cells=sigma_cells),
                }

            objs_cam = []
            for bname, cat, p3d in scene_objs:
                pr = _proj(p3d)
                if pr["visible"]:
                    objs_cam.append({"name": bname, "cat": cat, "cell": pr["cell"], "soft_grid": pr["soft_grid"]})

            per_cam.append(
                {
                    "camera": CAMERA_NAMES[ci],
                    "src": _proj(p_src),
                    "goal": _proj(p_goal),
                    "ee": _proj(p_ee),
                    "objects": objs_cam,
                }
            )

        return {
            "obs_t": int(obs_t),
            "predicate": sp.predicate,
            "src_name": sp.src_name,
            "src_cat": canonical_object_category(sp.src_name),
            "goal_name": sp.goal_name,
            "goal_cat": canonical_object_category(sp.goal_name),
            "p_src": p_src,
            "p_goal": p_goal,
            "p_ee": p_ee,
            "cams": per_cam,
        }


def build_oracle_correspondence_matrix(
    q_cam: Dict[str, Any],
    d_cam: Dict[str, Any],
    *,
    bg_mode: str = "null",
    bg_identity_weight: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact 16x16 Oracle spatial correspondence `A (16, 16)` and Null mass `p_null (16,)`.

    Priority hierarchy (Source & Goal roles strictly separated!):
      1. Source Anchor (query) -> Source Anchor (donor): maps query's source-object cell(s)
         directly to donor's source-object cell(s), NEVER confusing with goal or distractors.
      2. Goal Anchor (query) -> Goal Anchor (donor): maps query's goal-container/region cell(s)
         directly to donor's goal-container/region cell(s).
      3. Gripper / EE (query) -> Gripper / EE (donor): maps end-effector cell(s) to donor EE cell(s).
      4. Other visible scene objects: matched by canonical physical category (e.g. plate<->plate,
         cabinet<->cabinet, stove<->stove) when uniquely matched.
      5. Unmatched cells -> Null Candidate (`p_null`) when `bg_mode == "null"`, or blended with
         fixed-cell identity (`bg_identity_weight * I`) when `bg_mode == "identity_blend"`.

    Returns:
      - `A`: `(16, 16)` float32, rows sum to `1 - p_null <= 1`.
      - `p_null`: `(16,)` float32 in `[0, 1]`.
    """
    A = np.zeros((NUM_CELLS, NUM_CELLS), dtype=np.float32)
    role_weight = np.zeros((NUM_CELLS,), dtype=np.float32)

    def _add_role(q_grid: np.ndarray, d_grid: np.ndarray, strength: float) -> None:
        if q_grid.sum() < 1e-6 or d_grid.sum() < 1e-6:
            return
        # Normalize donor distribution so each matched query cell pulls a convex combo of donor anchor cells
        d_norm = d_grid / max(float(d_grid.sum()), 1e-8)
        # Scale query membership so peak cell gets full weight `strength`
        q_peak = float(q_grid.max())
        if q_peak < 1e-6:
            return
        q_mem = strength * (q_grid / q_peak)
        A[:] += q_mem[:, None] * d_norm[None, :]
        role_weight[:] += q_mem

    # 1. Primary Role-Anchored Correspondences (strictly Source->Source, Goal->Goal, EE->EE)
    _add_role(q_cam["src"]["soft_grid"], d_cam["src"]["soft_grid"], strength=4.0)
    _add_role(q_cam["goal"]["soft_grid"], d_cam["goal"]["soft_grid"], strength=3.0)
    _add_role(q_cam["ee"]["soft_grid"], d_cam["ee"]["soft_grid"], strength=2.0)

    # 2. Secondary Object-Identity Correspondences (same category, non-empty)
    q_by_cat: Dict[str, List[np.ndarray]] = {}
    d_by_cat: Dict[str, List[np.ndarray]] = {}
    for o in q_cam["objects"]:
        q_by_cat.setdefault(o["cat"], []).append(o["soft_grid"])
    for o in d_cam["objects"]:
        d_by_cat.setdefault(o["cat"], []).append(o["soft_grid"])
    for cat, q_list in q_by_cat.items():
        d_list = d_by_cat.get(cat)
        if not d_list:
            continue
        # Only match unambiguous single-instance categories (avoid confusing twin black bowls!)
        if len(q_list) == 1 and len(d_list) == 1:
            _add_role(q_list[0], d_list[0], strength=0.75)

    # Normalize rows and assign remaining unmatched mass to Null Candidate (or background identity)
    p_null = np.zeros((NUM_CELLS,), dtype=np.float32)
    for s in range(NUM_CELLS):
        rw = float(role_weight[s])
        if rw > 1e-6:
            # Smoothly saturate match confidence: strong anchor cell (rw >= 1.0) has low Null mass
            conf = rw / (rw + 0.35)
            row_sum = float(A[s].sum())
            if row_sum > 1e-8:
                A[s] = A[s] * (conf / row_sum)
            rem = 1.0 - conf
            if bg_mode == "identity_blend":
                A[s, s] += rem * float(bg_identity_weight)
                p_null[s] = rem * (1.0 - float(bg_identity_weight))
            else:
                p_null[s] = rem
        else:
            if bg_mode == "identity_blend":
                A[s, s] = float(bg_identity_weight)
                p_null[s] = 1.0 - float(bg_identity_weight)
            else:
                p_null[s] = 1.0

    return A, p_null
