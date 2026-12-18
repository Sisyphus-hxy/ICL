"""SO(3) rotation utilities & EEF52 <-> 58D continuous action/state transforms in PyTorch."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import ACTION_DIM, CONT_DIM, STATE_DIM


def rotvec_to_rotmat(rv: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula: `(..., 3)` rotation vector -> `(..., 3, 3)` SO(3) matrix."""
    shape = rv.shape[:-1]
    v = rv.reshape(-1, 3).double()
    theta = torch.linalg.norm(v, dim=-1, keepdim=True)  # (N, 1)
    small = theta < 1e-6
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    k = v / safe_theta  # unit axis (N, 3)

    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    z = torch.zeros_like(kx)
    K = torch.stack(
        [z, -kz, ky, kz, z, -kx, -ky, kx, z], dim=-1
    ).reshape(-1, 3, 3)

    sin_t = torch.sin(theta).unsqueeze(-1)
    one_minus_cos = (1.0 - torch.cos(theta)).unsqueeze(-1)
    V = torch.stack(
        [z, -v[:, 2], v[:, 1], v[:, 2], z, -v[:, 0], -v[:, 1], v[:, 0], z], dim=-1
    ).reshape(-1, 3, 3)
    eye = torch.eye(3, device=v.device, dtype=torch.float64).unsqueeze(0)
    R_rodrigues = eye + sin_t * K + one_minus_cos * (K @ K)
    R_taylor = eye + V + 0.5 * (V @ V)
    R = torch.where(small.unsqueeze(-1), R_taylor, R_rodrigues)
    return R.float().reshape(shape + (3, 3))


def rotmat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """Extract continuous 6D representation (first two columns of R): `(..., 3, 3) -> (..., 6)`."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def rot6d_to_rotmat(r6: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt orthogonalization: `(..., 6) -> (..., 3, 3)`."""
    a1 = r6[..., :3].double()
    a2 = r6[..., 3:6].double()
    b1 = F.normalize(a1, dim=-1, eps=1e-12)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2 - proj, dim=-1, eps=1e-12)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1).float()


def rotmat_to_rotvec(R: torch.Tensor) -> torch.Tensor:
    """Principal SO(3) log map: `(..., 3, 3) -> (..., 3)` in `[0, pi]` (float64 internal for pi-safety)."""
    shape = R.shape[:-2]
    m = R.reshape(-1, 3, 3).double()
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    cos_t = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    theta = torch.acos(cos_t)  # (N,)

    skew = torch.stack(
        [m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]],
        dim=-1,
    )  # 2 * sin(t) * axis

    small = theta < 1e-4
    rv_small = 0.5 * skew * (1.0 + (theta * theta) / 6.0).unsqueeze(-1)
    rv_std = F.normalize(skew, dim=-1, eps=1e-12) * theta.unsqueeze(-1)

    near_pi = theta > (torch.pi - 0.05)
    # Symmetrized rank-1 projector: 0.5*(R + R^T) - cos(theta)*I = (1 - cos(theta)) * n n^T (exact for all theta!)
    sym = 0.5 * (m + m.transpose(-1, -2))
    c = cos_t[:, None]
    d0 = sym[:, 0, 0] - c[:, 0]
    d1 = sym[:, 1, 1] - c[:, 0]
    d2 = sym[:, 2, 2] - c[:, 0]
    diag_s = torch.stack([d0, d1, d2], dim=-1)
    best_col = torch.argmax(diag_s, dim=-1)
    cols = torch.stack(
        [
            torch.stack([d0, sym[:, 1, 0], sym[:, 2, 0]], dim=-1),
            torch.stack([sym[:, 0, 1], d1, sym[:, 2, 1]], dim=-1),
            torch.stack([sym[:, 0, 2], sym[:, 1, 2], d2], dim=-1),
        ],
        dim=1,
    )
    axis_pi = cols[torch.arange(len(m), device=m.device), best_col]
    axis_pi = F.normalize(axis_pi, dim=-1, eps=1e-12)
    dot = (axis_pi * skew).sum(dim=-1, keepdim=True)
    axis_pi = torch.where(dot < 0, -axis_pi, axis_pi)
    rv_pi = axis_pi * theta.unsqueeze(-1)

    rv = torch.where(small.unsqueeze(-1), rv_small, rv_std)
    rv = torch.where(near_pi.unsqueeze(-1), rv_pi, rv)
    return rv.float().reshape(shape + (3,))


def state52_to_cont58(state52: torch.Tensor) -> torch.Tensor:
    """Convert `(..., 52)` EEF52 state -> `(..., 58)` SO(3)-continuous state."""
    assert state52.shape[-1] == STATE_DIM
    shape = state52.shape[:-1]
    s = state52.reshape(-1, 2, 26).float()
    r_r6 = rotmat_to_rot6d(rotvec_to_rotmat(s[:, 0, 3:6]))
    l_r6 = rotmat_to_rot6d(rotvec_to_rotmat(s[:, 1, 3:6]))
    out = torch.cat(
        [s[:, 0, 0:3], r_r6, s[:, 0, 6:26], s[:, 1, 0:3], l_r6, s[:, 1, 6:26]],
        dim=-1,
    )
    return out.reshape(shape + (CONT_DIM,))


def encode_delta_action58(state52: torch.Tensor, actions52: torch.Tensor) -> torch.Tensor:
    """Encode `(B, H, 52)` target actions relative to `(B, 52)` current state -> `(B, H, 58)`."""
    B, H, D = actions52.shape
    assert state52.shape == (B, STATE_DIM) and D == ACTION_DIM
    s = state52.reshape(B, 2, 26).float()
    a = actions52.reshape(B, H, 2, 26).float()
    id6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=state52.device, dtype=torch.float32)

    parts = []
    for side in range(2):
        d_xyz = a[:, :, side, 0:3] - s[:, None, side, 0:3]
        rs = rotvec_to_rotmat(s[:, side, 3:6]).double()         # (B, 3, 3)
        ra = rotvec_to_rotmat(a[:, :, side, 3:6]).double()      # (B, H, 3, 3)
        d_mat = torch.einsum("bji,bhjk->bhik", rs, ra)          # R_s^T @ R_a
        d_r6 = rotmat_to_rot6d(d_mat.float()) - id6
        d_hand = a[:, :, side, 6:26] - s[:, None, side, 6:26]
        parts.extend([d_xyz, d_r6, d_hand])
    return torch.cat(parts, dim=-1)


def decode_delta_action58_to_52(state52: torch.Tensor, delta58: torch.Tensor) -> torch.Tensor:
    """Decode `(B, H, 58)` relative action back to physical world `(B, H, 52)` EEF52."""
    B, H, D = delta58.shape
    assert state52.shape == (B, STATE_DIM) and D == CONT_DIM
    s = state52.reshape(B, 2, 26).float()
    d = delta58.reshape(B, H, 2, 29).float()
    id6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=state52.device, dtype=torch.float32)

    out_sides = []
    for side in range(2):
        a_xyz = s[:, None, side, 0:3] + d[:, :, side, 0:3]
        rs = rotvec_to_rotmat(s[:, side, 3:6]).double()         # (B, 3, 3)
        d_mat = rot6d_to_rotmat(d[:, :, side, 3:9] + id6).double()
        a_mat = torch.einsum("bij,bhjk->bhik", rs, d_mat)       # R_s @ dR
        a_rv = rotmat_to_rotvec(a_mat)
        a_hand = s[:, None, side, 6:26] + d[:, :, side, 9:29]
        out_sides.append(torch.cat([a_xyz, a_rv, a_hand], dim=-1))
    return torch.cat(out_sides, dim=-1)
