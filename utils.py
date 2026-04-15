import re
import time
import numpy as np

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class SolverStatus(Enum):
    INTERMEDIATE = auto()   # still collecting steps
    FINAL        = auto()   # converged / completed normally
    FAILED       = auto()   # diverged or constraint violation


# ── Core dataclass ────────────────────────────────────────────────────────────

@dataclass
class MechanismResult:
    """
    Accumulates per-step kinematic solver output, then exposes
    finalized numpy arrays.  Mirrors scipy's OptimizeResult idiom.

    Usage
    -----
    res = MechanismResult(label="four-bar")

    for angle in driver_angles:
        coords, lambdas, forces = solver_step(angle)
        res.append(coords=coords, lambdas=lambdas, forces=forces)

    res.finalize()
    print(res.coords.shape)   # (n_steps, n_coords)
    """

    # ── Identity / meta ───────────────────────────────────────────────────────
    label:      str          = "mechanism"
    status:     SolverStatus = SolverStatus.INTERMEDIATE
    n_iter:     int          = 0
    solve_time: float        = 0.0          # seconds
    message:    str          = ""

    # ── Private accumulation buffers (not part of public API) ─────────────────
    _buffers:   dict[str, list] = field(default_factory=dict, repr=False)
    _arrays:    dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    _t_start:   float = field(default_factory=time.perf_counter, repr=False)

    # ── Appending ─────────────────────────────────────────────────────────────

    def append(self, **vectors: Any) -> None:
        """
        Append one solver step.  Pass any keyword arguments; each value
        must be array-like (scalar, list, or ndarray).

        res.append(coords=q, lambdas=lam, angles=phi, forces=f)
        """
        if self.status is not SolverStatus.INTERMEDIATE:
            raise RuntimeError("Cannot append to a finalized result.")

        for key, val in vectors.items():
            self._buffers.setdefault(key, []).append(np.asarray(val))

        self.n_iter += 1

    # ── Finalizing ────────────────────────────────────────────────────────────

    def finalize(
        self,
        *,
        failed:  bool = False,
        message: str  = "",
    ) -> "MechanismResult":
        """
        Stack all buffers into 2-D numpy arrays  (n_steps × n_dof).
        Returns self so it can be used inline:  return res.finalize()
        """
        self.solve_time = time.perf_counter() - self._t_start
        self.status     = SolverStatus.FAILED if failed else SolverStatus.FINAL
        self.message    = message

        for key, buf in self._buffers.items():
            self._arrays[key] = np.vstack(buf) if buf[0].ndim > 0 \
                                 else np.array(buf)          # scalar steps
        self._buffers.clear()   # free raw lists
        return self

    # ── Attribute-style access to arrays ─────────────────────────────────────

    def __getattr__(self, name: str) -> np.ndarray:
        # Only called when normal lookup fails → check _arrays
        arrays = object.__getattribute__(self, "_arrays")
        if name in arrays:
            return arrays[name]
        raise AttributeError(f"MechanismResult has no field '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        # Route unknown numpy arrays straight into _arrays after finalize
        if name.startswith("_") or name in self.__dataclass_fields__:
            super().__setattr__(name, value)
        else:
            self._arrays[name] = np.asarray(value)

    # ── Convenience ───────────────────────────────────────────────────────────

    @property
    def fields(self) -> list[str]:
        """Names of all accumulated result arrays."""
        return list(self._arrays)

    @property
    def ok(self) -> bool:
        return self.status is SolverStatus.FINAL

    def __repr__(self) -> str:
        status_icon = {"INTERMEDIATE": "⏳", "FINAL": "✅", "FAILED": "❌"}
        icon = status_icon[self.status.name]
        arrays_info = ", ".join(
            f"{k}{v.shape}" for k, v in self._arrays.items()
        )
        return (
            f"MechanismResult('{self.label}') "
            f"{icon} {self.status.name} | "
            f"steps={self.n_iter} | "
            f"t={self.solve_time:.3f}s\n"
            f"  arrays : [{arrays_info}]\n"
            f"  message: {self.message!r}"
        )

@dataclass
class MechanismData:
    """Container for parsed 2D mechanism parameters."""
    points: np.ndarray = field(default_factory=lambda: np.array([]))
    point_names: list = field(default_factory=list)
    links: np.ndarray = field(default_factory=lambda: np.array([]))
    link_names: list = field(default_factory=list)
    boundary: np.ndarray = field(default_factory=list)
    drive: np.ndarray = field(default_factory=list)
    zero_strain: np.ndarray = field(default_factory=list)
    actual_points: np.ndarray = field(default_factory=lambda: np.array([]))

    def __repr__(self):
        return (
            f"MechanismData(\n"
            f"  points={self.points},\n"
            f"  point_names={self.point_names},\n"
            f"  links=\n{self.links},\n"
            f"  link_names={self.link_names},\n"
            f"  boundary={self.boundary},\n"
            f"  drive={self.drive},\n"
            f"  zero_strain={self.zero_strain}\n"
            f")"
        )
    
    def get_pt_by_name(self, pt_name):
        try:
            idx = self.point_names.index(pt_name)
        except ValueError:
            return np.array([np.nan, np.nan])
        return self.points[[2 * idx, 2 * idx + 1]]



# ── Low-level parsing helpers ─────────────────────────────────────────────────

AXIS = {'X': 0, 'Y': 1}

def _clean_lines(filepath: str) -> list[str]:
    """Read file, strip inline comments, drop blank lines."""
    with open(filepath) as fh:
        return [clean for ln in fh
                if (clean := ln.split('#')[0].strip())]

def _split_sections(lines: list[str]) -> dict[str, list[str]]:
    """Group lines by their section header (Points / Links / Constraints)."""
    headers = {'Points', 'Links', 'Constraints'}
    sections, current = {}, None
    for line in lines:
        if line in headers:
            current = line
            sections[current] = []
        elif current:
            sections[current].append(line)
    return sections

def _data_rows(section: list[str]) -> list[list[str]]:
    """Tokenise section lines, skipping the column-header row."""
    return [t for ln in section
            if (t := ln.split()) and t[0].lower() != 'name']

# ── Domain-specific helpers ───────────────────────────────────────────────────

def _coord_slice(point_idx: int) -> list[int]:
    """Map a point index to its [x, y] coordinate indices."""
    return [2 * point_idx, 2 * point_idx + 1]

def _link_endpoint_indices(pt_a: str, pt_b: str,
                           point_index: dict) -> list[list[int]]:
    """Return [[xi, yi], [xj, yj]] coordinate indices for a link's endpoints."""
    return [_coord_slice(point_index[pt_a]),
            _coord_slice(point_index[pt_b])]

def _find_point_in_links(pt_name: str,
                         link_points: list[tuple]) -> tuple[int, int]:
    """Return (link_idx, position_in_link) for the first link containing pt_name."""
    for link_idx, (pt_a, pt_b) in enumerate(link_points):
        if pt_name == pt_a: return link_idx, 0
        if pt_name == pt_b: return link_idx, 1
    raise ValueError(f"Point '{pt_name}' not found in any link.")

# ── Section parsers ───────────────────────────────────────────────────────────

def _parse_points(section: list[str]) -> tuple[np.ndarray, list, dict]:
    """Parse Points section → (flat coords array, name list, name→index dict)."""
    names, coords = [], []
    for name, x, y, *_ in _data_rows(section):
        names.append(name)
        coords.extend([float(x), float(y)])
    index = {name: i for i, name in enumerate(names)}
    return np.array(coords), names, index

def _parse_links(section: list[str],
                 point_index: dict) -> tuple[np.ndarray, list, list]:
    """Parse Links section → (index array, name list, raw point-name pairs)."""
    names, link_points, link_array = [], [], []
    for name, pt_a, pt_b, *_ in _data_rows(section):
        names.append(name)
        link_points.append((pt_a, pt_b))
        link_array.append(_link_endpoint_indices(pt_a, pt_b, point_index))
    return np.array(link_array, dtype=int), names, link_points

def _parse_constraints(section: list[str],
                       link_points: list[tuple]) -> tuple[list, list, list]:
    """Parse Constraints section → (boundary, drive, zero_strain)."""
    boundary, drive, zero_strain = [], [], []
    for tokens in _data_rows(section):
        match tokens[0].lower():
            case 'boundary':
                _, pt, axis, val = tokens
                link_idx, pos = _find_point_in_links(pt, link_points)

                boundary.append([link_idx, pos, AXIS[axis.upper()], float(val)])
            case 'drive':
                drive.append(int(tokens[1]))
            case kw if re.match(r'0-strain', kw):
                zero_strain.append(int(tokens[1]))
    return np.array(boundary), np.array(drive), np.array(zero_strain)

# ── Public API ────────────────────────────────────────────────────────────────

def load_data(filepath: str) -> MechanismData:
    sections = _split_sections(_clean_lines(filepath))

    mech = MechanismData()
    mech.points, mech.point_names, point_index = _parse_points(sections['Points'])
    mech.links, mech.link_names, link_points   = _parse_links(sections['Links'], point_index)
    mech.boundary, mech.drive, mech.zero_strain = _parse_constraints(sections['Constraints'], link_points)
    mech.actual_points = mech.points.copy()

    """
    print("=== Parsed Mechanism Data ===\n")
    print(f"points = np.array({mech.points.tolist()})")
    print(f"links = np.array({mech.links.tolist()})")
    print(f"boundary = {mech.boundary}")
    print(f"drive = {mech.drive}")
    print(f"zero_strain = {mech.zero_strain}")
    print(f"points_count = {mech.points.shape[0] // 2}")
    print(f"links_count = {mech.links.shape[0]}")
    """
    return mech


def _write_header(fh, data: MechanismData) -> None:
    """Column legend written once at the top of the file."""
    coord_names = [f"{f'{c}_{n}':>21s}  " for n in data.point_names for c in ("x", "y")]
    lam_names   = [f"{f'λ_{i+1}':>21s}  " for i in range(len(data.boundary) + len(data.drive))]

    fh.write("# Mechanism solver output\n")
    fh.write(f"# Points  : {' '.join(data.point_names)}\n")
    fh.write("#\n")
    fh.write(f"#{'step':>5s}   {'α':>20s}  "
             f"{''.join(coord_names)}"
             f"{''.join(lam_names)}\n")


def _write_step(
    fh,
    step:      int,
    alpha_val: float,
    q_sol:     np.ndarray,
    lam_sol:   np.ndarray,
) -> None:
    """One line per drive angle: step, alpha, full state vector."""
    state = np.concatenate([q_sol, lam_sol])
    numbers = "  ".join(f"{v: .14e}" for v in state)
    
    fh.write(f"{step:6d}  {alpha_val: .14e}  {numbers}\n")
    fh.flush()   # guarantees data reaches disk even if solver crashes mid-run
    
    
def load_result_file(filepath):
    with open(filepath, mode="r+", encoding="utf-8") as file:
        data = np.loadtxt(file, comments="#")
    return data[:, 1:]
