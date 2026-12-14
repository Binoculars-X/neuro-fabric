# SPDX-License-Identifier: MIT
"""Cell phenotype (SPECIFICATION.md, section 4): volume relaxation, oxygen response and the stage machine, vectorised over all cells."""
from __future__ import annotations

import torch

from . import config as cfg
from .cellstate import (APOPTOTIC, CYCLE_FIRST, CYCLE_SECOND, NECRO_LYSED, NECRO_SWELLING, QUIESCENT, Cells, Ch, radius_of)

# --- stage machine (section 4.3), one entry per stage id ---------------------------------------------------------------------------------------------
_NEXT = (CYCLE_FIRST, CYCLE_SECOND, QUIESCENT, -1, NECRO_LYSED, -1)
# a fixed duration is stored as the rate 1/D and used as the reciprocal of the stored rate
_MINUTES = (0.0, 13.0 * 60.0, 2.5 * 60.0, 8.6 * 60.0, 0.0, 60.0 * 24.0 * 60.0)
_DURATION = tuple(0.0 if m == 0.0 else 1.0 / (1.0 / m) for m in _MINUTES)
_DIVIDES = (False, True, False, False, False, False)
_REMOVES = (False, False, False, True, False, True)

PROLIFERATION, APOPTOSIS, NECROSIS, LYSIS = 1, 2, 3, 4
_ON_LEAVE = (PROLIFERATION, 0, 0, 0, LYSIS, 0)       # entry action run when a stage is left for its successor

_NAN = float("nan")
# columns: fluid-fraction target, cytoplasm/nucleus ratio target, k_c, k_n, k_f, k_calc   (NaN: unchanged); rows: entry action 0..4
_SET_COLUMNS = (Ch.TARGET_FLUID_FRAC, Ch.TARGET_C2N, Ch.RATE_CYT, Ch.RATE_NUC, Ch.RATE_FLUID, Ch.RATE_CALC)
_SET_VALUES = (
    (_NAN,) * 6,
    (_NAN,) * 6,
    (0.0, 0.0, 1.0 / 60.0, 0.35 / 60.0, 3.0 / 60.0, 0.0),
    (1.0, 0.0, 0.0032 / 60.0, 0.013 / 60.0, 0.67 / 60.0, 0.0042 / 60.0),
    (0.0, _NAN, 0.0032 / 60.0, 0.013 / 60.0, 0.05 / 60.0, 0.0042 / 60.0),
)
_NUC_TARGET_FACTOR = (1.0, 2.0, 0.0, 0.0, 0.0)             # multiplies the nuclear solid target
_RUPTURE_FACTOR = (_NAN, _NAN, 2.0, 2.0, 9e99)              # rupture volume = factor x current volume (NaN: unchanged)

_device_tables: dict = {}
_RELAXING = torch.tensor([Ch.FLUID, Ch.NUC_SOLID, Ch.CYT_SOLID])
_RELAX_RATES = torch.tensor([Ch.RATE_FLUID, Ch.RATE_NUC, Ch.RATE_CYT])


def _tables(device) -> dict:
    key = str(device)
    if key not in _device_tables:
        f = lambda v: torch.tensor(v, dtype=torch.float64, device=device)
        b = lambda v: torch.tensor(v, dtype=torch.bool, device=device)
        i = lambda v: torch.tensor(v, dtype=torch.int64, device=device)
        _device_tables[key] = dict(nxt=i(_NEXT), duration=f(_DURATION), divides=b(_DIVIDES), removes=b(_REMOVES), on_leave=i(_ON_LEAVE),
                                   set_cols=i(_SET_COLUMNS), set_vals=f(_SET_VALUES), nuc_factor=f(_NUC_TARGET_FACTOR), rupt_factor=f(_RUPTURE_FACTOR))
    return _device_tables[key]


def run_entry_actions(S: torch.Tensor, action: torch.Tensor) -> None:
    """Apply the entry action ``action[c]`` (0: none) to every cell c, in place on the channel matrix."""
    idx = torch.nonzero(action > 0).squeeze(1)
    if idx.numel() == 0:
        return
    t = _tables(S.device)
    act = action[idx]
    sub = S[:, idx]
    cols = t["set_cols"]
    target = t["set_vals"][act]                                   # (m, 6)
    current = sub[cols].T
    sub[cols] = torch.where(torch.isnan(target), current, target).T
    sub[Ch.TARGET_NUC_SOLID] = sub[Ch.TARGET_NUC_SOLID] * t["nuc_factor"][act]
    factor = t["rupt_factor"][act]
    sub[Ch.RUPTURE] = torch.where(torch.isnan(factor), sub[Ch.RUPTURE], sub[Ch.VOLUME] * factor)
    S[:, idx] = sub


def relax_volumes(S: torch.Tensor, dt: float) -> None:
    """One volume update of length dt for every cell (section 4.1). The fluid, the nuclear solid and the cytoplasmic solid each relax first-order towards their targets from
    their old values (clamped at zero); the nuclear/cytoplasmic split of the fluid, the compartment volumes and the radius follow from the new values."""
    V, Nn = S[Ch.VOLUME], S[Ch.NUCLEAR]
    rows = _RELAXING.to(S.device)
    old = S[rows]                                                              # fluid, nuclear solid, cytoplasmic solid
    target = torch.stack([S[Ch.TARGET_FLUID_FRAC] * V, S[Ch.TARGET_NUC_SOLID], S[Ch.TARGET_C2N] * S[Ch.TARGET_NUC_SOLID]])
    rate = S[_RELAX_RATES.to(S.device)]
    fluid, nuc_solid, cyt_solid = torch.clamp(old + dt * rate * (target - old), min=0.0)
    fluid_in_nucleus = (Nn / (V + 1e-16)) * fluid
    nuclear = nuc_solid + fluid_in_nucleus
    volume = (cyt_solid + (fluid - fluid_in_nucleus)) + nuclear
    S[Ch.CALCIFIED] = S[Ch.CALCIFIED] + dt * S[Ch.RATE_CALC] * (1.0 - S[Ch.CALCIFIED])
    S[Ch.FLUID], S[Ch.NUC_SOLID], S[Ch.CYT_SOLID], S[Ch.NUCLEAR], S[Ch.VOLUME] = fluid, nuc_solid, cyt_solid, nuclear, volume
    S[Ch.RADIUS] = radius_of(volume)


def proliferation_rate(p: torch.Tensor) -> torch.Tensor:
    """Quiescent-to-proliferating rate from the local oxygen pressure p (section 4.2)."""
    modulation = torch.clamp((p - cfg.O2_NO_PROLIFERATION) / (cfg.O2_FULL_PROLIFERATION - cfg.O2_NO_PROLIFERATION), 0.0, 1.0)
    return modulation * cfg.ENTRY_RATE_Q


def enter_death(cells: Cells, mask: torch.Tensor, stage: int) -> None:
    cells.stage = torch.where(mask, torch.full_like(cells.stage, stage), cells.stage)
    S = cells.S
    S[Ch.CLOCK] = torch.where(mask, torch.zeros_like(S[Ch.CLOCK]), S[Ch.CLOCK])
    S[Ch.UPTAKE] = torch.where(mask, S[Ch.UPTAKE] * cfg.DEATH_UPTAKE_FACTOR, S[Ch.UPTAKE])
    run_entry_actions(S, torch.where(mask, torch.full_like(cells.stage, APOPTOSIS if stage == APOPTOTIC else NECROSIS), torch.zeros_like(cells.stage)))


def advance_stages(cells: Cells, dt: float, go_cycle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the stage clocks and apply the leaving rule of section 4.3. Returns the (division, removal) flags."""
    t = _tables(cells.S.device)
    S, stage = cells.S, cells.stage
    S[Ch.CLOCK] = S[Ch.CLOCK] + dt
    duration = t["duration"][stage]
    leave = (duration > 0.0) & (S[Ch.CLOCK] > duration - 0.5 * dt)
    leave = leave | ((stage == NECRO_SWELLING) & ~(S[Ch.VOLUME] < S[Ch.RUPTURE]))
    leave = leave | ((stage == QUIESCENT) & go_cycle)
    divide = leave & t["divides"][stage]
    remove = leave & t["removes"][stage]
    move = leave & ~remove
    run_entry_actions(S, torch.where(move, t["on_leave"][stage], torch.zeros_like(stage)))
    cells.stage = torch.where(move, t["nxt"][stage], stage)
    S[Ch.CLOCK] = torch.where(move, torch.zeros_like(S[Ch.CLOCK]), S[Ch.CLOCK])
    return divide, remove


def phenotype_update(cells: Cells, p: torch.Tensor, dt: float, u_apoptosis: torch.Tensor, u_necrosis: torch.Tensor, u_cycle: torch.Tensor):
    """The phenotype update of section 4.4 for ``cells`` given the local oxygen pressures ``p`` and the three deviates per cell. Returns (division flags, removal flags)."""
    relax_volumes(cells.S, dt)
    live = cells.stage <= CYCLE_SECOND
    apoptosis = live & (u_apoptosis < cfg.RATE_APOPTOSIS * dt)
    necrosis = live & ~apoptosis & (p < cfg.O2_NECROSIS)
    go_cycle = live & ~apoptosis & ~necrosis & (cells.stage == QUIESCENT) & (u_cycle < proliferation_rate(p) * dt)
    enter_death(cells, apoptosis, APOPTOTIC)
    enter_death(cells, necrosis, NECRO_SWELLING)
    return advance_stages(cells, dt, go_cycle)
