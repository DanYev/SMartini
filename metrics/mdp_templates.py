"""Programmatic GROMACS .mdp generators for Martini 3 solvation free energies."""

from __future__ import annotations

from free_energy.fe_config import FEConfig


def _fmt_lambdas(vals: list[float]) -> str:
    return " ".join(f"{v:.4f}".rstrip("0").rstrip(".") if "." in f"{v:.4f}" else f"{v:.4f}" for v in vals)


def _martini3_nonbonded_block() -> str:
    return """cutoff-scheme               = Verlet
nstlist                     = 20
pbc                         = xyz
verlet-buffer-tolerance     = 0.005

coulombtype                 = reaction-field
rcoulomb                    = 1.1
epsilon_r                   = 15
epsilon_rf                  = 0
vdw_type                    = cutoff
vdw-modifier                = Potential-shift-verlet
rvdw                        = 1.1"""


def solvent_em_mdp(nsteps: int = 5000) -> str:
    return f"""; Martini 3 solvent box energy minimization
integrator                  = steep
emtol                       = 100.0
emstep                      = 0.01
nsteps                      = {nsteps}
nstxout                     = 0
nstenergy                   = 500
nstlog                      = 500

{_martini3_nonbonded_block()}

lincs-warnangle             = 45
lincs-order                 = 6
lincs-iter                  = 2
"""


def solvent_npt_mdp(
    cfg: FEConfig,
    nsteps: int,
    compressibility: float = 3.0e-4,
) -> str:
    return f"""; Martini 3 solvent box NPT equilibration
integrator                  = md
dt                          = {cfg.dt}
nsteps                      = {nsteps}
nstxout                     = 0
nstvout                     = 0
nstfout                     = 0
nstxout-compressed          = 5000
nstlog                      = 5000
nstenergy                   = 5000

nstcomm                     = 100
comm-grps                   = System

{_martini3_nonbonded_block()}

tcoupl                      = v-rescale
tc-grps                     = System
tau-t                       = 1.0
ref-t                       = {cfg.temperature}

pcoupl                      = c-rescale
pcoupltype                  = isotropic
tau-p                       = 4.0
compressibility             = {compressibility:.1e}
ref-p                       = {cfg.pressure_bar}

gen_vel                     = yes
gen_temp                    = {cfg.temperature}
gen_seed                    = -1

lincs-warnangle             = 45
lincs-order                 = 6
lincs-iter                  = 2
constraints                 = none
"""


def _fe_block(
    cfg: FEConfig,
    moltype: str,
    lambda_index: int,
    coul_lambdas: list[float],
    vdw_lambdas: list[float],
    couple_lambda0: str,
    calc_neighbors: int = -1,
) -> str:
    return f"""; Free energy decoupling parameters (lambda=0 coupled -> lambda=1 ideal gas)
free-energy                 = yes
init-lambda-state           = {lambda_index}
delta-lambda                = 0
coul-lambdas                = {_fmt_lambdas(coul_lambdas)}
vdw-lambdas                 = {_fmt_lambdas(vdw_lambdas)}
couple-moltype              = {moltype}
couple-lambda0              = {couple_lambda0}
couple-lambda1              = none
couple-intramol             = no

sc-alpha                    = {cfg.sc_alpha}
sc-power                    = {cfg.sc_power}
sc-sigma                    = {cfg.sc_sigma}
sc-coul                     = no

nstdhdl                     = {cfg.nstdhdl}
calc-lambda-neighbors       = {calc_neighbors}
dhdl-print-energy           = total
separate-dhdl-file          = yes"""


def fe_em_mdp(
    cfg: FEConfig,
    moltype: str,
    lambda_index: int,
    coul_lambdas: list[float],
    vdw_lambdas: list[float],
    couple_lambda0: str,
) -> str:
    return f"""; Martini 3 FE energy minimization (state {lambda_index})
integrator                  = steep
emtol                       = 100.0
emstep                      = 0.01
nsteps                      = {cfg.em_nsteps}
nstxout                     = 0
nstenergy                   = 500
nstlog                      = 500

{_martini3_nonbonded_block()}

{_fe_block(cfg, moltype, lambda_index, coul_lambdas, vdw_lambdas, couple_lambda0, calc_neighbors=0)}

lincs-warnangle             = 45
lincs-order                 = 6
lincs-iter                  = 2
"""


def fe_eq_mdp(
    cfg: FEConfig,
    moltype: str,
    lambda_index: int,
    coul_lambdas: list[float],
    vdw_lambdas: list[float],
    couple_lambda0: str,
    compressibility: float = 3.0e-4,
) -> str:
    return f"""; Martini 3 FE NPT equilibration (state {lambda_index})
integrator                  = sd
dt                          = {cfg.dt}
nsteps                      = {cfg.eq_nsteps}
nstxout                     = 0
nstvout                     = 0
nstfout                     = 0
nstxout-compressed          = 0
nstlog                      = 5000
nstenergy                   = 5000

nstcomm                     = 100
comm-grps                   = System

{_martini3_nonbonded_block()}

; With integrator=sd, tau-t is the inverse friction constant (ps)
tc-grps                     = System
tau-t                       = 1.0
ref-t                       = {cfg.temperature}

pcoupl                      = c-rescale
pcoupltype                  = isotropic
tau-p                       = 4.0
compressibility             = {compressibility:.1e}
ref-p                       = {cfg.pressure_bar}

gen_vel                     = yes
gen_temp                    = {cfg.temperature}
gen_seed                    = -1

{_fe_block(cfg, moltype, lambda_index, coul_lambdas, vdw_lambdas, couple_lambda0, calc_neighbors=0)}

lincs-warnangle             = 45
lincs-order                 = 6
lincs-iter                  = 2
constraints                 = none
"""


def fe_prod_mdp(
    cfg: FEConfig,
    moltype: str,
    lambda_index: int,
    coul_lambdas: list[float],
    vdw_lambdas: list[float],
    couple_lambda0: str,
    compressibility: float = 3.0e-4,
    nsteps: int | None = None,
) -> str:
    prod_steps = cfg.prod_nsteps if nsteps is None else nsteps
    return f"""; Martini 3 FE NPT production (state {lambda_index}) — TI / BAR / MBAR
integrator                  = sd
dt                          = {cfg.dt}
nsteps                      = {prod_steps}
nstxout                     = 0
nstvout                     = 0
nstfout                     = 0
nstxout-compressed          = 50000
compressed-x-precision      = 1000
nstlog                      = 10000
nstenergy                   = 10000

nstcomm                     = 100
comm-grps                   = System

{_martini3_nonbonded_block()}

tc-grps                     = System
tau-t                       = 1.0
ref-t                       = {cfg.temperature}

pcoupl                      = c-rescale
pcoupltype                  = isotropic
tau-p                       = 4.0
compressibility             = {compressibility:.1e}
ref-p                       = {cfg.pressure_bar}

gen_vel                     = no
continuation                = yes

{_fe_block(cfg, moltype, lambda_index, coul_lambdas, vdw_lambdas, couple_lambda0, calc_neighbors=-1)}

lincs-warnangle             = 45
lincs-order                 = 6
lincs-iter                  = 2
constraints                 = none
"""
