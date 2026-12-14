# Specification of the hanging-drop-spheroid (HDS) model

This document defines, in mathematical and behavioural terms, the model that `hdsgpu` computes. It is the only description the implementation is written from. It
contains equations, parameter values and observable behaviour; it contains no program text. Scientific context: the model is a re-implementation of the
cell-based tumour-spheroid benchmark used with the PhysiCell simulator (Ghaffarizadeh et al., PLoS Comput. Biol. 14(2): e1005991, 2018) and the BioFVM diffusion
framework (Ghaffarizadeh et al., Bioinformatics 32(8): 1256-1258, 2016); the numerical conventions below were chosen so that results agree with that simulator.
The parameter values (cell volumes, transition and relaxation rates, oxygen thresholds, strengths, domain and step sizes) are the published reference values of the benchmark model
(an MCF-7-like cell and the standard death parameters, as given in the PhysiCell documentation and the publications above); they are facts of the model definition, listed here so that
results are comparable, and every one of them can be changed in `hdsgpu/config.py` and `hdsgpu/phenotype.py`.

## 1. Domain, clocks and units

* Length um, time min, oxygen partial pressure mmHg, volume um^3.
* Cubic domain [-1000, 1000]^3 um, divided into N^3 = 100^3 voxels of edge h = 20 um (voxel volume W = 8000 um^3). Voxel (i, j, k) has its centre at
  -1000 + h (i + 1/2) in x, and likewise in y, z. Fields are stored with x fastest: index = (k N + j) N + i.
* Three clocks: field step dt = 0.01 min, mechanics step dt_m = 0.1 min, phenotype step dt_p = 6 min. Time is advanced by repeated addition of dt in double precision; all
  schedule decisions use that accumulated value (never a product step_count * dt).
* **Schedule.** Every field step performs, in this order: (1) cell uptake, (2) the three diffusion sweeps, (3) cell uptake again, (4) if the phenotype update is due, the
  phenotype update, (5) if the mechanics update is due, the mechanics update; then time advances. The phenotype update is due when the time since the last phenotype update
  exceeds dt_p - dt/2, the mechanics update when the time since the last mechanics update exceeds dt_m - dt/2 (times are the accumulated times at the start of the step; an update that runs
  at a step is stamped with the accumulated time at the start of that step). At the very first step both updates run unconditionally, the
  phenotype update with an elapsed time of exactly dt_p, and the clocks restart from that step. At later updates the phenotype update uses the measured elapsed time (the difference of the two
  accumulated times, which is 6 min up to the rounding of the accumulation), not the nominal 6 min; the mechanics update always uses dt_m.
* Precision tiers. `fp64`: oxygen field, positions and mechanics in float64. `fp32`: oxygen field, mechanics arithmetic and stored positions in float32 (positions are rounded to
  float32 whenever they are written). Cell phenotype state, uptake constants and all random decisions are float64 in every tier.

## 2. Oxygen field

Oxygen density rho(x, t) (mmHg) obeys, per voxel, d rho / dt = D laplacian(rho) - lambda rho - (uptake by cells), with D = 1e5 um^2/min and lambda = 0.1 /min. It is solved
with a locally one-dimensional (operator-split) implicit scheme.

* **Dirichlet voxels.** A voxel is held fixed at rho_b = 38 mmHg if its centre lies closer than 40 um to any of the six domain faces (two voxel layers per face).
  Dirichlet voxels are initialised to rho_b, as is every other voxel.
* **One field step** applies three sweeps, along x, then y, then z. Define a = D dt / h^2 and b = lambda dt / 3 (the decay is divided equally over the three sweeps). A sweep
  replaces every grid line r by the solution u of the tridiagonal system T u = r, with T of order N, T[i,i] = 1 + 2a + b for interior entries, T[0,0] = T[N-1,N-1] = 1 + a + b
  (zero-flux ends), and T[i,i+-1] = -a. Dirichlet voxels are re-imposed (set to rho_b) before the solve of every sweep and after the last sweep, so a Dirichlet voxel
  enters every line solve with the value rho_b and leaves every sweep with the value rho_b.
* The matrix T is the same for every line and every axis (cubic grid), so its LU factors are computed once. The solve must be algebraically the exact solution of the
  system (a direct tridiagonal elimination); no iteration and no approximation is permitted. Round-off differences between equivalent eliminations are allowed.
* **Uptake.** A cell with volume V (um^3) and uptake rate U (/min) removes oxygen implicitly: with c = 1 + (dt V / W) U, the density of the voxel that contains the cell is divided
  by c. The cells of one voxel combine as the product of their constants. A cell belongs to the voxel containing its position (index floor((x + 1000)/h) per axis, clamped to
  0..N-1). Uptake is applied twice per field step (see the schedule), each time with the cells' current constants.
* **Lazy refresh of the constants (behaviour that must be reproduced).** A cell's constant c is not recomputed continuously. It is refreshed from the cell's current volume and
  uptake rate (a) for every cell that existed before a phenotype update, immediately after that update and before the first uptake of the following step; (b) for the cells created
  at the update (daughter cells) and for the initial population, between the diffusion sweeps and the second uptake of the following step (until then c = 1, i.e. no uptake).
  Between two phenotype updates the constants therefore stay fixed, whatever the cell's volume does.

## 3. Mechanics

Cells are spheres with radius r = (3V / 4 pi)^(1/3). Motion is overdamped; the velocity is the sum of pair interactions.

For an ordered pair (i, j), i != j, let x_i - x_j be the displacement, d its length (d is replaced by 1e-5 um if shorter), R = r_i + r_j and S = 1.25 R (relative maximum
adhesion distance 1.25 for both cells).

* Repulsion, if d <= R: A = (1 - d/R)^2, else 0. Adhesion, if d < S: B = (1 - d/S)^2, else 0.
* Net interaction magnitude: n = c_rep A - c_adh B, with c_rep = 10 (repulsion strength) and c_adh = 0.4 (adhesion strength). For identical cells the pair coefficients are the
  geometric means of the two cells' strengths, which equal these values; the adhesion strength is also multiplied by the adhesion affinity, equal to 1.
* The pair contributes to cell i: velocity c (x_i - x_j) with c = n / d if |n| >= 1e-16, else 0. The pair contributes to the "simple pressure" of cell i: A / P0 with
  P0 = 12 (1 - sqrt(pi / (2 sqrt 3)))^2 = 0.0272888... (a normalisation constant of the pressure measure: twelve touching neighbours at the hexagonal packing density). The pair is evaluated
  once for i and once for j (the contributions are the same function of the swapped arguments).
* Position update (second-order Adams-Bashforth, dt_m): x_new = x + 1.5 dt_m v - 0.5 dt_m v_prev, where v_prev is the velocity of the previous mechanics update (zero for a cell that
  has not had one). Then v_prev <- v. All cells are updated simultaneously from the positions at the start of the update.
* Only pairs with d < S can interact, so any neighbour search that visits every such pair is exact; the result must not depend on the search structure.
* The run aborts if any coordinate reaches +-1000 um.

## 3a. Initial condition

A close-packed-like lattice of points is cut by a sphere and then by a plane:

* Let rho0 = 10 um (cell radius) and Rs = 150 um (sphere radius); spacings s_x = s_z = rho0 sqrt(3), s_y = 2 rho0.
* Layers are indexed by k = 0, 1, ...: z_k is the running sum -Rs, -Rs + s_z, ... (each value is the previous value plus s_z in double precision), kept while z_k < Rs. Within a layer
  the rows are indexed by i = 0, 1, ...: x_i likewise from -Rs in steps s_x while x_i < Rs; within a row the points y_m likewise from -Rs in steps s_y while y_m < Rs. A global row counter
  q counts the rows over all layers in order (q = k n_rows + i, n_rows being the number of rows of a layer), and the layer counter is k.
* The point is (x_i + (k mod 2) rho0 / 2, y_m + (q mod 2) rho0, z_k). It is kept if its distance from the origin is less than Rs. Points are listed layer by layer, rows within layers, points within rows.
* The initial cells are the listed points with x <= 0 (a half spheroid; 1,157 cells for the values above), taken in list order, and then shifted by the offset (0.37, 0.53, 0.29) um to
  keep them off voxel boundaries. Cells receive consecutive identifiers 0, 1, 2, ... in that order.

## 4. Cell phenotype

Each cell has a **stage** and the following state, all float64. At creation (initial cells) the cell is a live, non-cycling cell with a reference volume 2494 um^3, of which the
nucleus is 540 um^3, the fluid fraction 0.75 (so fluid = 0.75 * 2494, solid fractions of nucleus and cytoplasm correspondingly), radius from the volume, calcified fraction 0, uptake rate U = 10 /min.

### 4.1 Volume model

State: total volume V, fluid volume F, nuclear volume N_n (solid + fluid parts), nuclear solid volume S_n, cytoplasmic solid volume S_c, calcified fraction f_c. Targets: nuclear solid
T_n, fluid fraction phi, cytoplasmic-to-nuclear ratio rho_cn; relaxation rates k_f (fluid), k_n (nuclear solid), k_c (cytoplasmic solid), k_calc (calcification); rupture volume V_r.
Reference values: T_n = S_n(0), phi = 0.75, rho_cn = (V - N_n) / (1e-16 + N_n) at creation, k_f = 3/60, k_n = 0.33/60, k_c = 0.27/60 per minute, k_calc = 0, V_r = 2 V(0).

One volume update of length dt_p (done for every cell at every phenotype update, before any other phenotype action):

1. F' = max(0, F + dt_p k_f (phi V - F)).
2. nuclear fluid F_n' = (N_n / (V + 1e-16)) F' (the nuclear share of the fluid is the old nuclear share of the volume).
3. S_n' = max(0, S_n + dt_p k_n (T_n - S_n)).
4. S_c' = max(0, S_c + dt_p k_c (rho_cn T_n - S_c)). (The cytoplasmic solid target is always rho_cn times the nuclear solid target; it is not an independent state.)
5. N_n' = S_n' + F_n'; cytoplasm = S_c' + (F' - F_n'); V' = cytoplasm + N_n'; f_c' = f_c + dt_p k_calc (1 - f_c); radius from V'.

### 4.2 Oxygen response (evaluated at the cell's voxel, nearest voxel, no interpolation; p = rho there)

* Proliferation modulation m: 0 for p < 5; (p - 5)/(160 - 5) for 5 <= p < 160; 1 for p >= 160. The quiescent-to-proliferating transition rate is m / (8.5 * 60) per minute.
* Necrosis: deterministic. If p < 5 mmHg the cell becomes necrotic with certainty at the phenotype update; otherwise no necrosis.
* Apoptosis (background): rate 1/(7 * 24 * 60) per minute for every live cell.
  These are used only for live cells; a cell in a death stage does not use them.

### 4.3 Stages and transitions

Six stages; for each: the next stage, a duration (a rate-defined fixed time, or none), whether the cell divides when it leaves the stage, whether it is removed when it leaves, and the entry
action performed on arrival in the next stage.

| id | stage | next | duration | divides at exit | removed at exit | entry action of the next stage |
|---|---|---|---|---|---|---|
| 0 | live, Ki-67 negative (quiescent) | 1 | stochastic, rate from 4.2 | no | no | proliferation entry |
| 1 | live, Ki-67 positive, first part | 2 | 13 h | yes | no | none |
| 2 | live, Ki-67 positive, second part | 0 | 2.5 h | no | no | none |
| 3 | apoptotic | - | 8.6 h | no | yes | - |
| 4 | necrotic, swelling | 5 | until V >= V_r (no timer) | no | no | lysis entry |
| 5 | necrotic, lysed | - | 60 d | no | yes | - |

* Durations are stored as rates 1/D (per minute, float64) and compared as the reciprocal of the stored rate, i.e. the effective duration is fl(1 / fl(1 / D)) in minutes.
* **Advance rule** (applied to every cell at a phenotype update, after the volume update and the stochastic decisions of 4.4): the stage clock t_e increases by dt_p; a cell with a duration
  leaves its stage if t_e > duration - dt_p/2; a swelling cell leaves if its V is not below V_r; a cell in stage 0 leaves if its stochastic decision (4.4) is positive. A leaving cell
  that is flagged "removed at exit" is flagged for removal (and keeps its stage); otherwise its stage becomes the next stage, t_e restarts from 0 and the entry action runs. A leaving cell
  that is flagged "divides at exit" is also flagged for division (and moves to its next stage first).
* **Entry actions.** Proliferation: T_n and the cytoplasmic target double (the solid targets double; since the cytoplasmic target is derived, T_n is doubled). Apoptosis: phi = 0, T_n = 0, rho_cn = 0,
  k_c = 1/60, k_n = 0.35/60, k_f = 3/60, k_calc = 0, V_r = 2 V. Necrosis (swelling): phi = 1, T_n = 0, rho_cn = 0, k_c = 0.0032/60, k_n = 0.013/60, k_f = 0.67/60, k_calc = 0.0042/60, V_r = 2 V. Lysis:
  phi = 0, T_n = 0, k_c = 0.0032/60, k_n = 0.013/60, k_f = 0.05/60, k_calc = 0.0042/60, V_r = 9e99 V (rho_cn is unchanged). V is the volume at the moment of the entry action.
* Starting a death (4.4) sets the stage (3 or 4), t_e = 0, multiplies the uptake rate U by 0.1, and runs the apoptosis or necrosis entry action.

### 4.4 Phenotype update, in order

1. For every cell: the volume update (4.1) with dt_p.
2. For every live cell (stage 0, 1 or 2): evaluate p, the apoptosis decision (uniform deviate u_a < r_apop dt_p), then, only if not apoptotic, the necrosis decision (deterministic, p < 5),
   then, only if neither and the cell is in stage 0, the proliferation decision (u_q < r_q dt_p). The three deviates are independent (distinct streams) and drawn for every cell regardless of need.
3. Cells that start apoptosis or necrosis do so (4.3), then the advance rule is applied to all cells.
4. Division and removal (5) of the flagged cells; the uptake constants are refreshed (2).

### 4.5 Random numbers

Every random deviate is a pure function of (seed, stream s, phenotype-update counter c, cell identifier): u = (H >> 11) / 2^53 with H = M(H1 XOR M(id)) and H1 = M(seed XOR M(1000003 s + c)), where M is
the SplitMix64 finaliser (z += 0x9E3779B97F4A7C15; z = (z XOR z>>30) * 0xBF58476D1CE4E5B9; z = (z XOR z>>27) * 0x94D049BB133111EB; return z XOR z>>31; 64-bit unsigned wrap-around, logical shifts).
Streams: 1 apoptosis, 2 necrosis, 3 proliferation, 4 and 5 division direction. The counter c is
1 at the first phenotype update. A cell's decisions therefore do not depend on the order of the cells in memory.

## 5. Division and removal

* **Division** of a flagged parent with radius r (before halving) in unit direction e (uniform on the sphere: e_z = 2 u_4 - 1, azimuth 2 pi u_5, e_x, e_y = sqrt(1 - e_z^2)(cos, sin)): V, F, N_n, S_n, S_c,
  V_r and T_n of the parent are halved; the radius of the parent is recomputed from the halved volume;   the daughter is an exact copy of the (halved) parent (including the pressure value of the latest mechanics update, which is only observable until the next mechanics update) except that its previous velocity is zero.
  Positions: the daughter at x + r e, the parent at x - r e / 2. Daughters are appended after all existing cells, in the order of the ascending indices of their parents, with consecutive new identifiers.
  In the fp32 tier the new positions are rounded to float32. The new cells' voxel indices are evaluated at their new positions.
* **Removal** of a flagged cell deletes it; the remaining cells keep their relative order. Removal indices refer to the cell list before the daughters were appended.

## 6. Observables

cells, live (stages 0-2), apoptotic, necrotic (stages 4, 5), quiescent (stage 0), cycling (stages 1, 2), mean volume, mean radius, radius of gyration (root mean square distance to the centroid),
mean pressure (mean of the simple pressure from the latest mechanics update), mean and minimum oxygen over the whole field, cumulative divisions and removals.
