# Paper 2 protocol: where does leg coordination come from?

Pre-registered 11 November 2026, before any Paper 2 experiment was run. Changes after this date are listed under [Amendments](#amendments) with their reason; the original text is not edited.

## Background

Paper 1 established that DNg100 drive on the male CNS front-leg network produces an ~11.5 Hz motor rhythm through the E1/E2 CPG, but:

1. **Within a leg**, coxa-stance motor neurons lead coxa-swing by ~0.16 cycle (circular mean 0.84 cycles, R = 0.94) instead of alternating.
2. **Between legs**, the left and right front-leg rhythms run at different frequencies with no consistent phase relation.

Pugliese et al. report the same on MANC. Within each leg there is "a consistent phase offset between antagonistic muscles". Between legs, "phase coupling was absent across the six leg CPGs in the full connectome simulation" (23,532 neurons). Their conclusion: DNg100 drive alone "is sufficient to generate within-leg motor coordination but not realistic interleg coordination", and "proprioceptive feedback, biomechanical coupling, or other neural pathways may be necessary". They name coupling the VNC simulation to a physics body model as the way to test this. That test is the subject of Paper 2.

## Question

Does closing the loop through a physical body (motor neurons → leg joints → physics → proprioceptors → the same connectome) produce (a) swing/stance alternation within a leg and (b) consistent phase coupling between legs, where the open-loop connectome produces neither?

## Stages

| Stage | Network | Body | Purpose |
|---|---|---|---|
| 2A | Full MANC VNC, 23,532 neurons, bilateral DNg100 | none | Reproduce the authors' open-loop negative result in our implementation at full scale; validate against their archived run if available |
| 2B | MaleCNS front-leg network (4,310) | FlyBody front legs, other legs passive or held | Build and validate the motor-neuron → joint bridge and proprioceptor → sensory-neuron feedback; within-leg test (a) |
| 2C | Six-leg network (full MANC VNC; full MaleCNS VNC once neuron sizes are available) | Full FlyBody on flat ground | Between-leg test (b) |

## Conditions (2B and 2C)

| Condition | Description |
|---|---|
| **open loop** | Same network and drive; body passive (or absent); sensory neurons receive no input |
| **closed loop** | Proprioceptors of each leg are driven by that leg's own joint state and load from the physics |
| **mismatched feedback** (control) | Each leg's proprioceptors are driven by a *different* leg's signals (fixed derangement) |
| **scrambled-timing feedback** (control) | Same feedback signals with their phases randomized (Fourier phase-scrambled, power spectrum kept) |
| **deafferented body** (control) | Body moves under neural command; all proprioceptor inputs set to zero |

The prediction "body feedback produces coordination" is supported only if closed loop shows the effect and all three controls do not.

## Read-outs (fixed now)

- **Within-leg phase:** cross-correlation-peak lag of coxa-stance (remotor) relative to coxa-swing (promotor) mean z-scored motor-neuron traces, in cycles, after a 250 ms transient. Summarised by the circular mean and resultant length *R* across replicates.
- **Between-leg phase:** the same lag between corresponding motor modules (coxa swing) of each leg pair, plus a within-run phase-locking value (PLV) from Hilbert phases of the band-passed (±3 Hz around the run's rhythm frequency) traces.
- **Null for between-leg phase:** the authors' method: pair each replicate's leg *i* with leg *j* from a different, randomly chosen replicate.
- **Tripod index (2C only):** fraction of cycles in which the two tripods (L1, R2, L3 and R1, L2, R3) are each internally in phase within ±0.125 cycle and in antiphase with each other within ±0.125 cycle.

## Pass criteria (fixed now)

- **(a) Within-leg alternation:** circular mean of remotor-vs-promotor lag in [0.375, 0.625] cycles, *R* ≥ 0.8, across ≥ 64 replicates.
- **(b) Between-leg coupling** for a leg pair: *R* ≥ 0.8 across replicates **and** above the 99th percentile of *R* under the cross-replicate null, **and** median within-run PLV ≥ 0.8.
- **Tripod coordination (2C):** median tripod index ≥ 0.5 and above the 99th percentile of the cross-replicate null.

A result is reported as positive only if it passes in closed loop and fails in every control. Partial results (for example coupling of contralateral but not ipsilateral pairs) are reported as such.

## Rules that cannot be changed after seeing results

1. **No neural tuning toward coordination.** Rate-model parameters, connectome weights, size normalization and stimulus amplitude stay at the values validated in Paper 1. No parameter is adjusted after measuring phase or coupling.
2. **Bridge gains are fixed by an independent criterion.** The motor-neuron → joint gains and the joint-state → proprioceptor gains are set once to make joint angle ranges and sensory firing rates fall within published ranges for walking flies. They are then frozen and committed before any coordination read-out is computed.
3. **Every replicate is kept.** Failed, unstable or non-rhythmic runs are reported, not dropped.
4. **Engineered parts are labelled.** Anything that is not connectome or published physiology (muscle model, joint mapping, sensor transduction) is marked `ENGINEERED` in code and in the paper, with the alternatives tried.

## Open dependencies

- Authors' archived full-MANC DNg100 run (Zenodo 22260924, `DNg100_Stim_fullManc.zip`, 2.0 GB) for the 2A trace-level check. Needs the owner's OK to download.
- MaleCNS neuPrint `size` for all VNC neurons, for a six-leg MaleCNS network. Needs a neuPrint API token.
- Motor-module → FlyBody joint mapping: coverage is partial in `data/motor_neuron_muscle_map.json`; 2B starts with the coxa (swing/stance) and femur/trochanter modules, which carry the Paper 1 phase result.

## Amendments

**A1 (12 November 2026), before any closed-loop run.** Adopted from the stage 2B design, §10 ([paper2_stage2B_design.md](paper2_stage2B_design.md)). The owner chose bilateral drive.

1. **2B drive:** both DNg100 (MaleCNS 10045 + 10056, I = 400 each, Paper 1 §5.7 arm). The primary within-leg read-out is T1L. Bridge construction and validation use DNg100_R alone.
2. **2B body:** FlyGym 2.1 FlyBody, tethered, legs in air. Both front legs are under the bridge; the other four legs are held by position servos at the neutral pose.
3. **2B mismatched control:** the left and right front-leg feedback signals are swapped.
4. **Deafferented equals open loop in 2B,** because there is no other body-to-network path. Both are run, and their bit-identity is a pipeline test.
5. **Hair-plate tuning direction:** taken from a verified published source if one is found before the gains are frozen. Otherwise all four direction combinations are run and reported, with none designated primary.
6. **Frozen bridge:** the runner refuses to start unless the SHA-256 of `data/paper2/stage2B_bridge_frozen.json` matches the hash quoted in a later amendment, committed before any coordination read-out.
7. **Accepted in advance:** afferent synapses keep the network-wide 0.03 weight per synapse (rule 1). A positive result may therefore be reflex-dominated (strong hair-plate input to the coxa-stance motor neurons). If the design's F-checks show that, it will be reported as reflex-driven alternation, not as re-phasing of the CPG.

**A2 (12 November 2026), gate G1 reference.** G1, as specified in the design (§2.3), failed on 3 of 16 replicates. Min per-neuron r was 0.9963, 0.9986 and 0.9990 against the 0.999 bar. Active sets, motor-neuron sets, frequency and swing/stance lag were identical in all 16. The failing neurons are almost flat after 250 ms (s.d. ≈ 0.0006 Hz). Against a tighter RK45 reference (rtol 1e-9, atol 1e-11), the stepper at h = 0.1 ms gives r = 0.99985, and r = 0.99999 at h = 0.025 ms. The original-tolerance reference itself correlates with the tighter one at only 0.9977, so the error was in the reference. The gate now compares against the tighter reference with the same 0.999 bar. The failed run is kept at `outputs/paper2_gate_g1_20261112`. The same check exposed a timing bug in the stepper: drive onset drifted by one step through accumulated `t += h`, and the RK4 sub-stages sampled the onset inside a step. The stepper now holds all inputs (DN drive and sensory current) constant over each step and computes time as k·h. With that fix, G1 passes on all 16 replicates: min r = 0.9999998, identical active and motor-neuron sets, identical frequency and swing/stance lag (`outputs/paper2_gate_g1_final_20261112`).

**A3 (12 November 2026), step-3 body gate.** The design's step-3 check (replaying the bundled walking clip on FlyBody's front legs with RMS < 0.05 rad) fails: per-DOF RMS is 0.07–0.25 rad, mostly from the servos' own ~10 ms lag (damping / (stiffness + kp) ≈ 12 ms). The clip conversion was verified separately against FlyGym's shipped FlyBody step file, to 1e-6. Replacement gate: the measured transfer function of every front-leg DOF is recorded in `data/paper2/stage2B_body_transfer.json` and reproduced by a live run. The failing test stays in the suite as a strict expected failure. At 11.5 Hz the measured values are: position servo gain 0.74 and lag 41.6° (coxa, trochanter–femur), 0.80 / 35° (tibia), 0.48 / 60.5° (tarsus1); torque 0.014 rad per unit, ~89°. These supersede the design's §3.2 probe values (0.76 / 40°, 0.012 / 94°), which were taken while the leg was still drifting. Sensory normalisation (design §5.2) uses the clip's own angles and velocities, not the lagged replay. No coordination read-out has been computed.

**A4 (12 November 2026), steps 4–5, before any closed-loop run.**
1. **Pooled left/right normalisation.** The single walking clip's two front legs differ (coxa-pitch median 0.47 rad left, 0.19 right), which would put the left and right hair-plate onsets 0.3–0.4 rad apart. FlyBody is mirror-symmetric, and the mismatched control requires both legs' signals on one scale. Sensory thresholds and the step-7 motor offsets are therefore computed from left and right clip frames pooled, not per leg.
2. **Recorded engineering facts, not changed:**
   - Coxa pitch is mainly protraction: the claw moves forward in 84–87% of clip frames, and also up. The ≥ 0.8 check in the step-4 test was set after these numbers were seen, and the test says so.
   - In FlyMimic, the sternal adductor (one neuron per leg, labelled coxa swing) retracts, and the trochanter extensor's net torque flexes. Both keep their wTable labels in the primary table, and the disagreement is reported.
   - Two mappings are guesses: tarsus depressor → tibia–tarsus flexion, and femur reductor → backward femur roll. The second receives 108 hair-plate synapses and is a named sensitivity point.

**A5 (12 November 2026), step-7 calibration rule. No coordination read-out had been computed.** The first full calibration (replicates 960–1023, deafferented) passed 7 of 8 criteria. It failed right trochanter–femur pitch: mean error +0.233 rad against ±0.1. Under DNg100_L, that leg's femur-flex drive is sparse (mean 0.31 Hz). Centring on the mean drive parks the joint at its range limit whenever the drive is near zero. Changes:
1. Every joint channel is centred on the **median** drive instead of the mean. The rule is applied to all channels, not only the failing one. Acceptance criteria are unchanged.
2. The upper sensory target rate for robustness arm R2 is **150 Hz**. The design's 200 Hz equals the nominal firing-rate cap, where the transduction gain diverges.
3. The scrambled-timing surrogate phase-randomises the body-state channels before transduction, as design §6.2 specifies.

The failed frozen file is kept at `data/paper2/failed/stage2B_bridge_frozen.FAILED_mean_centring.json`.

**A6 (12 November 2026), step-7 correction limit. No coordination read-out had been computed.** The A5 calibration passed 7 of 8 criteria. Right trochanter–femur pitch failed on range only: 0.793 against the 0.80 floor. Its range ratio was still rising across corrections (0.28, 0.53, 0.70, 0.79) when the 3-correction limit stopped it, so the procedure had not converged. The limit is raised to 8 correction rounds, and the criteria are unchanged. If the rerun still fails, the bridge is frozen with status "failed" and the failure is reported as a limitation. There is no further change to the calibration. The A5 failed file is kept at `data/paper2/failed/stage2B_bridge_frozen.FAILED_median_3rounds.json` (SHA-256 7d123d04…a7fec5).

**A7 (12 November 2026), bridge frozen. No coordination read-out has been computed.** The A6 calibration ran 8 correction rounds (replicates 960–1023, 5 min 11 s). It passed 7 of 8 criteria:

| Joint | Mean error | Range ratio | Result |
|---|---|---|---|
| Left coxa pitch | +0.000 | 1.000 | pass |
| Left trochanter–femur pitch | +0.015 | 0.977 | pass |
| Right coxa pitch | +0.031 | 0.960 | pass |
| Right trochanter–femur pitch | **+0.132** | 0.894 | **fail (mean)** |

On the sparsely driven right femur, extra rounds traded range error for mean error. As A6 requires, the bridge is frozen with status "failed" and nothing further is changed. The failure is a stated limitation: the right femur rests ~0.13 rad more extended than the clip's mean. This affects the right leg and, through the L/R swap, the mismatched control. All four left-leg (primary read-out) criteria pass.

**Frozen bridge:** `data/paper2/stage2B_bridge_frozen.json`, SHA-256 `91bc54c33dd1c1e60199ece5f6a0c17f947393dc9022963e4d221b6d456fac25`. Step-9 runs must refuse any other hash.

**A8 (12 November 2026), stage 2B-κ: sensory synaptic efficacy. Pre-registered after the stage 2B negative result and before any κ run.**

*Why.* Stage 2B found that afferent synapses at the central scale (0.03 per synapse) latch or disrupt the CPG ([paper2_stage2B.md](paper2_stage2B.md)). The connectome gives sensory synapse counts but not their efficacy. The literature check ([paper2_sensory_efficacy_literature.md](paper2_sensory_efficacy_literature.md)) found one usable Drosophila constraint: leg feedback evokes PSPs in leg motor neurons that "typically failed to elicit spikes", fast motor neurons never fired from feedback, and PSPs were largest in slow motor neurons (Azevedo et al. 2020, eLife 9:e56754). No Drosophila proprioceptor spike rates are published, so r\* = 100 Hz remains an assumption.

*New parameter (ENGINEERED).* One multiplier κ on the outgoing synapses of the 31 included afferents (columns of the post × pre matrix). Central synapses, the frozen motor bridge (A7) and the transduction are unchanged.

*κ is fixed by an independent criterion, before any coordination read-out.* Set-up: calibration replicates 960–1023; DN drive off; body not simulated. Afferents are driven by the transduction of the recorded walking clip's own joint angles and velocities, looped for 2 s on both front legs, at r\* = 100 Hz, in each of the 4 hair-plate cells. A motor neuron is *active* if its rate exceeds 1 Hz after 250 ms. Motor-neuron size terciles (wTable `size`, per leg) stand in for slow, intermediate and fast (size principle).

- C1: no motor neuron in the largest-size tercile is active.
- C2: at most one third of each leg's motor neurons are active.

Both must hold in ≥ 95% of calibration replicates, in all 4 cells. κ\* is the largest κ on the grid {1, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.003, 0.001} meeting C1 and C2. Also recorded: whether at κ\* at least one smallest-tercile motor neuron is active in ≥ 50% of replicates (feedback is effective). If none is, the test still runs and κ\* is labelled "feedback ineffective". κ\* and the full calibration table are written to `data/paper2/stage2Bk_kappa_frozen.json`, and its SHA-256 is committed in an amendment before any test run.

*Test (confirmatory).* As stage 2B primary (A1–A7: bilateral DNg100, position actuation, r\* = 100 Hz, 4 hair-plate cells, replicates 0–63, five conditions), with κ = κ\*. Same read-outs, pass rules and positive-verdict rule (`experiment/paper2_stage2B_readout.py`, unchanged).

*Scan (descriptive only).* Closed loop and its controls at every grid κ, on replicates 0–15, reported in full as curves. No positive claim may rest on a κ other than κ\*.

**A9 (15 November 2026), κ\* frozen. No coordination read-out has been computed.** The A8 calibration ran 3,072 network runs (12 κ × 4 hair-plate cells × replicates 960–1023; 0 failed, 0 non-finite; 2 h 8 min). The criteria were applied exactly as pre-registered:

- κ ≥ 0.03: feedback alone activates largest-tercile (fast-proxy) motor neurons in at least some cells. At κ = 0.03 and 0.05, C1 holds in the two retraction cells but in only 20–22% (κ 0.03) or 0% (κ 0.05) of protraction-cell replicates.
- κ ≤ 0.02: C1 and C2 hold in 100% of replicates in all 4 cells.
- **κ\* = 0.02.** Effectiveness: at κ\*, no smallest-tercile motor neuron is active in any replicate of any cell. The label is **"feedback ineffective"**; per A8 the test still runs.
- Recorded observation: on this grid there is no κ at which afferent drive alone activates small (slow-proxy) motor neurons while sparing the largest. At κ = 0.1 the protraction cells activate smallest-tercile motor neurons in 72–94% of replicates, but largest-tercile ones too. The model does not reproduce size-ordered recruitment by feedback (Azevedo et al. 2020) at any single sensory scale.

**κ-frozen file:** `data/paper2/stage2Bk_kappa_frozen.json`, SHA-256 `0e59ac6b5be3f729b7e3560aa13395bb27311d42ac7dc93fac5be8bc92e0160a`. The κ runner refuses any other hash.

**A10 (19 November 2026), stage 2M: size-principle afferent efficacy. Pre-registered after the stage 2B-κ negative result and before any stage 2M run.**

*Why.* Stage 2B-κ found no single sensory scale at which afferent drive recruits small motor neurons while sparing large ones (A9). In the connectome, the included afferents contact 18 of 22 largest-tercile left motor neurons but only 5 of 23 smallest, and 0 of 21 smallest on the right. Synapse counts rise with motor-neuron size (log–log slope 0.74 left, 1.22 right), which cancels the rate model's own size scaling. In the A9 calibration, the first motor neurons recruited were largest-tercile coxa-stance neurons with 118–302 afferent synapses, and the recruitment-order index (Spearman of size against recruitment κ) was −0.15 to −0.26. Azevedo et al. 2020 (eLife 9:e56754) found the opposite order in flies: feedback PSPs are largest in slow motor neurons, and fast motor neurons are never driven to spike by feedback.

*Mechanism (ENGINEERED).*
- For each front-leg motor neuron j with n_j > 0 synapses from the 31 included afferents, the afferents' synapses onto j are multiplied by f_j = n_ref / n_j, with n_ref = 28 (the median over the 44 contacted motor neurons). Every contacted motor neuron therefore receives the same total afferent weight, 0.03 · κ · 28.
- κ multiplies all outgoing afferent synapses, as in A8.
- This changes 140 entries of the post × pre matrix (afferent columns × motor-neuron rows) and creates none.
- Central synapses, afferent → interneuron synapses (beyond κ), the frozen bridge (A7), the transduction and the read-out are unchanged.
- With f ≡ 1 the network equals the A8 κ network.

*κ\*₂M is fixed by an independent criterion before any coordination read-out.*
- Set-up and grid are exactly as A8: replicates 960–1023, DN drive off, no body, walking-clip stimulus (SHA-256 `c6ede5aa…` as in A9), r\* = 100 Hz, 4 hair-plate cells, κ ∈ {1, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.003, 0.001}.
- Criteria C1 and C2 are as A8, and κ\*₂M is the largest grid κ meeting both in ≥ 95% of replicates in all 4 cells.
- Recorded at κ\*₂M: the A8 effectiveness label.
- Recorded over the grid, per cell: the order index O_c. κ_rec,j is the smallest grid κ at which motor neuron j is active in ≥ 50% of replicates, and O_c = Spearman(s_j, κ_rec,j) over motor neurons recruited on the grid. The recruitment is "size-ordered" if O_c > 0 in all 4 cells, each with ≥ 10 recruited motor neurons.
- The confirmatory test runs only if κ\*₂M exists, the effectiveness label is "effective" or "mixed", and the recruitment is size-ordered. Otherwise the calibration is the stage's reported result.
- κ\*₂M, the factor table and the full calibration table are written to `data/paper2/stage2M_frozen.json`. Its SHA-256 is committed in an amendment before any test run.

*Test (confirmatory).* As A8's test (A1–A7: bilateral DNg100, position actuation, r\* = 100 Hz, 4 hair-plate cells, replicates 0–63, five conditions), with the stage 2M network at κ\*₂M. Read-outs, pass rules and the positive-verdict rule are unchanged (`experiment/paper2_stage2B_readout.py`, SHA-256 `9765fd82…`). A pass is described according to checks F1, F2 and F15–F20 of the stage 2M design.

*Descriptive only.*
- The κ scan: closed loop, scrambled and mismatched at every grid κ, replicates 0–15.
- A size-specificity control: f permuted within each leg, 4 fixed seeds, closed loop at κ\*₂M, replicates 0–15.
- No positive claim may rest on a κ other than κ\*₂M or on permuted factors.

*Accepted in advance.* The rule cannot create contacts, so right-leg smallest-tercile motor neurons cannot be recruited directly. Recruitment through interneurons stays scaled by κ alone. Azevedo et al. recorded tibia motor neurons under femoral chordotonal stimulation; as in A8, their constraint is applied to all front-leg motor neurons and afferent channels.

*Owner decisions on design §12 (19 November 2026).* Equal-current form; multiplier allowed above 1 (no cap); confirmatory test gated as stated above; Azevedo constraint applied to all motor neurons and channels as in A8; candidate (b), 9A presynaptic gating, deferred to a later stage that first separates claw and hook afferents; the stage is named 2M.

**A11 (22 December 2026), stage 2M: regenerated calibration stimulus. Recorded before any stage 2M run.**

- *What happened.* A10 fixes the calibration stimulus by its A9 SHA-256 (`c6ede5aa…`). On 22 December the runner regenerated it as `53af2ed3…` and refused to start. No stage 2M run had completed: the attempt of 19 November stopped after building the stimulus (then still `c6ede5aa…`) and wrote no result.
- *Likely cause.* The code, input tables and package versions (FlyGym 2.1.0, MuJoCo 3.9.0, NumPy 2.5.3, SciPy 1.18.1) equal those frozen with A9, and thread settings make no difference. macOS was updated to 27.3 on 19 December 2026. A changed system maths library is the likely cause; this was not proven, because A9 stored only the hash and not the array.
- *Size of the change.* 48 A8 calibration runs (6 κ–cell pairs × replicates 960–967) were repeated with the regenerated stimulus and compared with A9's saved motor-neuron maxima (6,192 values). The largest difference is 0.0009 Hz (at κ = 1, rates up to 220 Hz) and at most 1 × 10⁻⁹ Hz for κ ≤ 0.1. No active/silent label changes. Script: `experiment/paper2_stage2M_stimulus_check.py`; output: `data/paper2/stage2M_stimulus_check.json`.
- *Decision.* The runner accepts exactly these two hashes, and records which one was used. The stimulus array is now saved with the audit file. Criteria, grid, replicates, network and gate are unchanged.
- *Implementation note.* The calibration integrates replicates in batches and skips exactly-silent neurons (`flybrain/rate_stepper_batch.py`). This is bit-identical to the single-replicate RK4 stepper named in A8 (`tests/test_rate_stepper_batch.py`).

**A12 (22 December 2026), stage 2M: calibration result. The gate is not ready, so no stage 2M test is run.**

- *Frozen file.* `data/paper2/stage2M_frozen.json`, SHA-256 `84b35b429ddfc9d8436c4b7ad6dd1a191285406e9e43afff10ab52adef3282a9`. All 3,072 runs completed; none failed or gave a non-finite rate. Stimulus `53af2ed3…` (A11).
- *Result.* κ\*₂M = 0.03, label "feedback ineffective". The order index is negative in all 4 cells (−0.05 to −0.15), so recruitment is not size-ordered.
- *Consequence under A10.* Both the label and the order condition fail. The confirmatory arm is not run, and the calibration is the stage's reported result. The descriptive scan and the permuted-factor control were not run either.
- *Record.* [paper2_stage2M.md](paper2_stage2M.md).
