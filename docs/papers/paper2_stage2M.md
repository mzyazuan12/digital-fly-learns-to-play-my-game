# Paper 2, stage 2M: size-principle afferent efficacy

Results record for the stage pre-registered as amendment A10 of the [protocol](paper2_protocol.md), with the result frozen by A12. Run 22 December 2026.

## Question

In stage 2B-κ, leg feedback recruited large motor neurons as early as small ones, the opposite of real flies (Azevedo et al. 2020, eLife 9:e56754). Part of the cause is wiring: larger motor neurons receive more afferent synapses. If every contacted motor neuron receives the same total afferent current, does feedback recruit small motor neurons first, at a strength that has any effect?

## Method

- **Mechanism (ENGINEERED):** the afferents' synapses onto motor neuron j are scaled by 28 / n_j, where n_j is its number of afferent synapses. This changes 140 connections onto 44 motor neurons and creates none.
- **Calibration:** as stage 2B-κ. Replicates 960–1023, DN drive off, no body, walking-clip stimulus, 12 values of κ, 4 hair-plate cells: 3,072 runs, no failures.
- **Gate (A10):** the confirmatory test runs only if κ\*₂M exists, the label is "effective" or "mixed", and the order index is above 0 in all 4 cells.
- **Stimulus:** regenerated under macOS 27.3; it differs from A9's by at most 0.0009 Hz in motor-neuron rate (A11).

## Result: negative, gate not ready

| κ | C1 and C2 in all 4 cells | Median active MNs, left / right (range over cells) |
|---|---|---|
| 1 – 0.2 | no | 13–40 / 4–31 |
| 0.1 | no | 0–8.5 / 0 |
| 0.05 | no (protraction cells fail C1) | 0–1 / 0 |
| **≤ 0.03** | **yes** (100% of replicates) | 0 / 0 |

- **κ\*₂M = 0.03, "feedback ineffective".** At this strength no front-leg motor neuron is active in any replicate.
- **Recruitment is not size-ordered.** The order index should be positive:

| Hair-plate cell | Stage 2B-κ | Stage 2M |
|---|---:|---:|
| protraction–flexion | −0.21 | −0.13 |
| protraction–extension | −0.15 | −0.15 |
| retraction–flexion | −0.23 | −0.05 |
| retraction–extension | −0.26 | −0.11 |

Under A10 the confirmatory test was therefore not run. Neither were the descriptive scan and the permuted-factor control. This stage makes no statement about leg alternation or coupling.

## Post hoc: where the wrong order comes from

Not pre-registered, and it changes no verdict. The order index was split by how afferents reach each motor neuron (`experiment/paper2_stage2M_posthoc.py`, `docs/papers/data/stage2M_posthoc_order.json`):

| Motor neurons | Stage 2B-κ (4 cells) | Stage 2M (4 cells) |
|---|---|---|
| Contacted directly (44) | +0.06, +0.22, −0.01, −0.08 | +0.15, +0.09, +0.26, +0.14 |
| Reached only through interneurons (85) | −0.27, −0.23, −0.20, −0.15 | −0.27, −0.23, −0.20, −0.15 |

- Equal current makes the order positive in all 4 cells for directly contacted motor neurons. The effect is weak, and it falls in one cell.
- The indirect group is unchanged. It carries the remaining wrong order.

## Interpretation

Correcting the direct sensory synapses is not enough. Two-thirds of the front-leg motor neurons are reached only through interneurons, and there larger motor neurons are still recruited earlier. A further rescaling of direct afferent synapses cannot change that. The next mechanism has to act on premotor interneurons, on the motor neurons' own excitability, or on both, and needs its own derivation and pre-registration.

## Limitations

- The rule cannot create contacts: no smallest-tercile motor neuron on the right leg is contacted directly.
- Azevedo et al. recorded tibia motor neurons under femoral chordotonal stimulation. Their constraint is applied here to all front-leg motor neurons and channels.
- r\* = 100 Hz is an assumption, and size stands in for motor-neuron speed class.
- The order index covers only motor neurons recruited on the grid (70–75 of 129).
