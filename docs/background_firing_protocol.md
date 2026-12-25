# Protocol: stop the runaway firing in the fly's brain

Written on 22 December 2026, before any candidate below was run.
Script: `experiment/background_firing.py`. Data: `data/background_firing.json`.

## What was found first

The [mouth taste](mouth_taste_protocol.md) results blamed the model's membrane noise. That is only
half of it. These runs did not look at the mouth or walking neurons.

1. **The noise starts the firing. It is not what keeps it going.** Without noise the brain is silent
   until its senses switch on. Then about 10,000 cells fire at around 100 Hz and go on firing after
   the senses are off again. The same happens with the equations of the published model (no noise, no
   graded cells) on this connectome.
2. **There are two loops.** Food smell, or food under the feet, sets off the antennal lobe and the
   Kenyon cells (9,800–11,200 cells). Touch, joint senses or sugar on the mouth set off the compass
   of the central complex and octopamine cells (2,400–2,800 cells). Light alone does not persist.

Others report the same: a [preprint](https://github.com/david44hello/paper_connectome-gain-stability)
traces runaway activity in the FlyWire brain to 30 lLN1_bc cells of the antennal lobe, and
[flybrain](https://github.com/dnz-c/flybrain) calls the unmodified model's response to smell
seizure-like. Neither is peer reviewed.

## What the model leaves out

- **Slow transmitters are treated as fast ones.** Dopamine, octopamine and serotonin act mainly
  through G protein-coupled receptors, which are slow. Here every one of their synapses excites
  its target within 2 ms, like acetylcholine.
- **Synapses never tire.** At the fly's receptor-to-projection-neuron synapse each spike leaves
  0.77 of the strength, which recovers with a time constant of 1006 ms (fast component;
  [Nagel, Hong and Wilson 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4289142)).

## Candidates

Every candidate has no membrane noise: the amplitude was assumed and the published model has none.
The gain stays at the published 0.275 mV per synapse.

| | Slow transmitters | Synapses tire | Cells tire |
|---|---|---|---|
| **A** | no fast effect | no | no |
| **B** | no fast effect | × 0.77 per spike, 1006 ms, all spiking cells (measured at one synapse, assumed for the rest) | no |
| **C** | no fast effect | × 0.75 per spike, 50 ms, all but sensory cells (flybrain's values, source not stated there) | no |
| **D** | no fast effect | as C | + 2 mV per spike, 100 ms, all but sensory cells (flybrain's values) |

"Slow transmitters" are cells labelled dopamine, octopamine or serotonin, and cells whose type name
starts with `OA-`. Cells with an unclear transmitter are left as they are.

## Rule

The candidates are tried in the order A, B, C, D. **The first one that passes every check goes into
the fly's home.** If none passes, the home stays as it is. No number is adjusted afterwards.

Runs start from rest with the model's usual scatter of ±1.5 mV. "Cells" means cells that are not sensory.

- **S1 It calms down.** 300–500 ms after 800 ms of resting senses end, fewer than 500 cells fire.
  The same after 300 ms of full food smell, of food under all feet, and of sugar on the mouth.
  (The limit is not zero because a real fly's compass stays active in the dark.)
- **S2 It is not a storm.** During resting senses fewer than 1% of cells fire above 100 Hz and
  fewer than 20% of Kenyon cells fire. In real flies about 5–10% answer a given odour.
- **S3 It is not dead.** Full food smell drives the DM1 projection neurons above 5 Hz.
- **S4 Sugar.** In a brain that has run for 800 ms with resting senses, sugar on the mouth at the
  home's own strength drives MN9 above 1 Hz in each of three seeds, and MN9 stays below 1 Hz without it.
- **S5 Bitter.** Bitter cells (LB1a–d, 100 Hz) lower the sugar response.
- **S6 Looming.** LC4 and LPLC2 at 100 Hz drive DNp01 above 1 Hz, and LC10a at 100 Hz drives it less.

S1–S3 use seed 1. S4–S6 use seeds 1–3, measured 100–400 ms after the stimulus begins.

**Walking plays no part in the choice** and is printed only for the candidate that was chosen.

## Test in living flies

Only for the chosen candidate, once, with newborns 11 and 12 in the home:

- **L1 Sugar:** the rule of the mouth taste protocol. MN9 above 1 Hz with the drop, below 1 Hz
  before and after it.
- **L2 Walking:** 2.4 s alone, with nothing driven. "Walks by itself" means a path of at least 1 mm.

Both results are reported whatever they are.

# Results, round 1 (22 December 2026)

**No candidate passed, so the home was not changed.** Rates are for seeds 1–3.

| | A | B | C | D |
|---|---|---|---|---|
| Cells still firing 300–500 ms after resting senses (S1, < 500) | 5,999 | **317** | 2,198 | 2,203 |
| S2 no storm, S3 not dead | S3 only | both | both | both |
| Sugar, MN9 (S4) | 10, 15, 0 Hz | 0, 1.7, 0 Hz | 12, 13, 17 Hz | 7, 8, 7 Hz |
| No sugar, MN9 (S4, < 1 Hz) | 0, 0, 0 Hz | 1.7, 0, 0 Hz | 0, 0, 1.7 Hz | 1.7, 3.3, 3.3 Hz |
| Sugar and bitter, MN9 (S5) | 0, 0, 0 Hz | 1.7, 0, 0 Hz | 0, 0, 1.7 Hz | 0, 0, 0 Hz |
| Looming, DNp01 (S6) | 259 Hz | 36 Hz | 200 Hz | 177 Hz |

- Taking away the false fast excitation (A) is enough for sugar to reach MN9 in a running brain in
  two seeds of three, but the storm stays.
- Only the measured tiring (B) ends the storm. What still fires is mostly motor neurons and ascending
  cells of the nerve cord, driven by graded cells, which do not tire in this model (post hoc).
- B almost loses the sugar reflex.

# Round 2: refit the strength for synapses that tire

Written after round 1 and before any run below.

The published 0.275 mV per synapse was chosen by its authors for synapses that never tire, so that
sugar drives MN9 properly. With B a cell firing at 100 Hz keeps only about 4% of its strength. The
same number cannot be right for both. So B is kept exactly as it is and the strength is refitted.

- **Grid:** 0.39, 0.55, 0.78, 1.10, 1.56 mV per synapse (steps of about √2 above 0.275).
- **Rule:** in rising order, the first value that passes S1–S6, unchanged from round 1.
- **Confirmation:** that value must pass S1–S6 again with fresh seeds (S1–S3 with seed 4, S4–S6
  with seeds 4–6). If it fails, the search stops and the home stays as it is.
- If it is confirmed it goes into the home, and L1 and L2 are run once as written above.
- Walking is still not looked at before that.

# Results, round 2 (22 December 2026)

**No strength passed, so the search stops here and the fly's home was not changed.** The tests in
living flies (L1, L2) were not run: they were only for a candidate that passed. Rates for seeds 1–3.

| mV per synapse | Cells still firing after resting senses | Sugar, MN9 | No sugar, MN9 | Looming, DNp01 | Failed |
|---|---:|---|---|---:|---|
| 0.39 | 375 | 1.7, 0, 0 Hz | 1.7, 1.7, 1.7 Hz | 42 Hz | S4, S5 |
| 0.55 | 3,870 | 0, 0, 0 Hz | 0, 5, 5 Hz | 33 Hz | S1, S4, S5 |
| 0.78 | 3,516 | 5, 3.3, 0 Hz | 3.3, 8.3, 13.3 Hz | 49 Hz | S1, S4, S5 |
| 1.10 | 5,985 | 5, 3.3, 6.7 Hz | 10, 21.7, 18.3 Hz | 43 Hz | S1, S4, S5 |
| 1.56 | 12,344 | 8.3, 20, 15 Hz | 21.7, 23.3, 30 Hz | 44 Hz | S1, S2, S4 |

With stronger synapses MN9 fires without sugar as much as with it, and the storm returns.

## What this shows

- One measured synapse cannot stand for all of them. Its tiring calms the brain, but it also wipes
  out the sugar reflex, and no single strength brings the reflex back.
- The published model passes the sugar test because it is asked in a silent brain. Asked in a
  brain that also sees, smells and feels its legs, it does not.
- Two wrong assumptions are now clear, though fixing them is not enough: the noise, and treating
  dopamine, octopamine and serotonin as fast excitation.
- What stays active under milder tiring (C) is mostly the antennal lobe: all 30 lLN1_bc cells, other
  local neurons and projection neurons (post hoc). That loop is the next thing to look at.

# Round 3: two wiring facts about the smell centre and the senses

Written on 24 December 2026, after rounds 1 and 2 and before any run below.

## The two facts

- **P. Sense cells fire at their far end.** Their spikes start in the antenna, mouth, eye or leg. The
  synapses they receive in the brain and nerve cord sit on their endings, where inhibition turns down
  what they release ([Olsen and Wilson 2008](https://doi.org/10.1038/nature06864) for smell). In this
  model those synapses act on the cell itself, so the brain can make a sense cell fire with nothing to sense.
  With P, synapses onto sense cells no longer move their membrane. Inhibition scales
  what each spike releases by 1 / (1 + x), where x is the inhibitory conductance over the leak, exactly
  as the model already computes it for every other cell. Excitation of the ending does nothing.
- **Q. Lateral excitation in the antennal lobe is electrical.** "Lateral excitation is mediated by
  electrical synapses from eLNs onto PNs", and it survives blocking chemical transmission
  ([Yaksi and Wilson 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2954501), abstract). With Q, the
  chemical synapses from excitatory local neurons (class ALLN) onto projection neurons (class
  ALPN) pass no current. The electrical ones are not in the connectome and are not added.

Neither has a free number. The full texts could not be read, only the abstracts and summaries, so no
measured size of the inhibition is used.

## Candidates, in this order

- **E:** A + P + Q. No tiring.
- **F:** C + P + Q. C was the closest in round 1: it kept the reflexes, and what stayed active was
  mostly the antennal lobe. Its tiring values have no stated source.

## Rule

S1–S6 as before, with one change made because of rounds 1 and 2: MN9 without sugar is measured over
1,000 ms instead of 300 ms. MN9 is two cells, so in 300 ms a single stray spike already reads 1.7 Hz and no
rate below 1 Hz except zero could be seen. The limit stays at 1 Hz.

- Fresh seeds: S1–S3 with seed 7, S4–S6 with seeds 7–9. The first candidate to pass is repeated
  with seeds 10–12. Only if it passes both times does it go into the home, and L1 and L2 are run once.
- If neither passes, the home stays as it is.
- P and Q are also run alone on top of C, after the decision, to see which one matters. That
  cannot change the decision.

# Results, round 3 (24 December 2026)

**Neither candidate passed, so the fly's home was not changed** and L1 and L2 were not run. F is the
closest so far. It fails two limits narrowly.

| Seeds 7–9 | E | F | Limit |
|---|---|---|---|
| Cells still firing after resting senses (S1) | 2,012 | 658 | < 500 |
| after food smell, feet on food, sugar (S1) | 1,963, 2,049, 1,889 | 732, 773, 563 | < 500 |
| Food smell, DM1 projection neurons (S3) | 0 Hz | 120 Hz | > 5 Hz |
| Sugar, MN9 (S4) | 0, 0, 0 Hz | 6.7, 6.7, 5.0 Hz | > 1 Hz |
| No sugar, MN9 (S4) | 0, 0, 0 Hz | 1.5, 1.5, 0.5 Hz | < 1 Hz |
| Sugar and bitter, MN9 (S5) | 0, 0, 0 Hz | 0, 0, 0 Hz | below sugar |
| Looming, DNp01 (S6) | 261 Hz | 197 Hz | > 1 Hz |

## Which fact mattered (run after the decision)

| Seeds 7–9 | Cells still firing after resting senses | Sugar, MN9 | No sugar, MN9 | Sugar and bitter, MN9 |
|---|---:|---|---|---|
| C | 2,088 | 11.7, 16.7, 13.3 Hz | 0.5, 2.5, 0.5 Hz | 0, 0, 0 Hz |
| C + P | 1,979 | 10.0, 8.3, 15.0 Hz | 2.5, 2.0, 1.5 Hz | 0, 0, 0 Hz |
| C + Q | 836 | 6.7, 10.0, 10.0 Hz | 0, 0, 1.0 Hz | 0, 0, 0 Hz |
| F = C + P + Q | 658 | 6.7, 6.7, 5.0 Hz | 1.5, 1.5, 0.5 Hz | 0, 0, 0 Hz |

- Q does most of the work: the chemical excitation of projection neurons, which the recordings speak
  against, held up most of what C left firing.
- With C and everything built on it, sugar drives MN9 in a brain that has its senses on, and bitter
  blocks it, in every seed tried (1–3 and 7–9). The published model does not do this here. C's
  tiring numbers still have no stated source, so this is a lead and not a result about real flies.
- What F leaves firing (post hoc): all 30 lLN1_bc cells and other local neurons of the antennal
  lobe, which excite each other, and motor neurons of the nerve cord.
