# virtual Drosophila

One persistent embodied fruit fly. MaleCNS v1.0 is the nervous-system
topology. FlyBody (Turaga lab, via FlyGym 2.x) is the body. MuJoCo is the
physics. Games are **experiments** you can later run on the same individual.
They are not the fly.

**Where this is going:** first a fly whose behavior comes from its neurons,
living in its [home](#the-flys-home) on your Mac. Then, as the long-term
experiment, the Roblox game *The Final Word*, learned through its own senses and
rewards rather than programmed. That replaces the earlier plan to teach it
Shiritori. A fly-sized brain may learn to approach, avoid and associate; nobody
has shown one following a word game's rules.

**Primary objective:** measure how much autonomous organism-level behavior
can emerge from an embodied model grounded in the real Drosophila nervous
system. Looking alive is not the metric. A hard-coded random-walk fly can
look more alive than a scientifically grounded one.

**Birth** means: instantiate a new persistent digital individual from
measured anatomy, initialize uncertain physiology explicitly, and let
neural, bodily and learned state evolve through experience. MaleCNS is a
chemically fixed EM reconstruction. It does not contain the specimen's
live mind, and this project does not claim to resurrect it.

```text
environment → biological receptors → MaleCNS brain + VNC
          → premotor / motor neurons → (today: FlyGym CPG)
          → FlyBody → MuJoCo → senses
```

There is no `world.reward` in autonomous mode. Metabolic state changes
neuromodulators; neuromodulators change identified circuits; they do not
call `find_food()` or `walk()`.

Default path: **no walking-bout timer, no walking_drive fallback, no
scripted groom/flight scheduler.** Those remain behind `FLY_LEGACY_SCAFFOLD=1`
for comparison only.

```sh
python birth_fly.py --individual fly_001
python -m sim3d.serve --connectome malecns
# http://127.0.0.1:8765/       organism (brain + body + Shiritori)
# http://127.0.0.1:8765/gait   physics lab, manual gait commands
# http://127.0.0.1:8765/desk   Shiritori desk
```

**Status (November 2026):** the neural foundation for walking is validated.
On the authors' exact 4,310-neuron MaleCNS network, DNg100_R (10056) at the
published drive (I = 400) produces an 11.5 Hz leg-motor rhythm through the
identified CPG in 1,024 of 1,024 networks, matching Pugliese et al.'s own
archived runs parameter-for-parameter and trace-for-trace. See
[Paper 1](docs/papers/paper1_neural_foundation.md). Open problems before
the rhythm can drive FlyBody: swing/stance phase and leg-to-leg coupling.

**Paper 2 so far (December 2026):** three pre-registered attempts to get
coordinated legs from sensory feedback are negative:
[2B](docs/papers/paper2_stage2B.md), [2B-κ](docs/papers/paper2_stage2Bk.md)
and [2M](docs/papers/paper2_stage2M.md), which stopped at its calibration
gate. Feedback in the model recruits the
wrong motor neurons first, now traced mostly to the interneuron pathway.

First experiment: DNp09 current should initiate walking through the CPG;
silencing DNp09 should stop it. If spontaneous walking does not emerge
without a timer, that is a result.

Next experiment: keep DNp09, and ask whether DNg100 / DNb08 / oDN1 and
the published VNC walking CPG (E1=IN17A001, E2=INXXX466, I1=IN16B036,
E5=INXXX464) exist and whether **sustained DNg100 current** produces
per-leg E1/E2/inhibition/MN oscillations. Joints still use FlyGym in
`MODE_ENGINEERED_CPG`. `MODE_NEURAL_CPG` records that motif and does not
actuate FlyBody yet.

```sh
.venv/bin/python -m pytest tests/test_neural_walk.py tests/test_walking_dn_investigator.py tests/test_dng100_cpg_rhythm.py tests/test_roi_innervation.py -q
.venv/bin/python scripts/cache_malecns_roi_innervation.py
.venv/bin/python -m experiment.dng100_cpg_rhythm --connectome malecns --stim left_vnc
```

Authors' MANC rate-ODE (conda `vnc-sim`, their Hydra entrypoint, not a reimplementation):

```sh
python src/run_hydra.py experiment=DNg100_Stim experiment.n_replicates=128 experiment.batch_size=16 paths=mac
```

## The fly's home

```sh
.venv/bin/python -m sim3d.home --open     # or double-click "Fly Home.command"
```

![The fly standing in its home with a sugar drop at its mouth, beside its live nervous system](docs/images/fly-home-sugar.jpg)

![The fly walking while its DNp09 walking neurons are driven](docs/images/fly-home-walking.jpg)

A 90 × 64 mm glass terrarium with food, water, stones and a twig, all part of the
physics. One individual (`individuals/home_fly`) lives there and is saved every
15 seconds, so it carries on where it stopped. You can move the food, switch
the light, touch the fly, offer it sugar, or activate its DNp09 walking neurons.
If it walks into something and tips over, you can turn it over. Every moving line
and number on the page is a value from the running simulation.

- **From the connectome:** which of the 166,700 neurons connect, and which cells
  sense light, food odor, taste, touch and leg stretch.
- **Assumed:** how each neuron behaves, and how strong each sense is.
- **Engineered:** the leg movements (FlyGym's controller). The brain decides
  whether to walk, turn or back up; it does not yet move the legs itself.
- **Off:** learning. Food is not a reward here yet.

Left alone it stands still, because the model over-inhibits its walking neurons.
Limiting how far inhibition can push a cell did not change that, and neither did
[tuning the synapses on the sugar reflex](docs/brain_tuning_protocol.md). No timer
hides it. You can hold a sugar drop to its mouth: its taste cells fire, but the
model's background activity [drowns the reflex](docs/mouth_taste_protocol.md) before it
reaches the mouth's motor neuron. Once its senses are on, about 10,000 cells keep each
other firing; [four fixes were tested](docs/background_firing_protocol.md) and none passed.
If it falls over it cannot right itself, and it cannot fly: both need its own nerve cord to
move its muscles, and neither will be scripted. Looming cells do fire the escape neuron. It runs at about 8–12% of
real time on an M1 Pro.

How this compares with other groups: [docs/prior-work.md](docs/prior-work.md).

## Body (optional)

The anatomically detailed body is FlyGym 2.x `FlyBody`. There is no
decorative-mesh fallback for walking. Mock unicycle trajectories are not
FlyBody results. The HybridTurningController is an engineered VNC/muscle
surrogate (`MODE_ENGINEERED_CPG`), not recovered motor circuitry.
`MODE_HYBRID_VNC`, `MODE_NEURAL_CPG`, and `MODE_NEURAL_MOTOR` exist so we
can replace FlyGym CPG outputs with identified VNC rhythm and then
motor-neuron activity without doing it all at once. `MODE_NEURAL_CPG`
does not move joints yet.

## MaleCNS files

Three official files (already in this checkout, or download from
https://male-cns.janelia.org/download/):

```
connectome-weights-male-cns-v1.0-minconf-0.5.feather
body-annotations-male-cns-v1.0-minconf-0.5.feather
body-neurotransmitters-male-cns-v1.0.feather
```

Synapse XYZ tables and SWC skeletons are optional and gitignored:

```
python scripts/download_malecns_anatomy.py
```

Do not download raw EM imagery for runtime simulation.

```sh
python -m training.milestone1   # load the full graph, one stimulation window
```

## Tests

```sh
python -m pytest tests -q --ignore=tests/test_connectome_full.py
python -m pytest tests/test_connectome_full.py -m full
```

## Layout

```
organism/     VirtualFly, birth, neuromodulation, MotorBridge, body
worlds/       home terrarium, living room, arena, stimulus, Shiritori workstation
flybrain/     MaleCNS loader, mixed LIF/graded dynamics, mushroom body
shiritori/    game rules used by an experiment / old letter curriculum
training/     letter-grid curriculum (does not bypass organism persistence)
sim3d/        the fly's home (port 8766); organism view at / and gait lab at /gait (port 8765)
tests/
ASSUMPTIONS.md
```

## Honesty

- The connectome is real. Membrane constants are not.
- Identified DN types (DNp09, DNg100, DNa02, …) are resolved from the
  official annotation feather `bodyId` column. MaleCNS DNg100 is
  `type == DNg100` (two neurons). Pugliese's MANC DNg100 is a different
  specimen (`source_body_id` 10093). Mapping their rates onto the walking
  CPG is engineered. The published VNC walking CPG is traced, not executed.
- VNC premotor cells use graded/rate dynamics by literature, not because
  MaleCNS measured that for each cell.
- Learning is KC→MBON, not a global reward rule on every synapse.
- The miniature CI graph uses the same type names with mostly random
  extra edges. It is **not** wired for phototaxis.
- No internal variable is labeled consciousness.
- See `ASSUMPTIONS.md`.
