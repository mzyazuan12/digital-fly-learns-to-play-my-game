<div align="center">

<img src="docs/images/logo.svg" alt="Virtual Drosophila logo: a white fruit fly on a black disc" width="200">

# Virtual Drosophila

**A fruit fly living on your computer, run by the wiring of a real fly's nervous system.**

Every connection between its 166,700 neurons comes from a map of a real male fruit fly.<br />
Nothing it does is scripted to look alive, and what does not work yet is written down.

[![DOI 10.5281/zenodo.25620100](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25620100-white?style=flat-square)](https://doi.org/10.5281/zenodo.25620100)
[![MIT license](https://img.shields.io/badge/license-MIT-white?style=flat-square)](LICENSE)
[![Python 3.11 or newer](https://img.shields.io/badge/python-3.11%2B-white?style=flat-square)](pyproject.toml)
[![Tested on macOS with Apple silicon](https://img.shields.io/badge/tested%20on-macOS%20Apple%20silicon-white?style=flat-square)](#good-to-know)

<a href="#get-started"><img alt="Get started" src="https://img.shields.io/badge/Get%20started-000000?style=for-the-badge" height="40"></a>
<a href="docs/papers/paper3/paper3.pdf"><img alt="Read the paper" src="https://img.shields.io/badge/Read%20the%20paper-444444?style=for-the-badge" height="40"></a>

<br />

<img src="docs/images/fly-home-sugar.jpg" alt="The fly standing in its home with a sugar drop at its mouth, beside its live nervous system" width="1000" />

<sub>The fly tasting a drop of sugar. Every moving line and number is a value from the running simulation.</sub>

</div>

## What it does

- **Lives in a small glass home** with food, water, stones and a twig. It is one individual,
  saved every 15 seconds, so it carries on where it stopped.
- **Senses** light, food smell, taste, touch and the bend of its legs, through the cells that do
  this in a real fly.
- **Thinks** with a simulation of its whole brain and nerve cord, on the
  [MaleCNS](https://male-cns.janelia.org/) wiring map.
- **Has a body** with real physics ([FlyGym](https://github.com/NeLy-EPFL/flygym) and MuJoCo).

The goal is behaviour that comes from the neurons alone. Later the fly should learn the Roblox
game *The Final Word* through its own senses and rewards.

## Get started

You need Python 3.11 or newer and about 1.1 GB for the wiring map.

```sh
git clone https://github.com/mzyazuan12/digital-fly-learns-to-play-my-game.git
cd digital-fly-learns-to-play-my-game
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt numba "flygym @ git+https://github.com/NeLy-EPFL/flygym.git@v2.1.0"
```

Put these three files from the [MaleCNS download page](https://male-cns.janelia.org/download/) in
the project folder:

```
connectome-weights-male-cns-v1.0-minconf-0.5.feather
body-annotations-male-cns-v1.0-minconf-0.5.feather
body-neurotransmitters-male-cns-v1.0.feather
```

Then wake the fly. On a Mac you can double-click `Fly Home.command` instead.

```sh
.venv/bin/python -m sim3d.home --open
```

## What you can try

- Offer it sugar, move its food, switch the light off or touch it.
- Switch on its walking neurons and watch the signal leave the brain.
- Turn it over if it tips on its back.

![The fly walking while its walking neurons are switched on](docs/images/fly-home-walking.jpg)

## What has been found so far

| Question | Answer |
|---|---|
| Does the published walking rhythm of the nerve cord hold up here? | **Yes.** 11.5 Hz in 1,024 of 1,024 networks ([paper 1](docs/papers/paper1_neural_foundation.md)) |
| Do leg senses alone turn that rhythm into coordinated steps? | **No**, in three attempts ([2B](docs/papers/paper2_stage2B.md), [2B-κ](docs/papers/paper2_stage2Bk.md), [2M](docs/papers/paper2_stage2M.md)) |
| Does sugar on the mouth reach the mouth's motor neuron? | **Only in a silent brain.** It fails once other senses are on, in the published model too ([paper 3](docs/papers/paper3/paper3.pdf)) |
| Why not? | With its senses on, 10,000 or more cells keep each other firing. No fix has passed yet ([runaway firing](docs/background_firing_protocol.md)) |

Since December 2026 each test has its rules written and saved here before it runs, and results
that fail are kept.

## Good to know

- **It does not walk by itself.** It stands still until you switch on its walking neurons, and
  FlyGym's controller then moves the legs.
- **It cannot right itself or fly.** Both need its own nerve cord to move its muscles, and neither
  will be scripted.
- **It is not learning yet**, and nothing here shows that it is conscious.
- **The wiring is measured. How each neuron behaves is not.** Every such choice is in
  [ASSUMPTIONS.md](ASSUMPTIONS.md).
- It runs at about 8–14% of real time on an M1 Pro.
- Others work on the same problem: [prior work](docs/prior-work.md).

## Privacy

The fly's home runs only on your computer and sends nothing anywhere. An older experiment,
`sim3d.serve`, can open the website shiritori.lol with a login you put in a local `.env` file.

## Development

```sh
.venv/bin/python -m pytest tests -q
```

Two tests in `tests/test_proprio_transduction.py` are known to fail. Commands, file layout and
background are in the [technical notes](docs/technical-notes.md).

## Cite the paper

> M. Zayan Tariq. *A simulated fly's sugar reflex fails once the rest of its brain is active.*
> Preprint, Zenodo, 2026. [doi.org/10.5281/zenodo.25620100](https://doi.org/10.5281/zenodo.25620100)

The paper is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It has not been peer reviewed.

## Licence

[MIT](LICENSE) for the code written here. The connectome, FlyGym, MuJoCo and other third-party
parts keep their own terms, listed in [NOTICE](NOTICE).
