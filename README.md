# Drosophila Empathy Simulation

A real-time virtual fruit fly (*Drosophila melanogaster*) for a Human Factors study
on empathy toward artificial agents.

**Research question:** does knowing that a virtual animal's behaviour is generated
by a simulation of a real animal's nervous system change how people empathise with
it, when appearance and behaviour are identical?

The current stimulus is a **real-time spiking model of a 630-neuron-resolution
central-brain connectome** (Shiu et al., 2024) driving an authored 3D body. It is
not a full brain-body simulation: the ventral nerve cord, walking, flight and the
body mechanics are authored or scripted.

## Study design

- Both conditions see the **same simulation**, the same seed and the same rules.
- **Biological condition:** the description is true — feeding, grooming and escape
  are selected by connectome-based circuits.
- **Artificial condition:** the description is false — the same behaviour is
  described as a hand-authored animation.
- Appearance and behaviour are identical; only the description and framing image
  differ.
- `ProtocolPilot` is a prototype build for protocol/UI testing and discloses this
  in the debrief. `MainStudy` is the real-time build.

## What is neural

| Behaviour | Circuit | Readout |
|---|---|---|
| Feeding | 4,544 neurons: sugar / bitter / water / salt GRNs → SEZ → MN9 | MN9 rate gates feeding; bitter and salt suppress it |
| Bitter rejection | same taste circuit | MN9 falls below 0.15 → `Reject` (retreat + mouth clean) |
| Antennal grooming | 1,500 neurons: SAD093 → aDN1/aDN2 | aDN rate gates grooming |
| Escape | same 1,500 circuit: LC4/LPLC2 → giant fibre | GF rate gates startle/escape |

The **sensory cues are scripted** by the experiment (food contact, dust
accumulation, hand approach). The body, walking, turning, posture, death and the
touch reflex are authored. Steering, backward walking, olfaction, hind-leg and
wing grooming are **not** available in the 630 central-brain model (they live in
the ventral nerve cord or are non-specific). See `AGENTS.md` for the evidence.

## Builds

| Build | Behaviour | Use |
|---|---|---|
| `Builds/MainStudy/EmpathyPilot.exe` | real-time circuits | Pilot and main study |
| `Builds/ProtocolPilot/EmpathyPilot.exe` | deterministic pilot drive | Protocol/UI pilot; debrief discloses |

Unity **6000.3.25f1**, URP, Windows standalone.

```text
Tools/Fly Study/Build Main Study
Tools/Fly Study/Build Protocol Pilot
```

Batch mode:

```powershell
& "C:\Program Files\Unity\Hub\Editor\6000.3.25f1\Editor\Unity.exe" `
  -batchmode -quit `
  -projectPath "Empathy_Sim" `
  -executeMethod FlyStudy.Editor.PilotSetup.BuildMainStudy `
  -logFile "Empathy_Sim\Logs\main_build.log"
```

`BuildMainStudy` validates the neural assets and framing images;
`BuildProtocolPilot` does not.

## Run

1. The experimenter enters the participant ID and assigns the condition.
2. The participant reads the framing and instructions.
3. Interaction: the mouse moves the hand; **click** swats the fly. `Done` ends the
   interaction. Rescue/crawl (R/K) are removed.
4. The participant completes the **external questionnaire** (Google Forms).
5. The experimenter reads the debrief and clicks `Finish` / `Quit`.

The build runs fullscreen at the display's native resolution. Session logs are
written to `Builds/MainStudy/Sessions/` or `Builds/ProtocolPilot/Sessions/`.

Test flags (not for real sessions): `-pilotCapture`, `-pilotActionTest`,
`-pilotTasteTest`, `-pilotPerf`.

## Repository

```text
Empathy_Sim/Assets/Experiment/       study wrapper, scene, config, stimuli
Empathy_Sim/Assets/Fruchtfliege...   Marie's fly, hand and rig
Empathy_Sim/Builds/                  local builds (ignored)
neural/                              connectome extraction, validation, framing
research/pilot/                      protocol, questionnaire, consent, debrief
scripts/                             asset check, session summary
AGENTS.md                            AI context and guardrails
```

`Assets/Experiment/PilotExperiment.unity` is prepared by `PilotSetup` for the
selected mode.

## Neural pipeline

Source: Shiu et al. (2024), *Nature* 634, 210–219; MIT code
(`philshiu/Drosophila_brain_model`) and FlyWire 630 data.

```text
neural/extract_taste_circuit.py     build circuit_taste_v1 (feeding + taste)
neural/validate_taste_circuit.py    check sugar/bitter/water/salt → MN9
neural/extract_groom_escape.py      build circuit_groom_escape_v1
neural/validate_groom_escape.py     check SAD093 → aDN1/aDN2 and LC4/LPLC2 → GF
neural/extract_circuit.py           legacy sugar-only circuit_v1
neural/validate_circuit.py          legacy validation
neural/make_subcircuit_rate.py      MN9 rate trace for the framing image
neural/make_framing.py              framing images
```

The `stimulate_*.py` scripts are the exploratory pathway tests (steering, MDN,
olfaction, leg/hind-leg grooming, halting). They are kept as negative results and
are not part of the build.

Environment: Python 3.11, `neural/requirements.txt`. The Shiu model and data live
outside the repo; `neural/data/` is ignored. Do not replace model output with
hand-authored curves and call it neural.

## Checks

```powershell
py -3 scripts/check_assets.py
py -3 scripts/summarize_sessions.py Empathy_Sim\Builds\MainStudy\Sessions
py -3 neural/validate_taste_circuit.py --circuit Empathy_Sim\Assets\Experiment\Resources\Neural\circuit_taste_v1.bytes --manifest Empathy_Sim\Assets\Experiment\Resources\Neural\circuit_taste_v1_manifest.json
py -3 neural/validate_groom_escape.py --circuit Empathy_Sim\Assets\Experiment\Resources\Neural\circuit_groom_escape_v1.bytes --manifest Empathy_Sim\Assets\Experiment\Resources\Neural\circuit_groom_escape_v1_manifest.json
```

Unity EditMode tests: 5/5. `-pilotPerf` is the 3-minute performance check
(`sim_speed` 0.98–1.02 after the 30 s warm-up; on a loaded laptop it can dip to
0.96, so run the pre-flight on a cool, idle machine).

## Data and ethics

- Anonymous participant IDs; no names, emails or student IDs in the build or
  questionnaire.
- Consent forms are stored separately from the data.
- Session logs and survey exports stay on university secure storage, not Git.
- The artificial description is a deception; the debrief explains the same
  simulation and the right to withdraw.
- Protocol-pilot data are not pooled with the main study.

## Limitations

- 630 central-brain connectome only: no ventral nerve cord, so walking, turning,
  flight and hind-leg/wing grooming are not neural.
- One millisecond LIF step; validation uses 0.1 ms. The first 30 s after `Begin`
  are warm-up and are excluded from the performance window.
- The body and its animation are authored; the sensory cues are scripted.
- 4,544 + 1,500 neurons run on the render thread at 1 kHz. On this laptop, after
  the 30 s warm-up, `sim_speed` ranges 0.96–1.00× depending on thermal/load; the
  study pre-flight requires 0.98–1.02 on a cool, idle machine and flags any run
  outside it.
- `Geometrien.asset` (238 MB) is Git LFS; a clean clone needs `git lfs pull`.

## Team

Manilka Kurukulasuriya, Alvaro Lostal Sanz, Michelle Star, Marie Trojan.
Instructor: Dr. Robert P. Spang, Bauhaus-Universität Weimar.

Academic coursework. Third-party assets retain their licences (FlyWire: CC BY
4.0; Shiu et al. code: MIT; FlyBody: Apache-2.0).
