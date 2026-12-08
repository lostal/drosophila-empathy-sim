# Drosophila Empathy Simulation

Virtual fruit fly (*Drosophila melanogaster*) for a Human Factors study on empathy toward artificial agents.

**Research question:** Does knowing that a virtual animal’s behaviour is based on the neural connections of a real animal change how people empathise with it, even when its appearance and behaviour are identical?

**Status (9 Dec 2026):** local, uncommitted implementation. `main` is Marie’s visual base (`29536af`); no branch, commit, or push. `AGENTS.md` is the single AI context file; this README is for humans.

## Design

- Both conditions see the **same neural-driven behaviour**.
- **Biological:** the description is true — MN9 activity from the Shiu et al. (2024) model times the feeding/grooming envelope.
- **Artificial:** the description is false — the same behaviour described as hand-authored.
- Appearance and behaviour are identical; only the information differs.
- The model drives a **behavioural primitive**, not a full brain-body simulation. The body animation is Marie’s authored avatar.

## Builds

| Build | Behaviour | Use |
|---|---|---|
| `Builds/MainStudy/EmpathyPilot.exe` | `neural-mn9` timeline | Pilot (if ready) and main study |
| `Builds/ProtocolPilot/EmpathyPilot.exe` | placeholder | Protocol/UI pilot only; debrief discloses |

Build from Unity **6000.3.25f1**:

```text
Tools/Fly Study/Build Main Study
Tools/Fly Study/Build Protocol Pilot
```

Or batch mode with `FlyStudy.Editor.PilotSetup.BuildMainStudy` / `BuildProtocolPilot`.

## Run

1. Enter the participant ID and choose the condition.
2. The participant reads the framing and instructions.
3. Interaction: click = swat, **R** = rescue, **K** = crawl. **Done** ends it.
4. The participant completes the external questionnaire.
5. The experimenter reads the matching debrief and clicks **Finish** / **Quit**.

Logs: `Builds/MainStudy/Sessions/` or `Builds/ProtocolPilot/Sessions/`.
Test flags: `-pilotCapture`, `-pilotActionTest` (not for real sessions).

## Structure

```text
Empathy_Sim/Assets/Experiment/   study wrapper, scene, config, stimuli
Empathy_Sim/Assets/Fruchtfliege...  Marie's fly, hand, living room
neural/                          MN9 extraction, timeline, framing images
research/pilot/                  protocol, questionnaire, consent, debrief, randomization
scripts/                         asset check, session summary
AGENTS.md                        AI context and guardrails
```

## Pilot materials

- `research/pilot/protocol.md` — session flow and pilot submission structure.
- `research/pilot/questionnaire.md` — measures.
- `research/pilot/consent.md` — information sheet and consent.
- `research/pilot/debrief.md` — main-study and protocol-pilot versions.
- `research/pilot/randomization.csv`.

## Neural pipeline

`neural/` turns the public Shiu et al. `sugarR_100Hz.parquet` example output (30 trials, 1 s, MN9) into a 16 s behaviour timeline (12 s neural segment, 12× stretch) and two framing images. It is real model output; the body animation is authored. The v3 rig has no proboscis bone, so feeding is a food drop + body lean/bob.

## Data and limitations

- `Geometrien.asset` is a 238 MB LFS file; a clean clone needs `git lfs pull`.
- Builds, sessions, captures, and `neural/data` are ignored.
- Checks: `py -3 scripts/check_assets.py`; `py -3 neural/validate_timeline.py --json Empathy_Sim/Assets/Experiment/Resources/Timelines/mn9_feeding_v1.json`.
- The pilot with 2–3 participants is a feasibility test, not a hypothesis test.

**Team:** Manilka Kurukulasuriya, Alvaro Lostal Sanz, Michelle Star, Marie Trojan.
**Instructor:** Dr. Robert P. Spang, Bauhaus-Universität Weimar.

Academic coursework. Third-party assets retain their licenses (FlyWire: CC BY 4.0; Shiu et al. code: MIT; FlyBody: Apache-2.0).
