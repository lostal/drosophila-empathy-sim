# Project context (read this first)

This is the **single AI context file** for OpenCode in this directory. It is read
automatically at the start of a new conversation. Do not duplicate it in other
Markdown files; keep the repo visually clean.

## What this is

A real-time virtual fruit fly for a Human Factors study on empathy toward
artificial agents. The stimulus is a 630-neuron-resolution central-brain
connectome model (Shiu et al., 2024) driving an authored 3D body in Unity. It is
**not** a full brain-body simulation: the ventral nerve cord, walking, flight and
the body mechanics are authored or scripted.

## Study design (do not change)

- Both conditions see the **same simulation**, seed and rules.
- **Biological condition:** the description is true; feeding, grooming and escape
  are selected by connectome-based circuits.
- **Artificial condition:** the description is false; the same behaviour is
  described as a hand-authored animation.
- Appearance and behaviour are identical; only the framing text and image differ.
- `ProtocolPilot` is a prototype for protocol/UI testing and discloses it in the
  debrief. `MainStudy` is the real-time build.
- Never run `MainStudy` with a false biological claim. If the neural assets are
  missing, fail or fall back to `ProtocolPilot` with disclosure.

## Language

- Team chat and decisions: Spanish.
- Study materials, participant-facing text, code comments, docs: English.

## Permissions and Git

- **Never create a branch, commit, push, amend, or rewrite history without
  Alvaro's explicit permission.**
- Work in the working tree. Show diffs and ask before any Git write.
- `main` is the shared base. Do not modify it without permission.
- Do not add build binaries, session logs, participant data, or large model/data
  files to Git.

## Architecture

Two real-time LIF circuits run inside the Unity build:

| Circuit | Asset | Behaviour |
|---|---|---|
| Taste / feeding | `Neural/circuit_taste_v1.bytes` (4,544 neurons, 471,054 synapses) | sugar/bitter/water/salt GRNs → SEZ → MN9; sugar drives feeding, bitter and salt suppress it; MN9 < 0.15 under bitter contact triggers `Reject` |
| Groom / escape | `Neural/circuit_groom_escape_v1.bytes` (1,500 neurons, 142,192 synapses) | SAD093 → aDN1/aDN2 gates grooming; LC4/LPLC2 → giant fibre gates startle/escape |

- `RealTimeFly` owns the clock and steps both circuits on the render thread at a
  fixed 1 ms step; the `NeuralFlyBrain` component is disabled to avoid a second
  driver. The first 30 s are warm-up (landing and circuit spin-up).
- The body, walking, turning, posture, death and the touch reflex are authored.
  Food contact, dust and hand approach are scripted sensory cues.
- **Not neural:** walking, turning, backward walking, olfaction, hind-leg and wing
  grooming. They are in the ventral nerve cord or are non-specific in the 630
  model. See the negative tests in `neural/`.
- The fly rig has no `proboscis` bone; feeding uses the `Mouth` bone and a body
  lean plus the `FlyRig|Drink` clip.

## Build and run

Unity **6000.3.25f1**, URP, Windows standalone.

```text
Tools/Fly Study/Build Main Study      → Builds/MainStudy/EmpathyPilot.exe
Tools/Fly Study/Build Protocol Pilot  → Builds/ProtocolPilot/EmpathyPilot.exe
```

Batch mode:

```powershell
$Unity = "C:\Program Files\Unity\Hub\Editor\6000.3.25f1\Editor\Unity.exe"
& $Unity -batchmode -quit -projectPath "Empathy_Sim" `
  -executeMethod FlyStudy.Editor.PilotSetup.BuildMainStudy `
  -logFile "Empathy_Sim\Logs\main_build.log"
```

`BuildMainStudy` validates the framing images and the configured neural assets;
`BuildProtocolPilot` does not.

The player runs fullscreen at the display's native resolution, with the UI
scaled from 1920×1080. The participant moves the mouse to bring the hand close
and clicks to swat. Rescue/crawl (R/K) are removed. The questionnaire is external
(Google Forms); the app only shows the prompt. Session logs go to
`Builds/<mode>/Sessions/`.

## Neural pipeline

Source: Shiu et al. (2024), *Nature* 634, 210–219; MIT code
(`philshiu/Drosophila_brain_model`) and FlyWire 630 data.

| Script | Purpose |
|---|---|
| `extract_taste_circuit.py` | build `circuit_taste_v1` (taste + feeding) |
| `validate_taste_circuit.py` | sugar/bitter/water/salt → MN9 |
| `extract_groom_escape.py` | build `circuit_groom_escape_v1` |
| `validate_groom_escape.py` | SAD093 → aDN1/aDN2 and LC4/LPLC2 → GF |
| `extract_circuit.py` / `validate_circuit.py` | legacy sugar-only circuit |
| `make_subcircuit_rate.py` / `make_framing.py` | framing images |
| `stimulate_*.py` | exploratory pathway tests (negative results, not in the build) |

Outputs live in `Empathy_Sim/Assets/Experiment/Resources/Neural/` and
`Resources/Framing/`. `neural/data/` is ignored. Environment: Python 3.11,
`neural/requirements.txt`; the Shiu model and parquet live outside the repo.

Exact local paths (this machine):

```powershell
$py = "C:\Users\alvar\AppData\Local\Temp\opencode\shiu\.venv\Scripts\python.exe"
$model = "C:\Users\alvar\AppData\Local\Temp\opencode\shiu\Drosophila_brain_model"
$repo = "D:\Uni\drosophila-empathy-sim"

& $py "$repo\neural\validate_taste_circuit.py" `
  --circuit "$repo\Empathy_Sim\Assets\Experiment\Resources\Neural\circuit_taste_v1.bytes" `
  --manifest "$repo\Empathy_Sim\Assets\Experiment\Resources\Neural\circuit_taste_v1_manifest.json"
```

Do not fabricate spikes or replace model output with hand-authored curves and
call it neural.

## Checks

```powershell
py -3 scripts/check_assets.py
py -3 scripts/summarize_sessions.py Empathy_Sim\Builds\MainStudy\Sessions
```

Unity EditMode tests: 5/5. `-pilotPerf` is the 3-minute performance check
(`sim_speed` 0.98–1.02 after the 30 s warm-up; on a loaded laptop it can dip to
0.96, so run the pre-flight on a cool, idle machine). Test flags are not for real
sessions: `-pilotCapture`, `-pilotActionTest`, `-pilotTasteTest`, `-pilotPerf`.

## Data and ethics

- Anonymous participant IDs; no names, emails or student IDs in the build or
  questionnaire.
- Consent forms are stored separately from the data.
- Session logs and survey exports stay on university secure storage, not Git.
- The artificial description is a deception; the debrief explains the same
  simulation and the right to withdraw.
- Protocol-pilot data are not pooled with the main study.

## Current status

- `main` at `c95e725` ("the fly is already doing everything it can"), pushed.
- Builds: `MainStudy` and `ProtocolPilot` succeed; 5/5 EditMode tests; capture,
  action test and 3-minute performance run complete. `sim_speed` is load-dependent
  (0.96–1.00 after warm-up on this laptop; 0.998–1.000 in the 19:42 run), so the
  0.98–1.02 pre-flight must be repeated on a cool, idle study machine.
- 3-minute balance with a still hand: 37 feeding bouts, 4 grooming bouts (all
  `groom_neural`), 2 bitter contacts with 1–2 `reject`, 1 authored startle and 1
  escape.
- The 630 is exhausted for specific behaviours. Steering, backward, olfaction,
  hind-leg grooming and halting were tested and are non-specific or in the VNC;
  walking/turning/flight need the BANC/VNC plus a body model.
- The human dry run is pending; the pilot follows.

## Next

1. Human dry run of `MainStudy`: hand occlusion, startle/escape legibility,
   grooming rate, death pose, framing text.
2. Pilot with 2–3 participants (within-subjects), then the main study
   (between-subjects).
3. A full fly is a separate project: BANC (brain + VNC) and NeuroMechFly/FlyBody.
