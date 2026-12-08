# Project context (read this first)

This is the **single AI context file** for OpenCode in this directory. It is read automatically at the start of a new conversation. Do not duplicate it in other Markdown files; keep the repo visually clean.

## Permissions and Git

- **Never create a branch, commit, push, amend, or rewrite history without Alvaro's explicit permission.**
- Work in the working tree. Show diffs and ask before any Git write.
- `main` is the shared base. Do not modify it without permission.
- Do not add build binaries, session logs, participant data, or large model/data files to Git.

## Language

- Team chat and decisions: Spanish.
- Study materials, participant-facing text, code comments, docs: English.

## Study design (from the proposal)

- The proposal says the **artificial description is false** and both conditions use the **same simulation**.
- Therefore:
  - one biological simulation in **both** conditions;
  - **biological condition:** description true;
  - **artificial condition:** description false;
  - appearance and behaviour identical.
- The "programmed fly" is a **false description**, not a second behaviour. Do not build two different flies for the main study.
- The current biological implementation is a **behavioural primitive**: MN9 activity from Shiu et al. (2024) times the feeding/grooming envelope; the body animation is an authored avatar. Do not claim a full brain-body simulation.
- Modes:
  - `ProtocolPilot`: placeholder; protocol/UI pilot only; debrief must disclose.
  - `MainStudy`: neural clip; same clip in both conditions; biological true, artificial false.
- Never run the main study with a false biological claim. If the neural clip is missing, `MainStudy` must fail or fall back to `ProtocolPilot` with disclosure.

## Builds

Unity **6000.3.25f1**, URP, Windows standalone.

```text
Tools/Fly Study/Build Protocol Pilot  → Builds/ProtocolPilot/EmpathyPilot.exe
Tools/Fly Study/Build Main Study      → Builds/MainStudy/EmpathyPilot.exe
```

Batch mode:

```powershell
& "C:\Program Files\Unity\Hub\Editor\6000.3.25f1\Editor\Unity.exe" `
  -batchmode -quit `
  -projectPath "D:\Uni\drosophila-empathy-sim\Empathy_Sim" `
  -executeMethod FlyStudy.Editor.PilotSetup.BuildMainStudy `
  -logFile "D:\Uni\drosophila-empathy-sim\Empathy_Sim\Logs\main_build.log"
```

`BuildMainStudy` validates the timeline and framing images. `BuildProtocolPilot` does not require the timeline.

## Neural pipeline

- Source: Shiu et al. (2024), Nature 634, 210–219; MIT code, `philshiu/Drosophila_brain_model`.
- Data used: public example `results/example/sugarR_100Hz.parquet` (30 trials, 1 s, 630).
- Readout: MN9 (`720575940660219265`), proboscis motor neuron.
- Scripts in `neural/`: `extract_mn9.py`, `make_timeline.py`, `make_framing.py`, `validate_timeline.py`.
- Outputs:
  - `Empathy_Sim/Assets/Experiment/Resources/Timelines/mn9_feeding_v1.json` (25 frames, 16 s, 12× stretch).
  - `Empathy_Sim/Assets/Experiment/Resources/Framing/mn9_raster.png`
  - `Empathy_Sim/Assets/Experiment/Resources/Framing/animation_curves.png`
- `neural/data/` is ignored; the parquet is not committed.
- Environment: Python 3.11, `neural/requirements.txt`.
- Commands and exact paths are in the script docstrings and in the previous conversation; run:

```powershell
py -3 neural/validate_timeline.py --json Empathy_Sim/Assets/Experiment/Resources/Timelines/mn9_feeding_v1.json
```

- Limitations: behaviour primitive, not full brain-body; body authored; v3 rig has no `proboscis` bone; feeding is a food drop + body lean/bob; 1 s trace stretched 12×. Document, do not hide.

## Key paths

```text
Empathy_Sim/Assets/Experiment/       study wrapper, scene, config, stimuli
Empathy_Sim/Assets/Fruchtfliege...   Marie's art and hand/fly rig
Empathy_Sim/Builds/                  local builds (ignored)
neural/                              MN9 pipeline
research/pilot/                      protocol, questionnaire, consent, debrief (actual instruments)
scripts/                             asset check, session summary
```

`Assets/Experiment/PilotExperiment.unity` is copied from `Assets/Scenes/Pilot.unity` by `PilotSetup`. The current scene config is whichever build was run last; `PilotSetup` switches it.

## Data and ethics

- Anonymous participant IDs; no names/emails/student IDs in build or questionnaire.
- Consent forms stored separately from data.
- Session logs and survey exports on university secure storage, not Git.
- The artificial description is a deception; debrief explains the same simulation and the right to withdraw.
- Protocol pilot data are not pooled with the main study.

## Checks

```powershell
py -3 scripts/check_assets.py
py -3 scripts/summarize_sessions.py Empathy_Sim\Builds\MainStudy\Sessions
```

Test flags: `-pilotCapture` (screenshots), `-pilotActionTest` (crawl/rescue/swat). Not for real sessions.

## Current status

- `main` at `29536af` (Marie's visual base), untouched.
- Local **uncommitted** implementation; no branch, no commit, no push.
- `MainStudy` and `ProtocolPilot` builds tested with `-pilotCapture` and `-pilotActionTest`.
- MainStudy log confirms `behavior_source=neural-mn9`, 25 frames, 16 s; swat removes the fly.
- `scripts/check_assets.py` and `neural/validate_timeline.py` pass.
- Pending: pilot participants, questionnaire form, consent contacts, 1-page pilot submission.

## Next

1. Pilot Thursday: use `MainStudy` if the clip is ready; fallback `ProtocolPilot` + disclosure. 2–3 participants, within-subjects.
2. Main study: between-subjects, same neural clip; biological true, artificial false.
3. Tomorrow's neural conversation: inspect the v3 clips/bones; optionally run a 10 s model simulation; improve the feeding visual; keep provenance.
4. Ask Alvaro before any branch/commit/push.
