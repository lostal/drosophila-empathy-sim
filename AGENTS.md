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

### Exact commands on this machine

```powershell
$py = "C:\Users\alvar\AppData\Local\Temp\opencode\shiu\.venv\Scripts\python.exe"
$model = "C:\Users\alvar\AppData\Local\Temp\opencode\shiu\Drosophila_brain_model"
$parquet = "$model\results\example\sugarR_100Hz.parquet"
$repo = "D:\Uni\drosophila-empathy-sim"

& $py "$repo\neural\extract_mn9.py" --parquet $parquet --out-dir "$repo\neural\data"
& $py "$repo\neural\make_timeline.py" --rate-csv "$repo\neural\data\mn9_rate.csv" --out-json "$repo\Empathy_Sim\Assets\Experiment\Resources\Timelines\mn9_feeding_v1.json"
& $py "$repo\neural\make_framing.py" --trials-csv "$repo\neural\data\mn9_trials.csv" --rate-csv "$repo\neural\data\mn9_rate.csv" --out-dir "$repo\Empathy_Sim\Assets\Experiment\Resources\Framing"
& $py "$repo\neural\validate_timeline.py" --json "$repo\Empathy_Sim\Assets\Experiment\Resources\Timelines\mn9_feeding_v1.json"
```

If the temp folder is gone, recreate it with `git clone --depth 1 https://github.com/philshiu/Drosophila_brain_model.git`, `uv venv --python 3.11`, and `uv pip install brian2==2.9.0 numpy==1.26.4 pandas==2.2.3 pyarrow==17.0.0 matplotlib==3.11.2`.

The official model can be run for **1 trial / 10 s** if a longer trace is wanted (`run_exp` with `t_run=10000*ms`, `n_run=1`, 630 data). Close Unity first to free RAM. If it is too slow or OOMs, stop and keep the example-based timeline; do not fabricate spikes.

### Limitations

- Behaviour primitive, not full brain-body; body authored; v3 rig has no `proboscis` bone; feeding is a food drop + body lean/bob; 1 s trace stretched 12×. Document, do not hide.
- Do not replace model output with hand-authored curves and call it neural.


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

## Overnight work rules (9–10 Dec)

Alvaro will leave a new chat running overnight on the neural translation. The goal is to strengthen the biological behaviour **without breaking the pilot builds or changing the study design**.

### Allowed

- Inspect the v3 FBX clips and bones (`Assets/FruchtfliegeNahaufnahme/Daten/Fruchtfliege-v3.fbx`) and list the 7 clips; check whether a feeding/grooming clip exists.
- Benchmark the official Shiu model at **200 ms / 1 trial** first. Only attempt **10 s / 1 trial** if the 200 ms run finishes in <2 min and RAM is stable. Close Unity first; run it in the background. Never run 30 trials or 100 s.
- Regenerate the MN9 trace, timeline, and framing images; copy them to `Assets/Experiment/Resources/`.
- Improve the feeding visual if a clip/bone exists; otherwise keep the food drop + body lean/bob and document.
- Rebuild `MainStudy` and `ProtocolPilot`; run `-pilotCapture` / `-pilotActionTest`.
- Update the **Current status** section of this file with a few bullets.

### Forbidden

- **No branch, commit, push, amend, reset, or history rewrite.** Working tree only.
- No new Markdown files; update this file only. No documentation slop.
- Do not change the study design: one simulation in both conditions; biological true, artificial false; same clip.
- Do not delete the wrapper, builds, stimuli, or `research/pilot` materials.
- Do not run participants or the main study.
- Do not edit Marie’s art or scene composition; additive script/behaviour changes only.
- Do not fabricate spikes or replace model output with hand-authored curves.
- Do not run 30 trials or a 100 s simulation overnight.
- Do not leave Unity open while running the full model.

### Fallback

- If the 10 s model is too slow or OOMs, stop and keep the example-based timeline. Document the limitation.
- If a change breaks `MainStudy`, fix it or revert that change in the working tree; never leave the builds broken.

### Deliverable

- Updated stimuli + builds + tests, and a concise final summary **in the chat** (not a new file).
- The morning review will check the diff and decide the commit.

### Autonomy

- **Do not wait for Alvaro.** Do not ask questions unless there is a real blocker. Make the conservative choice, record it in the chat, and continue.
- Work through the task list; do not stop after the first task.
- If blocked, apply the fallback and move to the next task.
- If a task is impossible on this machine, say so and continue with the rest; do not fake a result.

### Definition of done

- `MainStudy` and `ProtocolPilot` builds succeed.
- `-pilotCapture` and `-pilotActionTest` logs show the expected events.
- `neural/validate_timeline.py` passes.
- `AGENTS.md` **Current status** updated with a few bullets.
- Final summary in the chat: what changed, what passed, what remains, and the `git status` summary.
- No Git writes, no new Markdown, no study-design changes.

## Current status

- `main` at `73b135a` (Alvaro's base commit “The fly has a brain and a pilot”), pushed to `origin/main`.
- Local **uncommitted** overnight changes on top (12 substantive files + a generated `ProjectSettings.asset` line from the build); no new commit/push.
- v3 FBX: 7 clips (`FlyRig|Crawl`, `Die`, `Drink`, `Fly`, `Groom`, `Idle`, `Squash`), 25 bones including `Mouth`/`Head`; **no `proboscis` bone**. `Drink` is 2.40 s, `Groom` 2.00 s.
- Shiu benchmark: 200 ms / 1 trial ran in 23.6 s (numpy fallback; Cython blocked by Windows). 10 s / 1 trial ran in 415.2 s, peak RAM ~0.54 GB, 637 MN9 spikes / 97,042 total.
- Timeline regenerated from that 10 s trace: 205 frames, 16 s, 1.2× stretch, 82 feed frames; `neural/validate_timeline.py` passes (r = 0.99). Framing image is a 10 s MN9 firing-rate trace (not a raster), from the same 1-trial run.
- Feeding visual: MN9 feed state plays the authored `FlyRig|Drink` clip (mode 3) instead of idle; body lean + food drop remain. If the clip is missing, the `Mouth` bone and lean are the fallback. Body animation is still authored, not brain-body.
- `MainStudy` and `ProtocolPilot` builds succeeded. `-pilotCapture` and `-pilotActionTest` pass; MainStudy log shows `behavior_source=neural-mn9`, 205 frames, 16 s, `FlyRig|Drink (2.40s)`; session CSV logs crawl/rescue/swat_contact and the fly is gone after swat.
- `scripts/check_assets.py` and `neural/validate_timeline.py` pass.
- Pending: pilot participants, questionnaire form, consent contacts, 1-page pilot submission.

## Next

1. Pilot Thursday: use `MainStudy` if the clip is ready; fallback `ProtocolPilot` + disclosure. 2–3 participants, within-subjects.
2. Main study: between-subjects, same neural clip; biological true, artificial false.
3. Review the overnight diff with Alvaro; commit only with permission.
4. Ask Alvaro before any branch/commit/push.
