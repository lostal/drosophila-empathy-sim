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

- `main` at `a2a9281` ("the fly can taste", pushed). The taste/reject work is committed; the negative pathway tests are in `neural/`.
- **Feeding circuit**: `circuit_taste_v1.bytes`, 4,544 neurons / 471,054 synapses (sugar/bitter/water/salt GRNs to SEZ to MN9; 7 populations resolved from the manifest). 150 Hz sugar gives about 100 Hz MN9 (Feeding ~1.0); adding bitter at 150 Hz suppresses MN9 to 0 while sugar stays ~140-160 Hz (runtime logs). The loader prefers the taste circuit and falls back to `circuit_v1.bytes` (3,536 neurons, sugar only) when it is absent; bitter/salt drives are then no-ops. All `*_grn` populations are Poisson targets with no refractory period in `LifCircuit`.
- **Taste/reject**: a dark-blue bitter droplet sits on the apple at (0.062, -0.132), distinct from the sweet juice drop (apple unchanged); contact radius 0.018 m. `SetBitterContact`/`SetSaltContact` drive bitter_grn/salt_grn at 150 Hz. When Feeding (MN9) stays below 0.15 for 0.30 s under bitter contact, the fly leaves Feed for `Reject`: it retreats 0.055 m from the drop and cleans its mouth (groom clip) for 1-2 s, then a 6 s bitter cooldown. Logs: `taste_bitter`, `reject`. Without the taste asset the drop is ignored and behaviour is unchanged. `-pilotTasteTest` (test staging only) walks the fly from the sweet drop to the bitter drop.
- **Non-specific pathways (tested, not integrated)**: steering (`DNa01/DNa02/oDN1`) and backward (`MDN`) can be driven, but a matched random input does the same; PFL3 drives both turn and forward. Olfaction lights 169 DNs, but the mass sham lights 231 and no glomerulus is specific; `DNa02_L` responds to any odour and to the random sham. Hind-leg grooming is **NO-GO**: its command neurons (MGT, LegPN, 13A) are VNC, not in the 630. Halting is **PARTIAL**: Foxglove (CB0890) + Bluebell (DNg60) suppress oDN1 by 15/30/51 %, more than DNa02, while a generic inhibitor suppresses 77/98 %; it is a modulation, not a stop. Do not integrate these. The 630 is exhausted for specific behaviours; walking/turning/flight/hind-leg grooming need the VNC/body.
- **Groom/escape circuit**: `circuit_groom_escape_v1.bytes`, 1,500 neurons / 142,192 synapses. `neural/validate_groom_escape.py` is GO with the documented count-matched-sham caveat: SAD093 100 Hz drives aDN1/aDN2 at 37/37 Hz (0.1 ms), LC4+LPLC2 100 Hz drives GF at 240/191 Hz; no drive and cross-pathway drives are 0.
- **Runtime**: `RealTimeFly` disables the `NeuralFlyBrain` component and owns the clock; `StepCircuits` steps both circuits on the render thread at 1 ms. (The 1 kHz worker exists but is not used while the component is disabled.) EditMode tests 4/4.
- **Integration**: `Grooming01` = smoothed mean aDN1/aDN2 / 60 Hz; `Escape01` = smoothed GF / 150 Hz; gates 0.36 (groom) and 0.55 (escape), release 0.35. Dust starts at 1, gains +1 every 22 s (max 4), 20 Hz sad093 per level; grooming removes 0.12 level/s; cooldown 4-8 s. Loom comes from the hand's approach (`FlySenses.HandApproach01`), not from the fly moving closer to a still hand; a still hand gives no neural escape. Food attraction 0.65. At 1 ms the readout is coarser than the 0.1 ms validation (aDN1 20 / aDN2 40 Hz, GF 200 Hz).
- **Behaviour**: fly wrapper scale 1.0; camera 40 mm high and wide; 10 cm apple slice with a juice smear; startle freeze; death rolls 90 degrees over 0.35 s; `Mouth` pump during feeding; slower locomotion; habituation to a still hand; one-shot touch/swat pulses are cleared every step.
- **Balance**: 3 min `-pilotPerf` with a still hand gives 37 feeding bouts, 4 grooming bouts (all `groom_neural`), 2 `taste_bitter` contacts with 1 natural `reject` from Feed (MN9 100 -> 0 Hz, sugar ~136 Hz, bitter ~136 Hz), 1 authored startle and 1 escape; `sim_speed` 0.998-1.000 (first 30 s window 0.964 including startup) after skipping RNG draws for undriven neurons in `LifCircuit.TickOnce` (GRN spike trains unchanged). Before that optimization the taste circuit ran at 0.967-0.977. `escape_neural` fires when the hand actually approaches (GF 110-160 Hz in earlier runs).
- **Texts**: `PilotTexts` describes the three circuits (taste/feeding, grooming, escape) with the updated 4,544-neuron taste count; conditions and framing structure are unchanged. The body, walking and touch reflex are disclosed as authored; the sensory cues are scripted. The artificial description stays the false one.
- **Input**: R/K (rescue/crawl) are removed. `hand.demoTasten = false`; the instructions only ask to move the hand close and click to swat. The questionnaire is external (Google Forms); the app only shows the prompt.
- **UI/screen**: `FullScreenMode.FullScreenWindow` at the native display resolution; CanvasScaler 1920x1080 with match 0.5; on this laptop the captures are 2880x1800 and the window covers the display.
- **Builds**: `MainStudy` and `ProtocolPilot` rebuilt with the taste circuit; 4/4 EditMode tests; `-pilotCapture` (with `-pilotTasteTest`: `taste_bitter` MN9 60 Hz -> `reject` from Feed MN9 0 Hz, sugar 158 Hz, bitter 177 Hz), `-pilotActionTest` (crawl/rescue/swat) and `-pilotPerf` pass. ProtocolPilot capture is unchanged (`pilot-drive`, no taste events). No unresponsive sample in the 3 min run. The R/K freeze reported by Alvaro has not been reproduced in the scripted action test (27 s) or the 3 min run yet.
- **Pilot**: moved from Thu 10 Dec; a human dry run is still pending.

## Next

1. Decide whether R/K (rescue/crawl) stay. They are unrealistic for a fly and are the weakest animation; observation + swat may be the honest interaction.
2. Human dry run of `MainStudy`: hand occlusion, startle/escape legibility, grooming rate, death pose, framing text.
3. Review the diff with Alvaro; commit only with permission.
4. Pilot with 2-3 participants (within-subjects), then the main study (between-subjects).
