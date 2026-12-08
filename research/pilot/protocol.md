# Pilot protocol — Virtual Fly Study

## Goal

Test the full procedure with 2–3 participants before the main study:

- Can participants understand the framing and the interaction?
- Is the fly visible and believable?
- Do the empathy measures show variance, or are they at floor/ceiling?
- Does the session fit the planned time?
- What technical or ethical problems appear?

The pilot uses a **within-subjects** procedure (each participant sees both framings). The main study remains **between-subjects** (each participant sees one framing) to avoid direct comparison and hypothesis guessing.

## Which build?

Two builds exist:

| Build | Behaviour | Use |
|---|---|---|
| `Builds/MainStudy/EmpathyPilot.exe` | MN9-driven neural clip (`neural-mn9`) | Preferred for the pilot if the clip is ready; same behaviour in both conditions; biological description true, artificial false |
| `Builds/ProtocolPilot/EmpathyPilot.exe` | Placeholder animation (`placeholder`) | Fallback if the neural clip is not ready; tests only the protocol/UI; debrief must use section B |

Check the mode label on the welcome screen: `Build: main study · neural clip` or `Build: protocol pilot · placeholder animation`.

## Materials

- The build selected above
- Printed information sheet + consent form (2 copies per participant)
- Questionnaire open on a tablet/laptop (SoSci Survey or Google Forms)
- Randomization sheet (`research/pilot/randomization.csv`)
- Experimenter notes sheet
- Timer/clock
- Water/snack (optional)

## Randomization (pilot)

| Participant | Run 1 | Run 2 |
|---|---|---|
| P01 | Biological | Artificial |
| P02 | Artificial | Biological |
| P03 | Biological | Artificial |
| P04 | Artificial | Biological |

Use P01–P03 if only three participants are available. Note the imbalance in the report.

## Session checklist

### Before the participant arrives

- [ ] The build opens and reaches the welcome screen.
- [ ] The mode label matches the intended build (`MainStudy` or `ProtocolPilot`).
- [ ] Mouse and keyboard work; the fly is visible on the table; the food drop is visible (MainStudy).
- [ ] Questionnaire link/QR works; the form is in anonymous mode.
- [ ] Consent forms and debrief sheet are printed.
- [ ] Randomization sheet is filled in.
- [ ] Phone silenced; room quiet.

### Run 1 (condition from the sheet)

1. Welcome the participant; give the information sheet; answer questions; sign consent (2 min).
2. Open the build; enter the participant ID (e.g., `P01`) and select the condition.
3. The participant reads the framing screen and clicks **Continue** (≈1 min).
4. The participant reads the instructions and clicks **Begin** (≈1 min).
5. Interaction (up to 3 min). The experimenter does not coach; if asked, say: “Do whatever feels natural.”
6. The participant clicks **Done** (or the timer ends).
7. The participant completes the questionnaire on the tablet (5–7 min).
8. The experimenter clicks **Continue**, reads the matching debrief section, and clicks **Finish**, then **Quit**.
9. Save the session CSV from `Builds/MainStudy/Sessions/` or `Builds/ProtocolPilot/Sessions/`.

### Break (2 min)

### Run 2 (other condition)

Repeat steps 2–9 with the other condition. Use the same participant ID; the condition is in the file name.

### Interview (5 min)

Take notes, not audio (unless separate consent is obtained):

- What do you think this study was about?
- How did you feel toward the fly during the interaction?
- Did you notice any difference between the two versions?
- How did you decide whether to rescue or swat?
- What was confusing or frustrating?
- What would you change?

### Debrief (5 min)

Read the matching section of `research/pilot/debrief.md`:

- **A. Main study build** — both conditions used the same neural-driven simulation; the artificial description was false; the biological description was true at the level of the MN9-driven feeding primitive.
- **B. Protocol pilot build** — both conditions used the same placeholder animation; the neural clip is not integrated yet; the descriptions were tested; the main study will use the neural clip.

Answer questions and thank the participant.

### After the participant leaves

- [ ] Copy the session CSV to the team’s secure folder.
- [ ] Export the questionnaire responses to CSV.
- [ ] Anonymize notes (P01, P02, …).
- [ ] Record technical issues and timing.
- [ ] Back up both files in a second location.

## What to record

| Field | Example |
|---|---|
| Participant ID | P01 |
| Build mode | MainStudy / ProtocolPilot |
| Behaviour source | neural-mn9 / placeholder |
| Condition order | B→S |
| Start/end time | 14:05–14:42 |
| Interaction duration | 2 min 40 s |
| Actions observed | crawl, rescue, no swat |
| Questionnaire completed | yes |
| Technical issues | fly partly hidden by hand |
| Quotes | “I felt bad when it disappeared.” |
| Demand check | “I think it was about whether the brain story matters.” |

## Notes

- The build logs `session_start`, `condition_assigned`, `behavior_source`, `framing_shown`, `interaction_start`, `crawl`, `rescue`, `swat_contact`, `interaction_end`, `questionnaire_shown`, `debrief_shown`, and `session_end` to a CSV.
- The CSV includes `study_mode`, `behavior_source`, and `timeline_id`, so the analysis can separate `MainStudy` from `ProtocolPilot` and never pool them.
- The questionnaire responses are stored separately; link them with the participant ID, study mode, and condition.
- Do not put names or student IDs in the build or the questionnaire.
- If the participant is uncomfortable with the swat, they can skip it; the rescue/crawl actions remain available. Note this in the session sheet.

## Pilot submission (1 page)

Use this structure; keep it to one page.

**Header:** title, team, course, date.

**What we tested:** design (within-subjects pilot), N, build/mode (`MainStudy` or `ProtocolPilot`), behaviour source (`neural-mn9` or `placeholder`), materials, procedure, measures.

**What we discovered:** technical issues, usability/interaction, framing credibility/manipulation check, measure distributions, qualitative themes, timing.

**What we changed or plan to change:** 2–4 concrete changes with reasons.

**Next steps:** main study (between-subjects, same neural clip), target sample, data collection, updated proposal.

If the build was `ProtocolPilot`, say clearly that the behaviour was a placeholder and the neural clip was not integrated. Do not present the placeholder as the biological fly.

