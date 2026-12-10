using Fruchtfliege.Handaktionen;
using Fruchtfliege.Nahaufnahme;
using System;
using System.Collections;
using System.IO;
using UnityEngine;

namespace FlyStudy
{
    public sealed class PilotController : MonoBehaviour
    {
        public ExperimentConfig config;
        public string buildVersion = "0.2";

        HandaktionenSteuerung hand;
        FliegenAnimationenV3 flyAnimations;
        PilotUI ui;
        SessionLogger logger;
        SwatReaction swatReaction;
        IFlyBehaviorSource behavior;

        StudyMode studyMode;
        PilotCondition condition;
        string participantId;
        float interactionStart;
        bool interactionActive;

        const float InteractionDuration = 180f;

        public bool InteractionActive => interactionActive;
        public string ParticipantId => participantId;
        public PilotCondition Condition => condition;
        public StudyMode StudyMode => studyMode;
        public string BehaviorSourceId => behavior != null ? behavior.SourceId : "none";
        public string BuildVersion => buildVersion;

        void Awake()
        {
            Application.targetFrameRate = 60;
            Application.runInBackground = true;
            QualitySettings.vSyncCount = 1;
            Screen.SetResolution(
                Screen.currentResolution.width,
                Screen.currentResolution.height,
                FullScreenMode.FullScreenWindow);
            Screen.fullScreenMode = FullScreenMode.FullScreenWindow;
            Cursor.visible = true;
            Cursor.lockState = CursorLockMode.None;

            if (config == null) config = Resources.Load<ExperimentConfig>("ExperimentConfig");
            if (config == null)
            {
                config = ScriptableObject.CreateInstance<ExperimentConfig>();
                config.studyMode = StudyMode.ProtocolPilot;
                config.buildVersion = buildVersion;
                Debug.LogWarning("PilotController: no ExperimentConfig assigned; using an in-memory ProtocolPilot config.");
            }
            studyMode = config.studyMode;
            buildVersion = config.buildVersion;

            hand = FindFirstObjectByType<HandaktionenSteuerung>(FindObjectsInactive.Include);
            flyAnimations = hand != null ? hand.GetComponent<FliegenAnimationenV3>() : null;
            if (hand != null) hand.demoTasten = false;

            if (hand != null)
            {
                hand.demoFlug = false;
                if (hand.fliege != null)
                {
                    Transform wrapper = hand.fliege.Find("Fruchtfliege-v3 Ausrichtung");
                    if (wrapper != null)
                    {
                        wrapper.localScale *= 1.0f;
                        Debug.Log("Pilot: fly wrapper scale " + wrapper.localScale);
                    }
                }
            }

            logger = new SessionLogger();

            ui = gameObject.AddComponent<PilotUI>();
            ui.Build(this);

            swatReaction = gameObject.AddComponent<SwatReaction>();
            swatReaction.Init(this, hand, flyAnimations);

            behavior = CreateBehavior();

            if (hand != null)
            {
                hand.enabled = false;
                hand.RettungGestartet += OnRescue;
                hand.KrabbelnGestartet += OnCrawl;
            }
            else
            {
                Debug.LogWarning("Pilot: no HandaktionenSteuerung found. The scene will run without hand interaction.");
            }

            Debug.Log($"Pilot ready: mode={studyMode}; behavior={behavior.SourceId}; timeline={config.TimelineId}; build={buildVersion}");
        }

        IFlyBehaviorSource CreateBehavior()
        {
            if (studyMode == StudyMode.MainStudy)
            {
                var neural = gameObject.AddComponent<NeuralClipFlyBehavior>();
                neural.Initialize(this, hand, flyAnimations, config);
                if (neural.Ready) return neural;

                Debug.LogError("Pilot: MainStudy requested but the neural timeline is missing. Falling back to the placeholder; this build must not be used for the main study.");
                neural.enabled = false;
            }

            var placeholder = gameObject.AddComponent<PlaceholderFlyBehavior>();
            placeholder.Initialize(this, hand, flyAnimations, config);
            return placeholder;
        }

        void Start()
        {
            ui.ShowWelcome(studyMode);
            if (HasArg("-pilotPerf")) StartCoroutine(AutoPerf());
            else if (HasArg("-pilotActionTest")) StartCoroutine(AutoActionTest());
            else if (HasArg("-pilotCapture")) StartCoroutine(AutoCapture());
        }

        static bool HasArg(string arg)
        {
            foreach (string value in Environment.GetCommandLineArgs())
                if (string.Equals(value, arg, StringComparison.OrdinalIgnoreCase)) return true;
            return false;
        }

        IEnumerator AutoPerf()
        {
            yield return new WaitForSeconds(1f);
            // Performance mode must survive the full three minutes; a stray
            // click on the window would otherwise kill the fly.
            if (swatReaction != null) swatReaction.enabled = false;
            StartCondition(PilotCondition.Biological);
            yield return new WaitForSeconds(0.5f);
            FramingContinue();
            yield return new WaitForSeconds(0.5f);
            BeginInteraction();
            yield return new WaitForSeconds(178f);
            EndInteraction();
            yield return new WaitForSeconds(1f);
            Quit();
        }

        IEnumerator AutoCapture()
        {
            yield return new WaitForSeconds(2f);
            yield return Capture("01_welcome");

            StartCondition(PilotCondition.Biological);
            yield return new WaitForSeconds(1f);
            yield return Capture("02_framing_biological");

            FramingContinue();
            yield return new WaitForSeconds(1f);
            yield return Capture("03_instructions");

            BeginInteraction();
            yield return new WaitForSeconds(3f);
            yield return Capture("04_interaction");
            yield return new WaitForSeconds(3f);
            yield return Capture("04b_interaction");

            EndInteraction();
            yield return new WaitForSeconds(1f);
            yield return Capture("05_questionnaire");

            QuestionnaireDone();
            yield return new WaitForSeconds(1f);
            yield return Capture("06_debrief");

            Finish();
            yield return new WaitForSeconds(0.5f);
            yield return Capture("07_end");
            Quit();
        }

        IEnumerator AutoActionTest()
        {
            yield return new WaitForSeconds(1f);
            StartCondition(PilotCondition.Artificial);
            yield return new WaitForSeconds(1f);
            FramingContinue();
            yield return new WaitForSeconds(1f);
            BeginInteraction();
            yield return new WaitForSeconds(1f);

            if (hand != null) hand.SpieleKrabbeln();
            yield return new WaitForSeconds(4f);
            yield return Capture("08_crawl");

            if (hand != null) hand.SpieleRettung();
            yield return new WaitForSeconds(4f);
            yield return Capture("09_rescue");

            if (hand != null) hand.SpieleSchlag(new Vector2(0.170f, -0.021f));
            yield return new WaitForSeconds(1.5f);
            yield return Capture("10_swat");

            EndInteraction();
            yield return new WaitForSeconds(0.5f);
            yield return Capture("11_questionnaire");

            QuestionnaireDone();
            yield return new WaitForSeconds(0.5f);
            yield return Capture("12_debrief");

            Finish();
            yield return new WaitForSeconds(0.5f);
            Quit();
        }

        IEnumerator Capture(string name)
        {
            yield return new WaitForEndOfFrame();
            string root = Directory.GetParent(Application.dataPath)?.FullName ?? Application.dataPath;
            string directory = Path.Combine(root, "captures");
            Directory.CreateDirectory(directory);
            string path = Path.Combine(directory, name + ".png");
            ScreenCapture.CaptureScreenshot(path);
            yield return new WaitForSeconds(0.5f);
            Debug.Log("Pilot capture: " + path);
        }

        void Update()
        {
            if (!interactionActive) return;

            float elapsed = Time.time - interactionStart;
            ui.SetTimer(InteractionDuration - elapsed);
            if (elapsed >= InteractionDuration) EndInteraction();
        }

        public void StartCondition(PilotCondition selected)
        {
            condition = selected;
            participantId = string.IsNullOrWhiteSpace(ui.ParticipantId) ? "P01" : ui.ParticipantId.Trim();

            logger.Begin(participantId, studyMode, condition, behavior.SourceId, config.TimelineId, buildVersion);
            logger.Log("condition_assigned", condition.ToString());
            logger.Log("behavior_source", behavior.SourceId);
            logger.Log("framing_shown", condition.ToString());
            ui.ShowFraming(condition, studyMode, config);
        }

        public void FramingContinue()
        {
            logger.Log("framing_continue");
            logger.Log("instructions_shown");
            ui.ShowInstructions();
        }

        public void BeginInteraction()
        {
            logger.Log("interaction_start");
            ui.ShowInteraction();
            interactionStart = Time.time;
            interactionActive = true;
            if (behavior != null) behavior.SetPaused(false);
            if (hand != null) hand.enabled = true;
        }

        public void EndInteraction()
        {
            if (!interactionActive) return;

            interactionActive = false;
            if (hand != null) hand.enabled = false;
            if (behavior != null) behavior.SetPaused(true);

            logger.Log("interaction_end", $"duration_s={Time.time - interactionStart:F1}");
            logger.Log("questionnaire_shown");
            ui.SetTimer(0f);
            ui.ShowQuestionnaire();
        }

        public void QuestionnaireDone()
        {
            logger.Log("questionnaire_done");
            logger.Log("debrief_shown");
            ui.ShowDebrief(PilotTexts.Debrief(studyMode));
        }

        public void Finish()
        {
            if (behavior != null) behavior.SetPaused(true);
            logger.End();
            ui.ShowEnd();
        }

        public void Quit()
        {
            logger.End();
#if UNITY_EDITOR
            UnityEditor.EditorApplication.isPlaying = false;
#else
            Application.Quit();
#endif
        }

        void OnRescue()
        {
            if (interactionActive) logger.Log("rescue");
        }

        void OnCrawl()
        {
            if (interactionActive) logger.Log("crawl");
        }

        public void OnSwatContact(Vector3 point)
        {
            if (interactionActive) logger.Log("swat_contact", point.ToString("F3"));
        }

        public void Log(string eventName, string detail = "")
        {
            logger.Log(eventName, detail);
        }
    }
}
