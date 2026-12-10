using System;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem.UI;
using UnityEngine.UI;

namespace FlyStudy
{
    public sealed class PilotUI : MonoBehaviour
    {
        PilotController controller;
        Canvas canvas;

        GameObject welcomePanel;
        GameObject framingPanel;
        GameObject instructionsPanel;
        GameObject interactionPanel;
        GameObject questionnairePanel;
        GameObject debriefPanel;
        GameObject endPanel;

        Text framingTitle;
        Text framingBody;
        Text framingImageLabel;
        Text timerText;
        Text modeLabel;
        Text debriefBody;
        RawImage framingImage;
        InputField participantInput;

        public string ParticipantId => participantInput != null ? participantInput.text : string.Empty;

        public void Build(PilotController pilotController)
        {
            controller = pilotController;
            CreateCanvas();
            CreateWelcome();
            CreateFraming();
            CreateInstructions();
            CreateInteraction();
            CreateQuestionnaire();
            CreateDebrief();
            CreateEnd();
            HideAll();
            welcomePanel.SetActive(true);
        }

        public void ShowWelcome(StudyMode mode)
        {
            HideAll();
            welcomePanel.SetActive(true);
            if (modeLabel != null)
                modeLabel.text = mode == StudyMode.MainStudy
                    ? "Build: main study · realtime neural"
                    : "Build: protocol pilot · realtime pilot drive";
        }

        public void ShowFraming(PilotCondition condition, StudyMode mode, ExperimentConfig config)
        {
            HideAll();
            framingPanel.SetActive(true);
            framingTitle.text = PilotTexts.FramingTitle(condition);
            framingBody.text = PilotTexts.FramingBody(condition, mode);

            Texture2D texture = null;
            string texturePath = config != null ? config.FramingTexturePath(condition) : string.Empty;
            if (!string.IsNullOrEmpty(texturePath))
                texture = Resources.Load<Texture2D>(texturePath);

            if (texture != null)
            {
                framingImage.texture = texture;
                framingImage.color = Color.white;
                framingImageLabel.text = string.Empty;
            }
            else
            {
                framingImage.texture = Texture2D.whiteTexture;
                framingImage.color = condition == PilotCondition.Biological
                    ? new Color(0.10f, 0.22f, 0.42f, 1f)
                    : new Color(0.42f, 0.22f, 0.08f, 1f);
                framingImageLabel.text = PilotTexts.FramingImageLabel(condition);
            }
        }

        public void ShowInstructions()
        {
            HideAll();
            instructionsPanel.SetActive(true);
        }

        public void ShowInteraction()
        {
            HideAll();
            interactionPanel.SetActive(true);
            SetTimer(180f);
        }

        public void ShowQuestionnaire()
        {
            HideAll();
            questionnairePanel.SetActive(true);
        }

        public void ShowDebrief(string text)
        {
            HideAll();
            debriefPanel.SetActive(true);
            if (debriefBody != null) debriefBody.text = text;
        }

        public void ShowEnd()
        {
            HideAll();
            endPanel.SetActive(true);
        }

        public void SetTimer(float seconds)
        {
            if (timerText != null)
                timerText.text = "Time left: " + Mathf.CeilToInt(Mathf.Max(0f, seconds)) + " s";
        }

        void HideAll()
        {
            welcomePanel.SetActive(false);
            framingPanel.SetActive(false);
            instructionsPanel.SetActive(false);
            interactionPanel.SetActive(false);
            questionnairePanel.SetActive(false);
            debriefPanel.SetActive(false);
            endPanel.SetActive(false);
        }

        void CreateCanvas()
        {
            var go = new GameObject("PilotCanvas", typeof(Canvas), typeof(CanvasScaler), typeof(GraphicRaycaster));
            go.transform.SetParent(transform, false);

            canvas = go.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 100;

            var scaler = go.GetComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920f, 1080f);
            scaler.matchWidthOrHeight = 0.5f;
            scaler.matchWidthOrHeight = 0.5f;

            var eventSystem = FindFirstObjectByType<EventSystem>();
            if (eventSystem == null)
            {
                var esGo = new GameObject("EventSystem", typeof(EventSystem), typeof(InputSystemUIInputModule));
                esGo.GetComponent<InputSystemUIInputModule>().AssignDefaultActions();
            }
            else if (eventSystem.GetComponent<InputSystemUIInputModule>() == null)
            {
                var legacy = eventSystem.GetComponent<StandaloneInputModule>();
                if (legacy != null) Destroy(legacy);
                eventSystem.gameObject.AddComponent<InputSystemUIInputModule>().AssignDefaultActions();
            }
        }

        void CreateWelcome()
        {
            welcomePanel = MakePanel("Welcome", new Color(0.04f, 0.05f, 0.08f, 1f), true);

            var title = MakeText(welcomePanel.transform, "Title", "Virtual Fly Study", 56, TextAnchor.MiddleCenter, Color.white);
            Place(title.rectTransform, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(80f, -180f), new Vector2(-80f, -60f));

            var body = MakeText(
                welcomePanel.transform,
                "Body",
                "Experimenter: enter the participant ID and select the condition assigned in the randomization sheet.",
                28,
                TextAnchor.UpperCenter,
                new Color(0.85f, 0.88f, 0.95f));
            Place(body.rectTransform, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(180f, -320f), new Vector2(-180f, -190f));

            modeLabel = MakeText(welcomePanel.transform, "Mode", string.Empty, 22, TextAnchor.MiddleCenter, new Color(0.65f, 0.72f, 0.82f));
            Place(modeLabel.rectTransform, new Vector2(0f, 0f), new Vector2(1f, 0f), new Vector2(80f, 220f), new Vector2(-80f, 270f));

            participantInput = MakeInput(welcomePanel.transform, "ParticipantId", "e.g. P01");
            Place(participantInput.GetComponent<RectTransform>(), new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f), new Vector2(-220f, -40f), new Vector2(220f, 40f));

            var biological = MakeButton(welcomePanel.transform, "Biological", "Biological condition", () => controller.StartCondition(PilotCondition.Biological));
            Place(biological.GetComponent<RectTransform>(), new Vector2(0.5f, 0f), new Vector2(0.5f, 0f), new Vector2(-470f, 100f), new Vector2(-40f, 180f));

            var artificial = MakeButton(welcomePanel.transform, "Artificial", "Artificial condition", () => controller.StartCondition(PilotCondition.Artificial));
            Place(artificial.GetComponent<RectTransform>(), new Vector2(0.5f, 0f), new Vector2(0.5f, 0f), new Vector2(40f, 100f), new Vector2(470f, 180f));
        }

        void CreateFraming()
        {
            framingPanel = MakePanel("Framing", new Color(0.04f, 0.05f, 0.08f, 1f), true);

            framingTitle = MakeText(framingPanel.transform, "Title", string.Empty, 46, TextAnchor.MiddleCenter, Color.white);
            Place(framingTitle.rectTransform, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(80f, -160f), new Vector2(-80f, -60f));

            framingBody = MakeText(framingPanel.transform, "Body", string.Empty, 30, TextAnchor.UpperLeft, new Color(0.90f, 0.92f, 0.97f));
            Place(framingBody.rectTransform, new Vector2(0f, 0f), new Vector2(1f, 1f), new Vector2(180f, 620f), new Vector2(-180f, -190f));

            framingImage = MakeRawImage(framingPanel.transform, "FramingImage", new Color(0.10f, 0.22f, 0.42f, 1f));
            Place(framingImage.rectTransform, new Vector2(0.5f, 0f), new Vector2(0.5f, 0f), new Vector2(-400f, 190f), new Vector2(400f, 590f));

            framingImageLabel = MakeText(framingImage.transform, "Label", string.Empty, 28, TextAnchor.MiddleCenter, Color.white);
            Stretch(framingImageLabel.rectTransform);

            var next = MakeButton(framingPanel.transform, "Continue", "Continue", () => controller.FramingContinue());
            Place(next.GetComponent<RectTransform>(), new Vector2(0.5f, 0f), new Vector2(0.5f, 0f), new Vector2(-160f, 80f), new Vector2(160f, 150f));
        }

        void CreateInstructions()
        {
            instructionsPanel = MakePanel("Instructions", new Color(0.04f, 0.05f, 0.08f, 1f), true);

            var title = MakeText(instructionsPanel.transform, "Title", "Your interaction", 46, TextAnchor.MiddleCenter, Color.white);
            Place(title.rectTransform, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(80f, -160f), new Vector2(-80f, -60f));

            var body = MakeText(instructionsPanel.transform, "Body", PilotTexts.Instructions, 30, TextAnchor.UpperLeft, new Color(0.90f, 0.92f, 0.97f));
            Place(body.rectTransform, new Vector2(0f, 0f), new Vector2(1f, 1f), new Vector2(180f, 190f), new Vector2(-180f, -190f));

            var begin = MakeButton(instructionsPanel.transform, "Begin", "Begin", () => controller.BeginInteraction());
            Place(begin.GetComponent<RectTransform>(), new Vector2(0.5f, 0f), new Vector2(0.5f, 0f), new Vector2(-160f, 80f), new Vector2(160f, 150f));
        }

        void CreateInteraction()
        {
            interactionPanel = MakePanel("Interaction", new Color(0f, 0f, 0f, 0f), false);

            var topBar = MakeImage(interactionPanel.transform, "TopBar", new Color(0.03f, 0.03f, 0.04f, 0.94f));
            Place(topBar.rectTransform, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(0f, -64f), new Vector2(0f, 0f));

            timerText = MakeText(topBar.transform, "Timer", "Time left: 180 s", 26, TextAnchor.MiddleLeft, new Color(0.92f, 0.92f, 0.94f));
            Place(timerText.rectTransform, new Vector2(0f, 0f), new Vector2(0.5f, 1f), new Vector2(40f, 0f), new Vector2(0f, 0f));

            var done = MakeButton(topBar.transform, "Done", "Done", () => controller.EndInteraction());
            Place(done.GetComponent<RectTransform>(), new Vector2(1f, 0.5f), new Vector2(1f, 0.5f), new Vector2(-220f, -35f), new Vector2(-40f, 35f));

            var hint = MakeText(
                interactionPanel.transform,
                "Hint",
                "K: crawl on hand   \u2022   R: rescue   \u2022   Click on the table: swat",
                24,
                TextAnchor.MiddleCenter,
                new Color(1f, 1f, 1f, 0.92f));
            Place(hint.rectTransform, new Vector2(0f, 0f), new Vector2(1f, 0f), new Vector2(0f, 20f), new Vector2(0f, 80f));
        }

        void CreateQuestionnaire()
        {
            questionnairePanel = MakePanel("Questionnaire", new Color(0.04f, 0.05f, 0.08f, 1f), true);

            var title = MakeText(questionnairePanel.transform, "Title", "Questionnaire", 46, TextAnchor.MiddleCenter, Color.white);
            Place(title.rectTransform, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(80f, -160f), new Vector2(-80f, -60f));

            var body = MakeText(questionnairePanel.transform, "Body", PilotTexts.Questionnaire, 30, TextAnchor.MiddleCenter, new Color(0.90f, 0.92f, 0.97f));
            Place(body.rectTransform, new Vector2(0f, 0f), new Vector2(1f, 1f), new Vector2(180f, 220f), new Vector2(-180f, -190f));

            var next = MakeButton(questionnairePanel.transform, "Continue", "Continue", () => controller.QuestionnaireDone());
            Place(next.GetComponent<RectTransform>(), new Vector2(0.5f, 0f), new Vector2(0.5f, 0f), new Vector2(-160f, 80f), new Vector2(160f, 150f));
        }

        void CreateDebrief()
        {
            debriefPanel = MakePanel("Debrief", new Color(0.04f, 0.05f, 0.08f, 1f), true);

            var title = MakeText(debriefPanel.transform, "Title", "Debrief", 46, TextAnchor.MiddleCenter, Color.white);
            Place(title.rectTransform, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(80f, -160f), new Vector2(-80f, -60f));

            debriefBody = MakeText(debriefPanel.transform, "Body", string.Empty, 28, TextAnchor.UpperLeft, new Color(0.90f, 0.92f, 0.97f));
            Place(debriefBody.rectTransform, new Vector2(0f, 0f), new Vector2(1f, 1f), new Vector2(180f, 180f), new Vector2(-180f, -190f));

            var finish = MakeButton(debriefPanel.transform, "Finish", "Finish", () => controller.Finish());
            Place(finish.GetComponent<RectTransform>(), new Vector2(0.5f, 0f), new Vector2(0.5f, 0f), new Vector2(-160f, 80f), new Vector2(160f, 150f));
        }

        void CreateEnd()
        {
            endPanel = MakePanel("End", new Color(0.04f, 0.05f, 0.08f, 1f), true);

            var title = MakeText(endPanel.transform, "Title", "Thank you", 56, TextAnchor.MiddleCenter, Color.white);
            Place(title.rectTransform, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(80f, -200f), new Vector2(-80f, -80f));

            var body = MakeText(endPanel.transform, "Body", PilotTexts.End, 30, TextAnchor.MiddleCenter, new Color(0.90f, 0.92f, 0.97f));
            Place(body.rectTransform, new Vector2(0f, 0f), new Vector2(1f, 1f), new Vector2(180f, 260f), new Vector2(-180f, -220f));

            var quit = MakeButton(endPanel.transform, "Quit", "Quit", () => controller.Quit());
            Place(quit.GetComponent<RectTransform>(), new Vector2(0.5f, 0f), new Vector2(0.5f, 0f), new Vector2(-160f, 100f), new Vector2(160f, 170f));
        }

        GameObject MakePanel(string name, Color color, bool raycast)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image));
            go.transform.SetParent(canvas.transform, false);
            Stretch(go.GetComponent<RectTransform>());
            var image = go.GetComponent<Image>();
            image.color = color;
            image.raycastTarget = raycast;
            return go;
        }

        Image MakeImage(Transform parent, string name, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image));
            go.transform.SetParent(parent, false);
            var image = go.GetComponent<Image>();
            image.color = color;
            image.raycastTarget = true;
            return image;
        }

        RawImage MakeRawImage(Transform parent, string name, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(RawImage));
            go.transform.SetParent(parent, false);
            var raw = go.GetComponent<RawImage>();
            raw.texture = Texture2D.whiteTexture;
            raw.color = color;
            raw.raycastTarget = false;
            return raw;
        }

        Text MakeText(Transform parent, string name, string text, int size, TextAnchor anchor, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Text));
            go.transform.SetParent(parent, false);
            var label = go.GetComponent<Text>();
            label.font = BuiltInFont();
            label.fontSize = size;
            label.text = text;
            label.color = color;
            label.alignment = anchor;
            label.horizontalOverflow = HorizontalWrapMode.Wrap;
            label.verticalOverflow = VerticalWrapMode.Overflow;
            label.raycastTarget = false;
            return label;
        }

        Button MakeButton(Transform parent, string name, string text, Action onClick)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image), typeof(Button));
            go.transform.SetParent(parent, false);
            var image = go.GetComponent<Image>();
            image.color = new Color(0.52f, 0.24f, 0.12f, 1f);
            var button = go.GetComponent<Button>();
            button.targetGraphic = image;
            button.onClick.AddListener(() => onClick());
            var label = MakeText(go.transform, "Label", text, 28, TextAnchor.MiddleCenter, Color.white);
            Stretch(label.rectTransform);
            return button;
        }

        InputField MakeInput(Transform parent, string name, string placeholder)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image), typeof(InputField));
            go.transform.SetParent(parent, false);
            var background = go.GetComponent<Image>();
            background.color = Color.white;
            background.raycastTarget = true;

            var input = go.GetComponent<InputField>();
            input.targetGraphic = background;
            input.characterLimit = 12;

            var text = MakeText(go.transform, "Text", string.Empty, 30, TextAnchor.MiddleLeft, Color.black);
            Stretch(text.rectTransform);
            text.rectTransform.offsetMin = new Vector2(16f, 0f);
            text.rectTransform.offsetMax = new Vector2(-16f, 0f);
            text.horizontalOverflow = HorizontalWrapMode.Overflow;
            text.supportRichText = false;

            var hint = MakeText(go.transform, "Placeholder", placeholder, 30, TextAnchor.MiddleLeft, new Color(0f, 0f, 0f, 0.35f));
            Stretch(hint.rectTransform);
            hint.rectTransform.offsetMin = new Vector2(16f, 0f);
            hint.rectTransform.offsetMax = new Vector2(-16f, 0f);
            hint.horizontalOverflow = HorizontalWrapMode.Overflow;

            input.textComponent = text;
            input.placeholder = hint;
            return input;
        }

        static Font BuiltInFont()
        {
            var font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            if (font == null) font = Resources.GetBuiltinResource<Font>("Arial.ttf");
            return font;
        }

        static void Stretch(RectTransform rect)
        {
            rect.anchorMin = Vector2.zero;
            rect.anchorMax = Vector2.one;
            rect.offsetMin = Vector2.zero;
            rect.offsetMax = Vector2.zero;
        }

        static void Place(RectTransform rect, Vector2 anchorMin, Vector2 anchorMax, Vector2 offsetMin, Vector2 offsetMax)
        {
            rect.anchorMin = anchorMin;
            rect.anchorMax = anchorMax;
            rect.offsetMin = offsetMin;
            rect.offsetMax = offsetMax;
        }
    }
}
