using Fruchtfliege.Handaktionen;
using Fruchtfliege.Nahaufnahme;
using UnityEngine;

namespace FlyStudy
{
    [DefaultExecutionOrder(200)]
    public sealed class NeuralClipFlyBehavior : MonoBehaviour, IFlyBehaviorSource
    {
        PilotController controller;
        HandaktionenSteuerung hand;
        FliegenAnimationenV3 animations;
        Transform fly;
        Transform proboscis;
        Quaternion proboscisBaseRotation;
        Transform mouth;
        Quaternion mouthBaseRotation;
        AnimationClip feedingClip;
        BehaviorTimeline timeline;
        float time;
        float currentFeeding;
        bool paused;

        public string SourceId => timeline != null ? "neural-mn9" : "neural-missing";
        public bool Ready => timeline != null;

        public void Initialize(PilotController pilotController, HandaktionenSteuerung handController, FliegenAnimationenV3 animationController, ExperimentConfig config)
        {
            controller = pilotController;
            hand = handController;
            animations = animationController;

            if (hand == null)
            {
                Debug.LogError("NeuralClipFlyBehavior: no HandaktionenSteuerung found.");
                return;
            }

            hand.demoFlug = false;
            fly = hand.fliege;
            if (fly == null)
            {
                Debug.LogError("NeuralClipFlyBehavior: no fly root found.");
                return;
            }

            string path = config != null ? config.timelineResourcePath : "Timelines/mn9_feeding_v1";
            TextAsset asset = Resources.Load<TextAsset>(path);
            if (asset == null)
            {
                Debug.LogError($"NeuralClipFlyBehavior: timeline not found at Resources/{path}.json");
                return;
            }

            timeline = JsonUtility.FromJson<BehaviorTimeline>(asset.text);
            if (timeline == null || timeline.frames == null || timeline.frames.Length < 2)
            {
                Debug.LogError("NeuralClipFlyBehavior: timeline is empty or invalid.");
                timeline = null;
                return;
            }

            fly.localPosition = new Vector3(0.12f, 0.03f, -0.12f);
            fly.localRotation = Quaternion.Euler(0f, -10f, 0f);

            CreateFoodDrop();

            feedingClip = config != null ? config.feedingClip : null;
            if (animations != null) animations.drink = feedingClip;

            Transform rig = animations != null && animations.rig != null ? animations.rig.transform : null;
            proboscis = FindDeep(rig, "proboscis");
            if (proboscis != null)
            {
                proboscisBaseRotation = proboscis.localRotation;
                Debug.Log("NeuralClipFlyBehavior: proboscis bone found: " + proboscis.name);
            }
            else
            {
                mouth = FindDeep(rig, "mouth");
                if (mouth != null) mouthBaseRotation = mouth.localRotation;
                Debug.LogWarning("NeuralClipFlyBehavior: proboscis bone not found; using the Mouth bone and a body lean for feeding.");
            }

            if (feedingClip != null)
                Debug.Log($"NeuralClipFlyBehavior: feeding clip found: {feedingClip.name} ({feedingClip.length:F2}s)");
            else
                Debug.LogWarning("NeuralClipFlyBehavior: feeding clip not assigned; keeping the body lean and Mouth fallback.");

            Debug.Log($"NeuralClipFlyBehavior: loaded {path}; frames={timeline.frames.Length}; duration={timeline.duration}s; source={timeline.source}");
        }

        public void SetPaused(bool value)
        {
            paused = value;
        }

        void Update()
        {
            if (animations != null) animations.overrideMode = -1;

            if (timeline == null || paused || hand == null || fly == null || !fly.gameObject.activeSelf || hand.AktionAktiv)
                return;

            time += Time.deltaTime;
            if (time > timeline.duration) time = 0f;

            Sample(time, out float x, out float y, out float z, out float yaw, out float feeding);
            float bob = 0.002f * Mathf.Sin(time * 18f) * feeding;
            fly.localPosition = new Vector3(x, y - 0.004f * feeding + bob, z);
            fly.localRotation = Quaternion.Euler(-16f * feeding, yaw, 0f);

            string state = feeding >= 0.55f ? "feed" : (feeding >= 0.25f ? "groom" : "walk");
            currentFeeding = feeding;
            if (animations != null)
                animations.overrideMode = state == "walk" ? 1 : (state == "feed" && feedingClip != null ? 3 : 2);
        }

        void CreateFoodDrop()
        {
            if (hand == null) return;
            var drop = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            drop.name = "FoodDrop";
            drop.transform.SetParent(hand.transform, false);
            drop.transform.localPosition = new Vector3(0.12f, 0.008f, -0.12f);
            drop.transform.localScale = new Vector3(0.020f, 0.006f, 0.016f);

            var collider = drop.GetComponent<Collider>();
            if (collider != null) Destroy(collider);

            var renderer = drop.GetComponent<Renderer>();
            if (renderer != null)
            {
                Shader shader = Shader.Find("Universal Render Pipeline/Lit");
                if (shader == null) shader = Shader.Find("Standard");
                var material = new Material(shader);
                var color = new Color(1f, 0.38f, 0.06f, 1f);
                material.color = color;
                if (material.HasProperty("_BaseColor")) material.SetColor("_BaseColor", color);
                if (material.HasProperty("_Smoothness")) material.SetFloat("_Smoothness", 0.85f);
                if (material.HasProperty("_Glossiness")) material.SetFloat("_Glossiness", 0.85f);
                renderer.material = material;
                renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            }
        }

        void LateUpdate()
        {
            if (timeline == null || paused || hand == null || fly == null) return;
            if (!fly.gameObject.activeSelf || hand.AktionAktiv) return;

            if (proboscis != null)
                proboscis.localRotation = proboscisBaseRotation * Quaternion.Euler(-35f * currentFeeding, 0f, 0f);
            else if (feedingClip == null && mouth != null)
                mouth.localRotation = mouthBaseRotation * Quaternion.Euler(-12f * currentFeeding, 0f, 0f);
        }

        void Sample(float t, out float x, out float y, out float z, out float yaw, out float feeding)
        {
            BehaviorFrame[] frames = timeline.frames;
            if (t <= frames[0].t)
            {
                x = frames[0].x; y = frames[0].y; z = frames[0].z; yaw = frames[0].yaw; feeding = frames[0].feeding;
                return;
            }

            for (int i = 0; i < frames.Length - 1; i++)
            {
                BehaviorFrame a = frames[i];
                BehaviorFrame b = frames[i + 1];
                if (t < a.t || t > b.t) continue;

                float span = Mathf.Max(0.0001f, b.t - a.t);
                float k = Mathf.Clamp01((t - a.t) / span);
                x = Mathf.Lerp(a.x, b.x, k);
                y = Mathf.Lerp(a.y, b.y, k);
                z = Mathf.Lerp(a.z, b.z, k);
                yaw = Mathf.LerpAngle(a.yaw, b.yaw, k);
                feeding = Mathf.Lerp(a.feeding, b.feeding, k);
                return;
            }

            BehaviorFrame last = frames[frames.Length - 1];
            x = last.x; y = last.y; z = last.z; yaw = last.yaw; feeding = last.feeding;
        }

        static Transform FindDeep(Transform root, string contains)
        {
            if (root == null) return null;
            string needle = contains.ToLowerInvariant();
            Transform partial = null;
            foreach (Transform t in root.GetComponentsInChildren<Transform>(true))
            {
                string name = t.name.ToLowerInvariant();
                if (name == needle) return t;
                if (partial == null && name.Contains(needle)) partial = t;
            }
            return partial;
        }
    }
}
