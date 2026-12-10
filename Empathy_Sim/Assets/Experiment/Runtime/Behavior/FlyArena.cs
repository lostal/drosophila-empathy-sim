using System;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

namespace FlyStudy.Behavior
{
    /// <summary>
    /// Builds the macro arena at runtime: a lit paper disc, food, warm studio
    /// lights, a clean backdrop, a close camera with depth of field, and soft
    /// contact shadows for the fly and the hand. Nothing here edits imported
    /// art; everything is created as scene children at play time.
    /// </summary>
    public sealed class FlyArena : MonoBehaviour
    {
        public const float SurfaceY = 0.006f;
        const float BrushTiltDegrees = 55f;

        public Vector2 Center = new Vector2(0.130f, -0.100f);
        public float Radius = 0.108f;
        public Vector2 FoodPoint = new Vector2(0.086f, -0.146f);

        /// <summary>Second droplet on the apple, distinct from the sweet juice drop.</summary>
        public Vector2 BitterPoint = new Vector2(0.062f, -0.132f);

        /// <summary>Surface distance at which the fly tastes the bitter droplet.</summary>
        public const float BitterContactRadius = 0.018f;

        public Vector2 Min => Center - new Vector2(Radius * 0.92f, Radius * 0.92f);
        public Vector2 Max => Center + new Vector2(Radius * 0.92f, Radius * 0.92f);
        public Transform Food { get; private set; }
        public Transform BitterDrop { get; private set; }
        public Camera Camera { get; private set; }
        public Transform Perch { get; private set; }
        public Transform BrushTip { get; private set; }
        public Transform BrushPerch { get; private set; }
        public bool HasBrushTool { get; private set; }

        Transform root;
        Transform handRoot;
        Transform palm;
        Transform brushRoot;
        Transform brushTip;
        Transform brushPerch;
        Transform flyShadow;
        Transform handShadow;
        Material flyShadowMaterial;
        Material handShadowMaterial;
        float flyShadowBase = 0.045f;

        Vector3 cameraBasePosition;
        Vector3 cameraBaseTarget;
        Vector3 highFocus;
        float cameraHighBlend;
        bool highFraming;

        public void Build(Transform handRoot, Camera camera, Transform palm, Transform[] fingertips,
            Transform rightHand, Transform forearm, bool useBrushTool)
        {
            this.handRoot = handRoot;
            this.palm = palm;
            if (handRoot == null || camera == null)
            {
                Debug.LogError("FlyArena: hand root or camera missing.");
                return;
            }

            root = new GameObject("Fly Arena (runtime)").transform;
            root.SetParent(handRoot, false);
            root.localPosition = Vector3.zero;
            root.localRotation = Quaternion.identity;
            root.localScale = Vector3.one;

            BuildSurface();
            BuildBackdrop();
            BuildFood();
            BuildBitterDrop();
            BuildCrumbs();
            BuildLights(handRoot);
            BuildCamera(handRoot, camera);
            BuildPostProcessing();
            BuildShadows(handRoot, palm, fingertips);
            if (useBrushTool) BuildBrushTool(handRoot, palm, rightHand, forearm);
            HideLegacyObjects(handRoot);
        }

        public void SetHighFraming(bool high, Vector3 focusLocal)
        {
            highFraming = high;
            if (high) highFocus = focusLocal;
        }

        public void Tick(Vector3 flyLocalPosition, float speed01, float handProximity01, Vector3 handLocalPosition)
        {
            UpdateBrushTool();
            UpdateCameraFraming();
            if (flyShadow == null) return;

            float height = Mathf.Max(0f, flyLocalPosition.y - SurfaceY);
            float scale = flyShadowBase * (1f + height * 5f) * (1f + speed01 * 0.12f);
            flyShadow.localPosition = new Vector3(flyLocalPosition.x, SurfaceY + 0.0008f, flyLocalPosition.z);
            flyShadow.localScale = new Vector3(scale, scale, 1f);
            SetAlpha(flyShadowMaterial, Mathf.Lerp(0.52f, 0.16f, Mathf.Clamp01(height / 0.06f)));

            if (handShadow != null)
            {
                float proximity = Mathf.Clamp01(handProximity01);
                float handHeight = Mathf.Max(0f, handLocalPosition.y - SurfaceY);
                float size = Mathf.Lerp(0.07f, 0.15f, Mathf.Clamp01(handHeight / 0.12f));
                handShadow.localPosition = new Vector3(handLocalPosition.x, SurfaceY + 0.0012f, handLocalPosition.z);
                handShadow.localScale = new Vector3(size, size * 0.82f, 1f);
                SetAlpha(handShadowMaterial, 0.10f + 0.40f * proximity);
            }
        }

        public void SetPerchFromPalm(Transform palm)
        {
            Perch = palm;
        }

        void BuildSurface()
        {
            var disc = new GameObject("Arena surface");
            disc.transform.SetParent(root, false);
            disc.transform.localPosition = new Vector3(Center.x, SurfaceY - 0.004f, Center.y);

            var filter = disc.AddComponent<MeshFilter>();
            filter.sharedMesh = BuildDiscMesh(Radius, 0.008f, 96);
            var renderer = disc.AddComponent<MeshRenderer>();
            Shader shader = LitShader();
            var material = new Material(shader) { name = "Arena paper" };
            SetColor(material, new Color(0.47f, 0.425f, 0.355f));
            SetFloat(material, "_Smoothness", 0.10f);
            SetFloat(material, "_Metallic", 0f);
            Texture2D grain = GrainTexture(256, 7311);
            SetTexture(material, "_BaseMap", grain);
            SetTexture(material, "_MainTex", grain);
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = ShadowCastingMode.On;
            renderer.receiveShadows = true;

            // Soft grounding under the disc, so it sits on the table instead of floating.
            var grounded = MakeShadowQuad(root, "Arena grounding", new Color(0f, 0f, 0f, 0.32f), out Material groundingMaterial);
            grounded.localPosition = new Vector3(Center.x, 0.0005f, Center.y);
            grounded.localScale = new Vector3(Radius * 3.1f, Radius * 2.7f, 1f);
            SetAlpha(groundingMaterial, 0.32f);
        }

        void BuildBackdrop()
        {
            var backdrop = GameObject.CreatePrimitive(PrimitiveType.Quad);
            backdrop.name = "Clean backdrop";
            backdrop.transform.SetParent(root, false);
            backdrop.transform.localPosition = new Vector3(Center.x, 0.20f, 0.175f);
            backdrop.transform.localRotation = Quaternion.identity;
            backdrop.transform.localScale = new Vector3(0.85f, 0.42f, 1f);
            var collider = backdrop.GetComponent<Collider>();
            if (collider != null) Destroy(collider);

            var renderer = backdrop.GetComponent<MeshRenderer>();
            var material = new Material(LitShader()) { name = "Backdrop linen" };
            SetColor(material, new Color(1f, 1f, 1f));
            SetFloat(material, "_Smoothness", 0.08f);
            Texture2D backdropTexture = BackdropTexture(256, 256);
            SetTexture(material, "_BaseMap", backdropTexture);
            SetTexture(material, "_MainTex", backdropTexture);
            if (material.HasProperty("_EmissionColor"))
            {
                material.EnableKeyword("_EMISSION");
                material.SetColor("_EmissionColor", new Color(0.20f, 0.16f, 0.12f));
            }
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            renderer.receiveShadows = false;
        }

        void BuildFood()
        {
            // A slice of apple: red skin, pale flesh, and a drop of juice on top.
            var skin = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            skin.name = "Apple skin";
            skin.transform.SetParent(root, false);
            skin.transform.localPosition = new Vector3(FoodPoint.x, SurfaceY + 0.0020f, FoodPoint.y);
            skin.transform.localScale = new Vector3(0.100f, 0.0022f, 0.092f);
            var skinCollider = skin.GetComponent<Collider>();
            if (skinCollider != null) Destroy(skinCollider);
            var skinRenderer = skin.GetComponent<MeshRenderer>();
            var skinMaterial = new Material(LitShader()) { name = "Apple skin" };
            SetColor(skinMaterial, new Color(0.46f, 0.06f, 0.045f));
            SetFloat(skinMaterial, "_Smoothness", 0.52f);
            skinRenderer.sharedMaterial = skinMaterial;
            skinRenderer.shadowCastingMode = ShadowCastingMode.On;

            var flesh = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            flesh.name = "Apple flesh";
            flesh.transform.SetParent(root, false);
            flesh.transform.localPosition = new Vector3(FoodPoint.x, SurfaceY + 0.0026f, FoodPoint.y);
            flesh.transform.localScale = new Vector3(0.094f, 0.0022f, 0.086f);
            var fleshCollider = flesh.GetComponent<Collider>();
            if (fleshCollider != null) Destroy(fleshCollider);
            var fleshRenderer = flesh.GetComponent<MeshRenderer>();
            var fleshMaterial = new Material(LitShader()) { name = "Apple flesh" };
            SetColor(fleshMaterial, new Color(0.84f, 0.68f, 0.30f));
            SetFloat(fleshMaterial, "_Smoothness", 0.22f);
            fleshRenderer.sharedMaterial = fleshMaterial;
            fleshRenderer.shadowCastingMode = ShadowCastingMode.On;

            var droplet = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            droplet.name = "Juice drop";
            droplet.transform.SetParent(root, false);
            droplet.transform.localPosition = new Vector3(FoodPoint.x + 0.012f, SurfaceY + 0.0052f, FoodPoint.y - 0.008f);
            droplet.transform.localScale = new Vector3(0.006f, 0.002f, 0.005f);
            var dropCollider = droplet.GetComponent<Collider>();
            if (dropCollider != null) Destroy(dropCollider);
            var dropRenderer = droplet.GetComponent<MeshRenderer>();
            var dropMaterial = new Material(LitShader()) { name = "Juice amber" };
            SetColor(dropMaterial, new Color(0.55f, 0.22f, 0.03f));
            SetFloat(dropMaterial, "_Smoothness", 0.95f);
            SetFloat(dropMaterial, "_Metallic", 0f);
            if (dropMaterial.HasProperty("_EmissionColor"))
            {
                dropMaterial.EnableKeyword("_EMISSION");
                dropMaterial.SetColor("_EmissionColor", new Color(0.030f, 0.009f, 0.001f));
            }
            dropRenderer.sharedMaterial = dropMaterial;
            dropRenderer.shadowCastingMode = ShadowCastingMode.On;

            var sparkle = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            sparkle.name = "Juice highlight";
            sparkle.transform.SetParent(droplet.transform, false);
            sparkle.transform.localPosition = new Vector3(-0.20f, 0.22f, -0.18f);
            sparkle.transform.localScale = new Vector3(0.24f, 0.18f, 0.24f);
            var sparkleCollider = sparkle.GetComponent<Collider>();
            if (sparkleCollider != null) Destroy(sparkleCollider);
            var sparkleRenderer = sparkle.GetComponent<MeshRenderer>();
            var sparkleMaterial = new Material(LitShader()) { name = "Juice specular" };
            SetColor(sparkleMaterial, new Color(0.98f, 0.82f, 0.56f));
            SetFloat(sparkleMaterial, "_Smoothness", 1f);
            sparkleRenderer.sharedMaterial = sparkleMaterial;
            sparkleRenderer.shadowCastingMode = ShadowCastingMode.Off;

            Food = droplet.transform;
        }

        void BuildBitterDrop()
        {
            // A second droplet on the same apple slice, opposite the juice drop:
            // dark blue so participants can tell the tastes apart. The sweet
            // apple and its juice drop are unchanged.
            var droplet = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            droplet.name = "Bitter drop";
            droplet.transform.SetParent(root, false);
            droplet.transform.localPosition = new Vector3(BitterPoint.x, SurfaceY + 0.0052f, BitterPoint.y);
            droplet.transform.localScale = new Vector3(0.006f, 0.002f, 0.005f);
            var dropCollider = droplet.GetComponent<Collider>();
            if (dropCollider != null) Destroy(dropCollider);
            var dropRenderer = droplet.GetComponent<MeshRenderer>();
            var dropMaterial = new Material(LitShader()) { name = "Bitter blue" };
            SetColor(dropMaterial, new Color(0.02f, 0.05f, 0.22f));
            SetFloat(dropMaterial, "_Smoothness", 0.95f);
            SetFloat(dropMaterial, "_Metallic", 0f);
            if (dropMaterial.HasProperty("_EmissionColor"))
            {
                dropMaterial.EnableKeyword("_EMISSION");
                dropMaterial.SetColor("_EmissionColor", new Color(0.001f, 0.003f, 0.012f));
            }
            dropRenderer.sharedMaterial = dropMaterial;
            dropRenderer.shadowCastingMode = ShadowCastingMode.On;

            var sparkle = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            sparkle.name = "Bitter highlight";
            sparkle.transform.SetParent(droplet.transform, false);
            sparkle.transform.localPosition = new Vector3(-0.20f, 0.22f, -0.18f);
            sparkle.transform.localScale = new Vector3(0.24f, 0.18f, 0.24f);
            var sparkleCollider = sparkle.GetComponent<Collider>();
            if (sparkleCollider != null) Destroy(sparkleCollider);
            var sparkleRenderer = sparkle.GetComponent<MeshRenderer>();
            var sparkleMaterial = new Material(LitShader()) { name = "Bitter specular" };
            SetColor(sparkleMaterial, new Color(0.62f, 0.74f, 0.98f));
            SetFloat(sparkleMaterial, "_Smoothness", 1f);
            sparkleRenderer.sharedMaterial = sparkleMaterial;
            sparkleRenderer.shadowCastingMode = ShadowCastingMode.Off;

            BitterDrop = droplet.transform;
        }

        void BuildCrumbs()
        {
            var rng = new FlyRng(0xA71E5u);
            var crumbs = new GameObject("Crumbs").transform;
            crumbs.SetParent(root, false);
            var material = new Material(LitShader()) { name = "Crumbs" };
            SetColor(material, new Color(0.72f, 0.64f, 0.50f));
            SetFloat(material, "_Smoothness", 0.18f);

            for (int i = 0; i < 14; i++)
            {
                Vector2 point;
                int guard = 0;
                do
                {
                    float angle = rng.Range(0f, Mathf.PI * 2f);
                    float distance = Mathf.Sqrt(rng.Value) * (Radius * 0.88f);
                    point = Center + new Vector2(Mathf.Cos(angle), Mathf.Sin(angle)) * distance;
                    guard++;
                } while (((point - FoodPoint).sqrMagnitude < 0.0004f ||
                          (point - BitterPoint).sqrMagnitude < 0.0001f) && guard < 8);

                var crumb = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                crumb.name = "Crumb";
                crumb.transform.SetParent(crumbs, false);
                float size = rng.Range(0.0012f, 0.0034f);
                crumb.transform.localPosition = new Vector3(point.x, SurfaceY + size * 0.45f, point.y);
                crumb.transform.localScale = new Vector3(size, size * 0.55f, size * 0.85f);
                crumb.transform.localRotation = Quaternion.Euler(0f, rng.Range(0f, 360f), 0f);
                var collider = crumb.GetComponent<Collider>();
                if (collider != null) Destroy(collider);
                var renderer = crumb.GetComponent<MeshRenderer>();
                renderer.sharedMaterial = material;
                renderer.shadowCastingMode = i % 3 == 0 ? ShadowCastingMode.On : ShadowCastingMode.Off;
            }
        }

        void BuildLights(Transform handRoot)
        {
            foreach (Light light in handRoot.GetComponentsInChildren<Light>(true))
            {
                if (light.name == "Hauptlicht")
                {
                    light.intensity = 0.55f;
                    light.color = new Color(1f, 0.95f, 0.90f);
                }
                else if (light.name == "Aufhellung")
                {
                    light.intensity = 0.18f;
                }
            }

            var key = new GameObject("Arena key").AddComponent<Light>();
            key.name = "Arena key";
            key.transform.SetParent(root, false);
            key.transform.localPosition = new Vector3(Center.x - 0.035f, 0.30f, Center.y - 0.20f);
            key.transform.localRotation = Quaternion.LookRotation(new Vector3(Center.x, SurfaceY, Center.y - 0.02f) - key.transform.localPosition);
            key.type = LightType.Spot;
            key.color = new Color(1f, 0.95f, 0.90f);
            key.intensity = 0.90f;
            key.range = 1.1f;
            key.spotAngle = 58f;
            key.innerSpotAngle = 28f;
            key.shadows = LightShadows.Soft;
            key.shadowStrength = 0.55f;

            var fill = new GameObject("Arena fill").AddComponent<Light>();
            fill.transform.SetParent(root, false);
            fill.transform.localPosition = new Vector3(Center.x - 0.24f, 0.16f, Center.y - 0.02f);
            fill.type = LightType.Point;
            fill.color = new Color(0.55f, 0.66f, 0.88f);
            fill.intensity = 0.28f;
            fill.range = 0.75f;
            fill.shadows = LightShadows.None;

            var rim = new GameObject("Arena rim").AddComponent<Light>();
            rim.transform.SetParent(root, false);
            rim.transform.localPosition = new Vector3(Center.x + 0.18f, 0.10f, Center.y + 0.10f);
            rim.type = LightType.Point;
            rim.color = new Color(1f, 0.58f, 0.32f);
            rim.intensity = 0.45f;
            rim.range = 0.45f;
            rim.shadows = LightShadows.None;

            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(0.14f, 0.125f, 0.11f);
        }

        void BuildCamera(Transform handRoot, Camera camera)
        {
            Camera = camera;
            camera.enabled = true;
            camera.tag = "MainCamera";
            camera.usePhysicalProperties = true;
            camera.sensorSize = new Vector2(36f, 20.25f);
            camera.gateFit = Camera.GateFitMode.Horizontal;
            camera.focalLength = 40f;
            camera.lensShift = Vector2.zero;
            camera.nearClipPlane = 0.02f;
            camera.farClipPlane = 4f;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.055f, 0.040f, 0.032f);
            camera.allowHDR = true;
            camera.allowMSAA = true;

            cameraBasePosition = new Vector3(Center.x + 0.002f, 0.320f, Center.y - 0.280f);
            cameraBaseTarget = new Vector3(Center.x, SurfaceY + 0.008f, Center.y + 0.018f);
            highFocus = new Vector3(Center.x, 0f, Center.y);
            camera.transform.localPosition = cameraBasePosition;
            camera.transform.localRotation = Quaternion.LookRotation(cameraBaseTarget - cameraBasePosition, Vector3.up);

            var data = camera.GetUniversalAdditionalCameraData();
            if (data != null)
            {
                data.renderPostProcessing = true;
                data.antialiasing = AntialiasingMode.SubpixelMorphologicalAntiAliasing;
                data.antialiasingQuality = AntialiasingQuality.High;
            }
        }

        void BuildPostProcessing()
        {
            var go = new GameObject("Arena post");
            go.transform.SetParent(root, false);
            var volume = go.AddComponent<Volume>();
            volume.isGlobal = true;
            volume.priority = 25f;

            var profile = ScriptableObject.CreateInstance<VolumeProfile>();
            volume.sharedProfile = profile;

            var dof = profile.Add<DepthOfField>(true);
            dof.active = true;
            dof.mode.Override(DepthOfFieldMode.Bokeh);
            dof.focusDistance.Override(0.34f);
            dof.aperture.Override(8f);
            dof.focalLength.Override(46f);
            dof.bladeCount.Override(6);
            dof.bladeCurvature.Override(0.9f);
            dof.bladeRotation.Override(0f);

            var color = profile.Add<ColorAdjustments>(true);
            color.active = true;
            color.postExposure.Override(-0.05f);
            color.contrast.Override(6f);
            color.saturation.Override(4f);
            color.colorFilter.Override(new Color(1f, 0.98f, 0.95f));

            var vignette = profile.Add<Vignette>(true);
            vignette.active = true;
            vignette.intensity.Override(0.23f);
            vignette.smoothness.Override(0.48f);
            vignette.color.Override(new Color(0.07f, 0.045f, 0.03f));
        }

        void BuildShadows(Transform handRoot, Transform palm, Transform[] fingertips)
        {
            flyShadow = MakeShadowQuad(root, "Fly contact shadow", new Color(0f, 0f, 0f, 0.42f), out flyShadowMaterial);
            handShadow = MakeShadowQuad(root, "Hand penumbra", new Color(0f, 0f, 0f, 0.22f), out handShadowMaterial);
            handShadow.localScale = new Vector3(0.10f, 0.08f, 1f);
            if (palm != null) Perch = palm;
        }

        Transform MakeShadowQuad(Transform parent, string name, Color color, out Material material)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.localRotation = Quaternion.Euler(90f, 0f, 0f);

            var mesh = new Mesh { name = name };
            mesh.vertices = new[]
            {
                new Vector3(-0.5f, -0.5f, 0f), new Vector3(0.5f, -0.5f, 0f),
                new Vector3(0.5f, 0.5f, 0f), new Vector3(-0.5f, 0.5f, 0f)
            };
            mesh.uv = new[] { new Vector2(0f, 0f), new Vector2(1f, 0f), new Vector2(1f, 1f), new Vector2(0f, 1f) };
            mesh.triangles = new[] { 0, 2, 1, 0, 3, 2 };
            mesh.RecalculateBounds();
            go.AddComponent<MeshFilter>().sharedMesh = mesh;

            Shader shader = Shader.Find("Sprites/Default");
            if (shader == null) shader = Shader.Find("UI/Default");
            material = new Material(shader) { name = name + " material" };
            material.mainTexture = RadialAlphaTexture(128);
            material.color = color;
            var renderer = go.AddComponent<MeshRenderer>();
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            renderer.receiveShadows = false;
            return go.transform;
        }

        void BuildBrushTool(Transform handRoot, Transform palm, Transform rightHand, Transform forearm)
        {
            if (handRoot == null || palm == null || rightHand == null) return;

            // The authored hand is a low-poly demo asset. In macro close-up its
            // sausage fingers are the weakest visual, so the interaction is
            // presented as an entomologist's soft brush: the forearm stays as the
            // anchor, the palm/fingers are hidden, and a procedural brush follows
            // the same animated palm. This changes no art asset.
            foreach (Renderer renderer in rightHand.GetComponentsInChildren<Renderer>(true))
            {
                if (renderer == null) continue;
                renderer.enabled = false;
            }

            brushRoot = new GameObject("Soft brush tool").transform;
            brushRoot.SetParent(handRoot, false);
            brushRoot.localPosition = handRoot.InverseTransformPoint(palm.position);
            brushRoot.localRotation = Quaternion.identity;

            Material leather = MakeMaterial("Brush grip", new Color(0.16f, 0.10f, 0.075f), 0.32f, 0f);
            Material walnut = MakeMaterial("Brush handle", new Color(0.26f, 0.14f, 0.08f), 0.18f, 0f);
            Material brass = MakeMaterial("Brush ferrule", new Color(0.72f, 0.55f, 0.28f), 0.72f, 1f);
            Material bristle = MakeMaterial("Brush bristles", new Color(0.87f, 0.79f, 0.63f), 0.06f, 0f);

            var grip = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            grip.name = "Brush grip";
            grip.transform.SetParent(brushRoot, false);
            grip.transform.localPosition = new Vector3(0f, 0.006f, 0f);
            grip.transform.localScale = new Vector3(0.024f, 0.0275f, 0.024f);
            StripCollider(grip);
            grip.GetComponent<MeshRenderer>().sharedMaterial = leather;

            var handle = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            handle.name = "Brush handle";
            handle.transform.SetParent(brushRoot, false);
            handle.transform.localPosition = new Vector3(0f, 0.055f, 0f);
            handle.transform.localScale = new Vector3(0.0095f, 0.060f, 0.0095f);
            StripCollider(handle);
            handle.GetComponent<MeshRenderer>().sharedMaterial = walnut;

            var ferrule = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            ferrule.name = "Brush ferrule";
            ferrule.transform.SetParent(brushRoot, false);
            ferrule.transform.localPosition = new Vector3(0f, -0.016f, 0f);
            ferrule.transform.localScale = new Vector3(0.014f, 0.006f, 0.014f);
            StripCollider(ferrule);
            ferrule.GetComponent<MeshRenderer>().sharedMaterial = brass;

            var bristles = new GameObject("Brush bristles");
            bristles.transform.SetParent(brushRoot, false);
            bristles.transform.localPosition = new Vector3(0f, -0.020f, 0f);
            bristles.AddComponent<MeshFilter>().sharedMesh = MakeBrushBristleMesh(0.016f, 0.009f, 0.024f, 24);
            var bristleRenderer = bristles.AddComponent<MeshRenderer>();
            bristleRenderer.sharedMaterial = bristle;
            bristleRenderer.shadowCastingMode = ShadowCastingMode.On;

            brushTip = new GameObject("Brush tip").transform;
            brushTip.SetParent(brushRoot, false);
            brushTip.localPosition = new Vector3(0f, -0.047f, 0f);

            // Perch on the upper side of the bristles, with a level orientation
            // even though the brush itself is tilted.
            brushPerch = new GameObject("Brush perch").transform;
            brushPerch.SetParent(brushRoot, false);
            brushPerch.localPosition = new Vector3(0f, -0.030f, -0.018f);
            brushPerch.localRotation = Quaternion.Inverse(Quaternion.Euler(BrushTiltDegrees, 0f, 0f)) * Quaternion.Euler(0f, 180f, 0f);

            BrushTip = brushTip;
            BrushPerch = brushPerch;
            Perch = brushPerch;
            HasBrushTool = true;
        }

        void UpdateCameraFraming()
        {
            if (Camera == null) return;
            cameraHighBlend = Mathf.MoveTowards(cameraHighBlend, highFraming ? 1f : 0f, Time.unscaledDeltaTime / 0.45f);
            float k = cameraHighBlend * cameraHighBlend * (3f - 2f * cameraHighBlend);

            // The rescue framing follows the brush/fly, so a hand at the edge of
            // the table cannot push the fly out of the shot.
            Vector3 highPosition = new Vector3(highFocus.x + 0.020f, 0.340f, highFocus.z - 0.320f);
            Vector3 highTarget = new Vector3(highFocus.x + 0.010f, 0.060f, highFocus.z + 0.020f);
            Vector3 position = Vector3.Lerp(cameraBasePosition, highPosition, k);
            Vector3 target = Vector3.Lerp(cameraBaseTarget, highTarget, k);
            Camera.transform.localPosition = position;
            Camera.transform.localRotation = Quaternion.LookRotation(target - position, Vector3.up);
        }

        void UpdateBrushTool()
        {
            if (!HasBrushTool || brushRoot == null || palm == null || handRoot == null) return;
            Vector3 local = handRoot.InverseTransformPoint(palm.position);
            Quaternion tilt = Quaternion.Euler(BrushTiltDegrees, 0f, 0f);
            Vector3 tipOffset = tilt * new Vector3(0f, -0.047f, 0f);
            float tipY = local.y + tipOffset.y;
            if (tipY < SurfaceY + 0.002f)
                local.y += SurfaceY + 0.002f - tipY;
            brushRoot.localPosition = local;
            brushRoot.localRotation = tilt;
        }

        static Material MakeMaterial(string name, Color color, float smoothness, float metallic)
        {
            var material = new Material(LitShader()) { name = name };
            SetColor(material, color);
            SetFloat(material, "_Smoothness", smoothness);
            SetFloat(material, "_Metallic", metallic);
            return material;
        }

        static void StripCollider(GameObject go)
        {
            var collider = go.GetComponent<Collider>();
            if (collider != null) Destroy(collider);
        }

        static Mesh MakeBrushBristleMesh(float baseRadius, float tipRadius, float length, int segments)
        {
            int rings = 4;
            var vertices = new System.Collections.Generic.List<Vector3>();
            var normals = new System.Collections.Generic.List<Vector3>();
            var uvs = new System.Collections.Generic.List<Vector2>();
            var triangles = new System.Collections.Generic.List<int>();

            for (int ring = 0; ring <= rings; ring++)
            {
                float t = ring / (float)rings;
                float y = -t * length;
                float radius = Mathf.Lerp(baseRadius, tipRadius, Mathf.Pow(t, 0.70f))
                               + Mathf.Sin(t * Mathf.PI) * baseRadius * 0.14f;
                if (ring == rings) radius = tipRadius * 0.55f;
                for (int i = 0; i < segments; i++)
                {
                    float angle = i * Mathf.PI * 2f / segments;
                    vertices.Add(new Vector3(Mathf.Cos(angle) * radius, y, Mathf.Sin(angle) * radius));
                    normals.Add(new Vector3(Mathf.Cos(angle) * 0.55f, 0.55f, Mathf.Sin(angle) * 0.55f).normalized);
                    uvs.Add(new Vector2(i / (float)segments, t));
                }
            }

            for (int ring = 0; ring < rings; ring++)
            {
                for (int i = 0; i < segments; i++)
                {
                    int a = ring * segments + i;
                    int b = ring * segments + (i + 1) % segments;
                    int c = (ring + 1) * segments + i;
                    int d = (ring + 1) * segments + (i + 1) % segments;
                    triangles.Add(a); triangles.Add(c); triangles.Add(b);
                    triangles.Add(b); triangles.Add(c); triangles.Add(d);
                }
            }

            int tipCenter = vertices.Count;
            vertices.Add(new Vector3(0f, -length - tipRadius * 0.35f, 0f));
            normals.Add(Vector3.down);
            uvs.Add(new Vector2(0.5f, 1f));
            int lastRing = rings * segments;
            for (int i = 0; i < segments; i++)
            {
                int a = lastRing + i;
                int b = lastRing + (i + 1) % segments;
                triangles.Add(a); triangles.Add(tipCenter); triangles.Add(b);
            }

            int baseCenter = vertices.Count;
            vertices.Add(Vector3.zero);
            normals.Add(Vector3.up);
            uvs.Add(new Vector2(0.5f, 0f));
            for (int i = 0; i < segments; i++)
            {
                int a = i;
                int b = (i + 1) % segments;
                triangles.Add(baseCenter); triangles.Add(b); triangles.Add(a);
            }

            var mesh = new Mesh { name = "Brush bristles" };
            mesh.SetVertices(vertices);
            mesh.SetNormals(normals);
            mesh.SetUVs(0, uvs);
            mesh.SetTriangles(triangles, 0);
            mesh.RecalculateBounds();
            return mesh;
        }

        void HideLegacyObjects(Transform handRoot)
        {
            foreach (Transform t in handRoot.GetComponentsInChildren<Transform>(true))
            {
                if (t.name == "FoodDrop") t.gameObject.SetActive(false);
            }

            // Keep the timer/done bar, remove the bottom instruction strip from the view.
            var canvas = FindFirstObjectByType<Canvas>();
            if (canvas != null)
            {
                foreach (Transform t in canvas.GetComponentsInChildren<Transform>(true))
                    if (t.name == "Hint") t.gameObject.SetActive(false);
            }
        }

        // ---------------------------------------------------------------- meshes

        static Mesh BuildDiscMesh(float radius, float height, int segments)
        {
            int bevelSegments = segments;
            int vertexCount = 1 + bevelSegments * 4;
            var vertices = new Vector3[vertexCount];
            var normals = new Vector3[vertexCount];
            var uvs = new Vector2[vertexCount];
            int index = 0;

            float top = height * 0.5f;
            float bottom = -height * 0.5f;
            float bevel = 0.006f;

            int topCenter = index;
            vertices[index] = new Vector3(0f, top, 0f);
            normals[index] = Vector3.up;
            uvs[index] = new Vector2(0.5f, 0.5f);
            index++;

            int topStart = index;
            for (int i = 0; i < bevelSegments; i++)
            {
                float a = i * Mathf.PI * 2f / bevelSegments;
                float r = radius - bevel;
                vertices[index] = new Vector3(Mathf.Cos(a) * r, top, Mathf.Sin(a) * r);
                normals[index] = Vector3.up;
                uvs[index] = new Vector2(0.5f + 0.5f * Mathf.Cos(a), 0.5f + 0.5f * Mathf.Sin(a));
                index++;
            }

            int bevelStart = index;
            for (int i = 0; i < bevelSegments; i++)
            {
                float a = i * Mathf.PI * 2f / bevelSegments;
                vertices[index] = new Vector3(Mathf.Cos(a) * radius, top - bevel, Mathf.Sin(a) * radius);
                normals[index] = new Vector3(Mathf.Cos(a) * 0.65f, 0.75f, Mathf.Sin(a) * 0.65f).normalized;
                uvs[index] = new Vector2(i / (float)bevelSegments, 1f);
                index++;
            }

            int sideStart = index;
            for (int i = 0; i < bevelSegments; i++)
            {
                float a = i * Mathf.PI * 2f / bevelSegments;
                vertices[index] = new Vector3(Mathf.Cos(a) * radius, bottom + bevel, Mathf.Sin(a) * radius);
                normals[index] = new Vector3(Mathf.Cos(a), 0f, Mathf.Sin(a));
                uvs[index] = new Vector2(i / (float)bevelSegments, 0f);
                index++;
            }

            int bottomStart = index;
            for (int i = 0; i < bevelSegments; i++)
            {
                float a = i * Mathf.PI * 2f / bevelSegments;
                vertices[index] = new Vector3(Mathf.Cos(a) * (radius - bevel), bottom, Mathf.Sin(a) * (radius - bevel));
                normals[index] = Vector3.down;
                uvs[index] = new Vector2(0.5f + 0.5f * Mathf.Cos(a), 0.5f + 0.5f * Mathf.Sin(a));
                index++;
            }

            var triangles = new System.Collections.Generic.List<int>(bevelSegments * 12);

            for (int i = 0; i < bevelSegments; i++)
            {
                int a = topStart + i;
                int b = topStart + (i + 1) % bevelSegments;
                triangles.Add(topCenter); triangles.Add(b); triangles.Add(a);

                int c = bevelStart + i;
                int d = bevelStart + (i + 1) % bevelSegments;
                triangles.Add(a); triangles.Add(b); triangles.Add(d);
                triangles.Add(a); triangles.Add(d); triangles.Add(c);

                int e = sideStart + i;
                int f = sideStart + (i + 1) % bevelSegments;
                triangles.Add(c); triangles.Add(d); triangles.Add(f);
                triangles.Add(c); triangles.Add(f); triangles.Add(e);

                int g = bottomStart + i;
                int h = bottomStart + (i + 1) % bevelSegments;
                triangles.Add(e); triangles.Add(f); triangles.Add(h);
                triangles.Add(e); triangles.Add(h); triangles.Add(g);
            }

            var mesh = new Mesh { name = "Arena disc" };
            mesh.vertices = vertices;
            mesh.normals = normals;
            mesh.uv = uvs;
            mesh.triangles = triangles.ToArray();
            mesh.RecalculateBounds();
            return mesh;
        }

        // -------------------------------------------------------------- textures

        static Texture2D GrainTexture(int size, int seed)
        {
            var texture = new Texture2D(size, size, TextureFormat.RGBA32, true, true);
            texture.wrapMode = TextureWrapMode.Repeat;
            texture.filterMode = FilterMode.Bilinear;
            var pixels = new Color32[size * size];
            var rng = new FlyRng((uint)seed);
            float previous = 0.5f;
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float n = rng.Value;
                    previous = Mathf.Lerp(previous, n, 0.18f);
                    float fiber = 0.5f + 0.5f * Mathf.Sin((x * 0.55f + y * 0.12f) + previous * 6f);
                    float value = 0.80f + 0.10f * previous + 0.05f * fiber;
                    byte v = (byte)(Mathf.Clamp01(value) * 255f);
                    pixels[y * size + x] = new Color32(v, v, v, 255);
                }
            }
            texture.SetPixels32(pixels);
            texture.Apply(true, true);
            return texture;
        }

        static Texture2D BackdropTexture(int width, int height)
        {
            var texture = new Texture2D(width, height, TextureFormat.RGBA32, true, true);
            texture.wrapMode = TextureWrapMode.Clamp;
            texture.filterMode = FilterMode.Bilinear;
            var pixels = new Color32[width * height];
            for (int y = 0; y < height; y++)
            {
                float v = y / (float)(height - 1);
                Color bottom = new Color(0.28f, 0.23f, 0.19f);
                Color top = new Color(0.86f, 0.78f, 0.66f);
                Color color = Color.Lerp(bottom, top, Mathf.SmoothStep(0f, 1f, v));
                float xv = (y < 8) ? v / 8f : 1f;
                color *= Mathf.Lerp(0.72f, 1f, xv);
                for (int x = 0; x < width; x++)
                {
                    float u = x / (float)(width - 1);
                    float edge = Mathf.SmoothStep(0f, 0.10f, Mathf.Min(u, 1f - u));
                    Color c = color * Mathf.Lerp(0.86f, 1f, edge);
                    pixels[y * width + x] = c;
                }
            }
            texture.SetPixels32(pixels);
            texture.Apply(true, true);
            return texture;
        }

        static Texture2D RadialAlphaTexture(int size)
        {
            var texture = new Texture2D(size, size, TextureFormat.RGBA32, true, true);
            texture.wrapMode = TextureWrapMode.Clamp;
            texture.filterMode = FilterMode.Bilinear;
            var pixels = new Color32[size * size];
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float dx = (x + 0.5f) / size * 2f - 1f;
                    float dy = (y + 0.5f) / size * 2f - 1f;
                    float d = Mathf.Sqrt(dx * dx + dy * dy);
                    float a = 1f - Mathf.SmoothStep(0.15f, 1f, d);
                    byte alpha = (byte)(Mathf.Clamp01(a) * 255f);
                    pixels[y * size + x] = new Color32(255, 255, 255, alpha);
                }
            }
            texture.SetPixels32(pixels);
            texture.Apply(true, true);
            return texture;
        }

        // --------------------------------------------------------------- helpers

        static Shader LitShader()
        {
            Shader shader = Shader.Find("Universal Render Pipeline/Lit");
            if (shader == null) shader = Shader.Find("Standard");
            return shader;
        }

        static void SetColor(Material material, Color color)
        {
            if (material.HasProperty("_BaseColor")) material.SetColor("_BaseColor", color);
            if (material.HasProperty("_Color")) material.SetColor("_Color", color);
        }

        static void SetFloat(Material material, string property, float value)
        {
            if (material.HasProperty(property)) material.SetFloat(property, value);
        }

        static void SetTexture(Material material, string property, Texture texture)
        {
            if (texture != null && material.HasProperty(property)) material.SetTexture(property, texture);
        }

        static void SetAlpha(Material material, float alpha)
        {
            if (material == null) return;
            Color color = material.color;
            color.a = Mathf.Clamp01(alpha);
            material.color = color;
        }
    }
}
