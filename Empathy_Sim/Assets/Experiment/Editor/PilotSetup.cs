using System;
using System.IO;
using FlyStudy.Neural;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace FlyStudy.Editor
{
    public static class PilotSetup
    {
        const string SourceScene = "Assets/Scenes/Pilot.unity";
        const string DestinationScene = "Assets/Experiment/PilotExperiment.unity";
        const string ConfigFolder = "Assets/Experiment/Config";
        const string ProtocolConfigPath = ConfigFolder + "/ProtocolPilot.asset";
        const string MainConfigPath = ConfigFolder + "/MainStudy.asset";

        [MenuItem("Tools/Fly Study/Setup Protocol Pilot Scene")]
        public static void SetupProtocolPilotScene() => SetupScene(StudyMode.ProtocolPilot);

        [MenuItem("Tools/Fly Study/Setup Main Study Scene")]
        public static void SetupMainStudyScene() => SetupScene(StudyMode.MainStudy);

        [MenuItem("Tools/Fly Study/Build Protocol Pilot")]
        public static void BuildProtocolPilot() => Build(StudyMode.ProtocolPilot);

        [MenuItem("Tools/Fly Study/Build Main Study")]
        public static void BuildMainStudy() => Build(StudyMode.MainStudy);

        public static void Build() => Build(StudyMode.ProtocolPilot);

        public static void SetupScene(StudyMode mode)
        {
            EnsureFlyClipsExported();

            if (!File.Exists(SourceScene))
                throw new FileNotFoundException("Pilot source scene not found: " + SourceScene);

            if (!File.Exists(DestinationScene))
            {
                AssetDatabase.CopyAsset(SourceScene, DestinationScene);
                AssetDatabase.Refresh();
            }

            ExperimentConfig config = EnsureConfig(mode);
            Scene scene = EditorSceneManager.OpenScene(DestinationScene, OpenSceneMode.Single);

            GameObject existing = GameObject.Find("Experiment");
            if (existing != null) UnityEngine.Object.DestroyImmediate(existing);

            var root = new GameObject("Experiment");
            var controller = root.AddComponent<PilotController>();
            controller.config = config;
            controller.buildVersion = config.buildVersion;

            EditorSceneManager.MarkSceneDirty(scene);
            EditorSceneManager.SaveScene(scene);

            EditorBuildSettings.scenes = new[]
            {
                new EditorBuildSettingsScene(DestinationScene, true)
            };

            PlayerSettings.productName = mode == StudyMode.MainStudy
                ? "Drosophila Empathy Main Study"
                : "Drosophila Empathy Protocol Pilot";
            PlayerSettings.companyName = "Bauhaus-Universitaet Weimar";
            PlayerSettings.defaultScreenWidth = 1920;
            PlayerSettings.defaultScreenHeight = 1080;
            PlayerSettings.fullScreenMode = FullScreenMode.FullScreenWindow;
            PlayerSettings.allowFullscreenSwitch = true;
            PlayerSettings.resizableWindow = false;
            PlayerSettings.runInBackground = true;

            AssetDatabase.SaveAssets();
            Debug.Log($"Scene ready: {DestinationScene} [{mode}]");
        }

        public static void Build(StudyMode mode)
        {
            EnsureFlyClipsExported();
            SetupScene(mode);
            ExperimentConfig config = EnsureConfig(mode);
            ValidateConfig(config);

            string buildPath = BuildPathFor(mode);
            string directory = Path.GetDirectoryName(buildPath);
            if (!string.IsNullOrEmpty(directory)) Directory.CreateDirectory(directory);

            var options = new BuildPlayerOptions
            {
                scenes = new[] { DestinationScene },
                locationPathName = buildPath,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None
            };

            BuildReport report = BuildPipeline.BuildPlayer(options);
            Debug.Log($"Build result: {report.summary.result} -> {buildPath} [{mode}]");

            if (report.summary.result != BuildResult.Succeeded)
            {
                if (Application.isBatchMode) EditorApplication.Exit(1);
                throw new Exception("Build failed: " + report.summary.result);
            }
        }

        static ExperimentConfig EnsureConfig(StudyMode mode)
        {
            if (!AssetDatabase.IsValidFolder(ConfigFolder))
                AssetDatabase.CreateFolder("Assets/Experiment", "Config");

            string path = mode == StudyMode.MainStudy ? MainConfigPath : ProtocolConfigPath;
            var config = AssetDatabase.LoadAssetAtPath<ExperimentConfig>(path);
            if (config == null)
            {
                config = ScriptableObject.CreateInstance<ExperimentConfig>();
                AssetDatabase.CreateAsset(config, path);
            }

            config.studyMode = mode;
            config.buildVersion = mode == StudyMode.MainStudy ? "main-0.2" : "pilot-0.2";
            config.circuitResourcePath = "Neural/circuit_taste_v1";
            EditorUtility.SetDirty(config);
            AssetDatabase.SaveAssets();
            return config;
        }

        static readonly string[] ExpectedClipPaths =
        {
            "Assets/Experiment/Resources/Animation/Fly_Idle.anim",
            "Assets/Experiment/Resources/Animation/Fly_Walk.anim",
            "Assets/Experiment/Resources/Animation/Fly_Feed.anim",
            "Assets/Experiment/Resources/Animation/Fly_Groom.anim",
            "Assets/Experiment/Resources/Animation/Fly_Startle.anim",
            "Assets/Experiment/Resources/Animation/Fly_Die.anim",
            "Assets/Experiment/Resources/Animation/Fly_Squash.anim"
        };

        static void EnsureFlyClipsExported()
        {
            foreach (string path in ExpectedClipPaths)
            {
                if (!File.Exists(path))
                {
                    Debug.Log("PilotSetup: missing generated clip " + path + "; regenerating from the FBX.");
                    FlyClipExporter.Export();
                    return;
                }
            }
        }

        static void ValidateConfig(ExperimentConfig config)
        {
            if (Resources.Load<Texture2D>(config.biologicalFramingTexture) == null)
                throw new InvalidOperationException("Missing biological framing texture: Resources/" + config.biologicalFramingTexture);
            if (Resources.Load<Texture2D>(config.artificialFramingTexture) == null)
                throw new InvalidOperationException("Missing artificial framing texture: Resources/" + config.artificialFramingTexture);

            if (config.studyMode == StudyMode.MainStudy)
            {
                ValidateTasteCircuit(config);
            }
            else if (Resources.Load<TextAsset>(config.circuitResourcePath) == null)
            {
                // ProtocolPilot is the disclosed prototype and runs on the
                // deterministic pilot drive, so it does not require the neural
                // asset. MainStudy above fails closed instead.
                Debug.LogWarning(
                    "PilotSetup: no taste circuit at Resources/" + config.circuitResourcePath +
                    ".bytes; ProtocolPilot will use the pilot drive.");
            }
        }

        static void ValidateTasteCircuit(ExperimentConfig config)
        {
            const string manifestPath = "Neural/circuit_taste_v1_manifest";

            TextAsset binary = Resources.Load<TextAsset>(config.circuitResourcePath);
            if (binary == null)
                throw new InvalidOperationException(
                    "Missing neural taste circuit: Resources/" + config.circuitResourcePath +
                    ".bytes. MainStudy must not be built without circuit_taste_v1.");

            TextAsset manifestAsset = Resources.Load<TextAsset>(manifestPath);
            if (manifestAsset == null)
                throw new InvalidOperationException(
                    "Missing taste circuit manifest: Resources/" + manifestPath +
                    ".json. MainStudy must not be built without it.");

            CircuitManifest manifest = CircuitManifest.Load(manifestPath);
            if (manifest == null)
                throw new InvalidOperationException("Invalid taste circuit manifest at Resources/" + manifestPath + ".json.");

            CircuitAsset asset;
            try
            {
                int populationCount = CircuitAsset.ReadPopulationCount(binary.bytes);
                var names = new string[populationCount];
                for (int i = 0; i < populationCount; i++)
                    names[i] = "population_" + i;
                if (manifest.populations != null)
                {
                    foreach (CircuitManifest.ManifestPopulation population in manifest.populations)
                    {
                        if (population == null || string.IsNullOrEmpty(population.name)) continue;
                        if (population.index < 0 || population.index >= populationCount) continue;
                        names[population.index] = population.name;
                    }
                }
                asset = CircuitAsset.Parse(binary.bytes, names);
            }
            catch (Exception exception)
            {
                throw new InvalidOperationException(
                    "Invalid taste circuit at Resources/" + config.circuitResourcePath + ".bytes: " + exception.Message,
                    exception);
            }

            if (!manifest.Validate(asset, out string error))
                throw new InvalidOperationException("Taste circuit manifest does not match the binary: " + error);

            string[] required =
            {
                "sugar_grn", "bitter_grn", "water_grn", "salt_grn", "mn9", "sez", "other"
            };
            if (asset.PopulationCount != required.Length)
                throw new InvalidOperationException(
                    $"Taste circuit must have {required.Length} populations, found {asset.PopulationCount}.");
            foreach (string name in required)
            {
                if (asset.PopulationIndex(name) < 0)
                    throw new InvalidOperationException("Taste circuit is missing required population '" + name + "'.");
            }
        }

        static string BuildPathFor(StudyMode mode) =>
            mode == StudyMode.MainStudy
                ? "Builds/MainStudy/EmpathyPilot.exe"
                : "Builds/ProtocolPilot/EmpathyPilot.exe";
    }
}
