using System;
using System.IO;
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
            config.feedingClip = LoadFeedingClip();
            EditorUtility.SetDirty(config);
            AssetDatabase.SaveAssets();
            return config;
        }

        static AnimationClip LoadFeedingClip()
        {
            const string fbxPath = "Assets/FruchtfliegeNahaufnahme/Daten/Fruchtfliege-v3.fbx";
            foreach (UnityEngine.Object asset in AssetDatabase.LoadAllAssetsAtPath(fbxPath))
            {
                if (asset is AnimationClip clip && clip.name.Contains("Drink"))
                {
                    Debug.Log($"PilotSetup: feeding clip {clip.name} ({clip.length:F2}s) from {fbxPath}");
                    return clip;
                }
            }

            Debug.LogWarning("PilotSetup: no Drink clip found in " + fbxPath + "; feeding falls back to the body lean.");
            return null;
        }

        static void ValidateConfig(ExperimentConfig config)
        {
            if (Resources.Load<Texture2D>(config.biologicalFramingTexture) == null)
                throw new InvalidOperationException("Missing biological framing texture: Resources/" + config.biologicalFramingTexture);
            if (Resources.Load<Texture2D>(config.artificialFramingTexture) == null)
                throw new InvalidOperationException("Missing artificial framing texture: Resources/" + config.artificialFramingTexture);

            if (config.studyMode == StudyMode.MainStudy)
            {
                if (Resources.Load<TextAsset>(config.timelineResourcePath) == null)
                    throw new InvalidOperationException("Missing neural timeline: Resources/" + config.timelineResourcePath + ".json");
            }
        }

        static string BuildPathFor(StudyMode mode) =>
            mode == StudyMode.MainStudy
                ? "Builds/MainStudy/EmpathyPilot.exe"
                : "Builds/ProtocolPilot/EmpathyPilot.exe";
    }
}
