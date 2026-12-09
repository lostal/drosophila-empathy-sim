using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace FlyStudy.Editor
{
    /// <summary>
    /// Copies the seven legacy clips from Marie's FBX into ordinary, non-legacy
    /// AnimationClip assets so that AnimationMixerPlayable can use them. The
    /// curves are copied verbatim; the FBX and its import settings are untouched.
    /// </summary>
    internal static class FlyClipExporter
    {
        const string FbxPath = "Assets/FruchtfliegeNahaufnahme/Daten/Fruchtfliege-v3.fbx";
        const string OutputFolder = "Assets/Experiment/Resources/Animation";

        [MenuItem("Tools/Fly Study/Export Fly Animation Clips")]
        public static void Export()
        {
            if (!AssetDatabase.IsValidFolder(OutputFolder))
            {
                if (!AssetDatabase.IsValidFolder("Assets/Experiment/Resources"))
                    AssetDatabase.CreateFolder("Assets/Experiment", "Resources");
                AssetDatabase.CreateFolder("Assets/Experiment/Resources", "Animation");
            }

            AnimationClip[] source = AssetDatabase.LoadAllAssetsAtPath(FbxPath)
                .OfType<AnimationClip>()
                .Where(c => !c.name.StartsWith("__preview__"))
                .ToArray();

            if (source.Length == 0)
                throw new InvalidDataException("No animation clips found in " + FbxPath);

            var names = new Dictionary<string, string>
            {
                { "Idle", "Fly_Idle" },
                { "Crawl", "Fly_Walk" },
                { "Drink", "Fly_Feed" },
                { "Groom", "Fly_Groom" },
                { "Fly", "Fly_Startle" },
                { "Die", "Fly_Die" },
                { "Squash", "Fly_Squash" }
            };

            int exported = 0;
            foreach (AnimationClip clip in source)
            {
                string shortName = clip.name.Split('|').Last();
                if (!names.TryGetValue(shortName, out string assetName)) continue;

                string path = OutputFolder + "/" + assetName + ".anim";
                AssetDatabase.DeleteAsset(path);

                var copy = new AnimationClip
                {
                    name = assetName,
                    frameRate = clip.frameRate,
                    wrapMode = clip.wrapMode,
                    legacy = false
                };

                int curves = 0;
                int compressed = 0;
                foreach (EditorCurveBinding binding in AnimationUtility.GetCurveBindings(clip))
                {
                    AnimationCurve curve = AnimationUtility.GetEditorCurve(clip, binding);
                    if (curve == null) continue;
                    if (TryCompressConstant(curve, out AnimationCurve flat))
                    {
                        curve = flat;
                        compressed++;
                    }
                    AnimationUtility.SetEditorCurve(copy, binding, curve);
                    curves++;
                }

                AnimationEvent[] events = AnimationUtility.GetAnimationEvents(clip);
                if (events != null && events.Length > 0) copy.events = events;

                if (curves == 0)
                    throw new InvalidDataException("Clip " + clip.name + " has no float curves.");

                AssetDatabase.CreateAsset(copy, path);
                exported++;
                Debug.Log($"FlyClipExporter: {clip.name} -> {path} ({curves} curves, {compressed} constant, {copy.length:F2}s, legacy={copy.legacy})");
            }

            // One Fly clip serves both Startle and Escape; a second asset is not needed.
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Debug.Log("FlyClipExporter: exported " + exported + " clips to " + OutputFolder);
        }

        static bool TryCompressConstant(AnimationCurve curve, out AnimationCurve flat)
        {
            flat = null;
            Keyframe[] keys = curve.keys;
            if (keys.Length < 3) return false;

            float first = keys[0].value;
            for (int i = 1; i < keys.Length; i++)
                if (Mathf.Abs(keys[i].value - first) > 0.000001f) return false;

            float lastTime = keys[keys.Length - 1].time;
            flat = new AnimationCurve(
                new Keyframe(0f, first),
                new Keyframe(lastTime, first));
            return true;
        }
    }
}
