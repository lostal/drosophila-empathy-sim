using UnityEngine;

namespace FlyStudy
{
    [CreateAssetMenu(menuName = "Fly Study/Experiment Config", fileName = "ExperimentConfig")]
    public sealed class ExperimentConfig : ScriptableObject
    {
        public StudyMode studyMode = StudyMode.ProtocolPilot;

        [Header("Neural behaviour")]
        public string timelineResourcePath = "Timelines/mn9_feeding_v1";
        public string circuitResourcePath = "Neural/circuit_v1";
        public AnimationClip feedingClip;

        [Header("Framing images (Resources paths, no extension)")]
        public string biologicalFramingTexture = "Framing/mn9_raster";
        public string artificialFramingTexture = "Framing/animation_curves";

        [Header("Session")]
        public string questionnaireUrl = string.Empty;
        public string buildVersion = "0.2";

        public string BehaviorSourceId =>
            studyMode == StudyMode.MainStudy ? "neural-mn9" : "placeholder";

        public string TimelineId =>
            studyMode == StudyMode.MainStudy ? circuitResourcePath : "placeholder";

        public string FramingTexturePath(PilotCondition condition) =>
            condition == PilotCondition.Biological
                ? biologicalFramingTexture
                : artificialFramingTexture;
    }
}
