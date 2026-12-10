using UnityEngine;

namespace FlyStudy
{
    [CreateAssetMenu(menuName = "Fly Study/Experiment Config", fileName = "ExperimentConfig")]
    public sealed class ExperimentConfig : ScriptableObject
    {
        public StudyMode studyMode = StudyMode.ProtocolPilot;

        [Header("Neural behaviour")]
        public string circuitResourcePath = "Neural/circuit_taste_v1";

        [Header("Framing images (Resources paths, no extension)")]
        public string biologicalFramingTexture = "Framing/mn9_raster";
        public string artificialFramingTexture = "Framing/animation_curves";

        [Header("Session")]
        public string questionnaireUrl = string.Empty;
        public string buildVersion = "0.2";

        public string CircuitId => circuitResourcePath;

        public string FramingTexturePath(PilotCondition condition) =>
            condition == PilotCondition.Biological
                ? biologicalFramingTexture
                : artificialFramingTexture;
    }
}
