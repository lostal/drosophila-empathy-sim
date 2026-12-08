using Fruchtfliege.Handaktionen;
using Fruchtfliege.Nahaufnahme;

namespace FlyStudy
{
    public interface IFlyBehaviorSource
    {
        string SourceId { get; }
        void Initialize(PilotController controller, HandaktionenSteuerung hand, FliegenAnimationenV3 animations, ExperimentConfig config);
        void SetPaused(bool paused);
    }
}
