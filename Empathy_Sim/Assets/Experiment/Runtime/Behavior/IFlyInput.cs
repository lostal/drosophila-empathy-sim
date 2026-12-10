using UnityEngine;

namespace FlyStudy.Behavior
{
    /// <summary>
    /// Raw input boundary for the fly behaviour. The behaviour layer never reads
    /// HandaktionenSteuerung directly; LiveHandInput is the only adapter that
    /// knows about the hand rig and publishes these values.
    /// </summary>
    public interface IFlyInput
    {
        /// <summary>0 = out of range, 1 = touching the fly.</summary>
        float HandProximity01 { get; }

        /// <summary>Stable palm-based proximity, used for the neural loom drive.</summary>
        float HandPalmProximity01 { get; }

        /// <summary>Closest point of the hand to the fly, in world space.</summary>
        Vector3 HandPosition { get; }

        /// <summary>The fly is standing on the food source.</summary>
        bool FoodContact { get; }

        /// <summary>One-shot pulse: the hand has just touched the fly.</summary>
        bool Touch { get; }

        /// <summary>One-shot pulse: the swat gesture reached the table.</summary>
        bool Swat { get; }
    }
}
