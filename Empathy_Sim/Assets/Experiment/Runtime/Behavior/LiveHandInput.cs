using UnityEngine;

namespace FlyStudy.Behavior
{
    /// <summary>
    /// Adapts the animated hand rig (and the arena food) to IFlyInput. The
    /// behaviour layer only sees this interface, so FlySenses stays independent
    /// of HandaktionenSteuerung.
    ///
    /// This class performs no simulation of its own: RealTimeFly samples it once
    /// per fixed simulation step. All values are in world space.
    /// </summary>
    public sealed class LiveHandInput : IFlyInput
    {
        public const int MaxProbes = 10;

        readonly Transform[] probes = new Transform[MaxProbes];
        int probeCount;
        Transform palmProbe;
        Transform foodSource;

        Vector3 flyPosition;
        Vector3 handPosition;
        float proximity01;
        float palmProximity01;
        float gapMeters;
        bool foodContact;
        bool touchHeld;
        bool touchPulse;
        bool swatPulse;

        /// <summary>Distance from the fly surface at which the hand is fully out of range.</summary>
        public float SenseRadius = 0.105f;

        /// <summary>Surface gap treated as physical contact.</summary>
        public float TouchGap = 0.0035f;

        /// <summary>Approximate fly body radius, so proximity is measured surface to surface.</summary>
        public float FlyRadius = 0.0095f;

        /// <summary>Approximate fingertip radius.</summary>
        public float FingerRadius = 0.008f;

        public float FoodRadius = 0.045f;

        public float HandProximity01 => proximity01;
        public float HandPalmProximity01 => palmProximity01;
        public Vector3 HandPosition => handPosition;
        public bool FoodContact => foodContact;
        public bool Touch => touchPulse;
        public bool Swat => swatPulse;
        public float GapMeters => gapMeters;
        public bool TouchHeld => touchHeld;

        public void Configure(Transform fly, Transform food, Transform palm, Transform[] fingertips)
        {
            foodSource = food;
            palmProbe = palm;
            probeCount = 0;

            AddProbe(palm);
            if (fingertips != null)
                for (int i = 0; i < fingertips.Length; i++)
                    AddProbe(fingertips[i]);
        }

        void AddProbe(Transform probe)
        {
            if (probe == null || probeCount >= probes.Length) return;
            for (int i = 0; i < probeCount; i++)
                if (probes[i] == probe) return;
            probes[probeCount++] = probe;
        }

        /// <summary>
        /// Samples the current hand pose. Call once per simulation step with the
        /// simulation's own fly position: the hand clip also writes the fly root,
        /// so reading fly.position here would feed the render pose back into the
        /// behaviour.
        /// </summary>
        public void Sample(Vector3 flyWorldPosition)
        {
            flyPosition = flyWorldPosition;

            float bestDistance = float.MaxValue;
            Vector3 bestPoint = flyPosition;

            for (int i = 0; i < probeCount; i++)
            {
                Transform probe = probes[i];
                if (probe == null) continue;
                Vector3 point = probe.position;
                float distance = (point - flyPosition).sqrMagnitude;
                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    bestPoint = point;
                }
            }

            handPosition = palmProbe != null ? palmProbe.position : bestPoint;
            float distanceMeters = Mathf.Sqrt(bestDistance);
            gapMeters = distanceMeters - FlyRadius - FingerRadius;

            float range = Mathf.Max(0.005f, SenseRadius - TouchGap);
            proximity01 = 1f - Mathf.Clamp01((gapMeters - TouchGap) / range);
            if (gapMeters <= TouchGap) proximity01 = 1f;

            bool touching = proximity01 >= 1f;
            if (touching && !touchHeld) touchPulse = true;
            touchHeld = touching;

            if (palmProbe != null)
            {
                float palmDistance = (palmProbe.position - flyPosition).magnitude;
                float palmGap = palmDistance - FlyRadius - FingerRadius;
                float palmRange = Mathf.Max(0.005f, SenseRadius - TouchGap);
                palmProximity01 = 1f - Mathf.Clamp01((palmGap - TouchGap) / palmRange);
                if (palmGap <= TouchGap) palmProximity01 = 1f;
            }
            else
            {
                palmProximity01 = proximity01;
            }

            if (foodSource != null)
            {
                Vector3 delta = foodSource.position - flyPosition;
                delta.y = 0f;
                foodContact = delta.sqrMagnitude <= FoodRadius * FoodRadius;
            }
            else
            {
                foodContact = false;
            }
        }

        public void NotifyTouch() => touchPulse = true;

        public void NotifySwat() => swatPulse = true;

        /// <summary>Clears one-shot pulses after the fixed-step simulation consumed them.</summary>
        public void ClearPulses()
        {
            touchPulse = false;
            swatPulse = false;
        }
    }
}
