using UnityEngine;

namespace FlyStudy.Behavior
{
    /// <summary>
    /// Turns raw IFlyInput into the small set of signals the state machine uses.
    /// It never touches the hand rig and never reads Time.deltaTime; the caller
    /// passes the fixed simulation step.
    /// </summary>
    public sealed class FlySenses
    {
        public struct Sense
        {
            public float HandProximity01;
            public Vector3 HandPosition;
            public float HandDistance;
            public float HandApproach01;
            public bool FoodContact;
            public float FoodProximity01;
            public bool BitterContact;
            public float BitterProximity01;
            public float BitterDistance;
            public bool Touch;
            public bool Swat;
            public float Threat01;

            public bool Threatening => Threat01 >= 0.45f;
        }

        Vector3 lastHand;
        bool hasLastHand;
        float filteredApproach;
        float handStillTime;

        public void Reset()
        {
            hasLastHand = false;
            filteredApproach = 0f;
            handStillTime = 0f;
        }

        public Sense Read(IFlyInput input, Vector3 flyWorld, Vector3 foodWorld, float foodRadius, float dt)
        {
            return Read(input, flyWorld, foodWorld, foodRadius, Vector3.zero, 0f, dt);
        }

        public Sense Read(IFlyInput input, Vector3 flyWorld, Vector3 foodWorld, float foodRadius,
            Vector3 bitterWorld, float bitterRadius, float dt)
        {
            Sense sense = default;
            if (input == null) return sense;

            sense.HandProximity01 = Mathf.Clamp01(input.HandPalmProximity01);
            sense.HandPosition = input.HandPosition;
            sense.Touch = input.Touch;
            sense.Swat = input.Swat;

            Vector3 delta = input.HandPosition - flyWorld;
            delta.y = 0f;
            sense.HandDistance = delta.magnitude;

            if (hasLastHand && dt > 0.0001f)
            {
                Vector3 handMove = input.HandPosition - lastHand;
                handMove.y = 0f;
                if (handMove.magnitude < 0.0004f) handStillTime += dt;
                else handStillTime = 0f;
                Vector3 toFly = flyWorld - lastHand;
                toFly.y = 0f;

                float closing = 0f;
                if (toFly.sqrMagnitude > 0.000001f)
                    closing = -Vector3.Dot(handMove, toFly.normalized) / dt;

                float instant = Mathf.Clamp01(closing / 0.65f);
                filteredApproach = Mathf.Lerp(filteredApproach, instant, 0.35f);
            }

            lastHand = input.HandPosition;
            hasLastHand = true;

            sense.HandApproach01 = filteredApproach;

            Vector3 foodDelta = foodWorld - flyWorld;
            foodDelta.y = 0f;
            float foodDistance = foodDelta.magnitude;
            float outer = Mathf.Max(0.001f, foodRadius * 2f);
            sense.FoodProximity01 = 1f - Mathf.Clamp01((foodDistance - foodRadius) / outer);
            sense.FoodContact = input.FoodContact || foodDistance <= foodRadius;

            // Bitter contact is a plain surface-distance check against the
            // bitter droplet; a zero position/radius means "no bitter source".
            if (bitterWorld != Vector3.zero && bitterRadius > 0f)
            {
                Vector3 bitterDelta = bitterWorld - flyWorld;
                bitterDelta.y = 0f;
                float bitterDistance = bitterDelta.magnitude;
                sense.BitterDistance = bitterDistance;
                sense.BitterContact = bitterDistance <= bitterRadius;
                float outerBitter = Mathf.Max(0.001f, bitterRadius * 2f);
                sense.BitterProximity01 = 1f - Mathf.Clamp01((bitterDistance - bitterRadius) / outerBitter);
            }
            else
            {
                sense.BitterDistance = float.MaxValue;
            }

            // Habituate to a hand that is merely resting near the arena: after a
            // few seconds it stops being a threat, unless it moves again.
            float habituation = Mathf.Clamp01(handStillTime / 4f);
            float threat = Mathf.Max(sense.HandProximity01 * (1f - 0.75f * habituation), filteredApproach * 0.9f);
            if (sense.Touch) threat = 1f;
            if (sense.Swat) threat = Mathf.Max(threat, 0.9f);
            sense.Threat01 = Mathf.Clamp01(threat);

            return sense;
        }
    }
}
