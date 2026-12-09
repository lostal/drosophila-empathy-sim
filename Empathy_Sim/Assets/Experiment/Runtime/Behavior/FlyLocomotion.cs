using UnityEngine;

namespace FlyStudy.Behavior
{
    /// <summary>Small deterministic xorshift generator. Never uses UnityEngine.Random.</summary>
    public struct FlyRng
    {
        uint state;

        public FlyRng(uint seed)
        {
            state = seed == 0u ? 0x9E3779B9u : seed;
        }

        public uint NextUInt()
        {
            uint x = state;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            state = x != 0u ? x : 0x9E3779B9u;
            return state;
        }

        public float Value => (NextUInt() >> 8) * (1f / 16777216f);

        public float Range(float min, float max) => min + (max - min) * Value;

        public int Range(int minInclusive, int maxExclusive)
        {
            if (maxExclusive <= minInclusive) return minInclusive;
            return minInclusive + (int)(NextUInt() % (uint)(maxExclusive - minInclusive));
        }
    }

    /// <summary>
    /// Surface locomotion on the arena plane. Forward is (sin yaw, cos yaw) in
    /// the hand-root XZ plane. Everything is advanced by an explicit fixed dt.
    /// </summary>
    public sealed class FlyLocomotion
    {
        public Vector2 Min = new Vector2(0.03f, -0.20f);
        public Vector2 Max = new Vector2(0.23f, 0.00f);
        public float MaxSpeed = 0.135f;
        public float Acceleration = 0.48f;
        public float Braking = 0.85f;
        public float TurnRateDeg = 250f;
        public float WaypointRadius = 0.011f;
        public float BodyRadius = 0.010f;
        public float AttractionWeight = 0.38f;
        public Vector2 AttractionPoint;
        public bool HasAttraction;

        Vector2 position;
        Vector2 target;
        float headingDeg;
        float speed;
        float pauseRemaining;
        float escapeRemaining;
        float legSpeedScale = 1f;
        float wobblePhase;
        float wobbleAmp;
        float travel;
        bool hasTarget;

        public Vector2 Position => position;
        public Vector2 Target => target;
        public float HeadingDeg => headingDeg;
        public float Speed => speed;
        public float Speed01 => Mathf.Clamp01(speed / Mathf.Max(0.01f, MaxSpeed));
        public bool Paused => pauseRemaining > 0f;
        public bool Escaping => escapeRemaining > 0f;
        public bool HasTarget => hasTarget;
        public float DistanceToTarget => hasTarget ? Vector2.Distance(position, target) : 0f;

        public void Initialize(Vector2 start, float heading)
        {
            position = Clamp(start);
            headingDeg = heading;
            speed = 0f;
            pauseRemaining = 0f;
            escapeRemaining = 0f;
            hasTarget = false;
            travel = 0f;
            wobblePhase = 0f;
            wobbleAmp = 4f;
            legSpeedScale = 1f;
        }

        public void SetBounds(Vector2 min, Vector2 max)
        {
            Min = min;
            Max = max;
            position = Clamp(position);
            if (hasTarget) target = Clamp(target);
        }

        public void Hold(float seconds)
        {
            pauseRemaining = Mathf.Max(pauseRemaining, seconds);
            speed = Mathf.MoveTowards(speed, 0f, Braking * 0.5f);
        }

        public void Resume()
        {
            pauseRemaining = 0f;
        }

        public void Stop()
        {
            speed = 0f;
            pauseRemaining = 0f;
            hasTarget = false;
        }

        public void SetTarget(Vector2 point)
        {
            target = Clamp(point);
            hasTarget = true;
            pauseRemaining = 0f;
        }

        public void Face(Vector2 point)
        {
            Vector2 delta = point - position;
            if (delta.sqrMagnitude > 0.0000001f)
                headingDeg = Mathf.Atan2(delta.x, delta.y) * Mathf.Rad2Deg;
        }

        public void EscapeFrom(Vector2 threat, ref FlyRng rng, float seconds)
        {
            Vector2 away = position - threat;
            if (away.sqrMagnitude < 0.000001f)
                away = new Vector2(rng.Range(-1f, 1f), rng.Range(-1f, 1f));
            away.Normalize();

            Vector2 candidate = Clamp(position + away * 0.13f);
            if ((candidate - position).sqrMagnitude < 0.0004f)
            {
                // Cornered: run along the edge instead of into it.
                candidate = Clamp(position + new Vector2(-away.y, away.x) * 0.12f);
                if ((candidate - position).sqrMagnitude < 0.0004f)
                    candidate = Clamp(position - new Vector2(-away.y, away.x) * 0.12f);
            }

            target = candidate;
            hasTarget = true;
            pauseRemaining = 0f;
            escapeRemaining = Mathf.Max(escapeRemaining, seconds);
            legSpeedScale = 1.85f;
            headingDeg = Mathf.Atan2(away.x, away.y) * Mathf.Rad2Deg;
        }

        public void Step(float dt, ref FlyRng rng)
        {
            if (dt <= 0f) return;

            if (escapeRemaining > 0f)
                escapeRemaining = Mathf.Max(0f, escapeRemaining - dt);

            if (pauseRemaining > 0f)
            {
                pauseRemaining = Mathf.Max(0f, pauseRemaining - dt);
                speed = Mathf.MoveTowards(speed, 0f, Braking * dt);
                return;
            }

            if (!hasTarget)
            {
                ChooseTarget(ref rng);
                if (!hasTarget) return;
            }

            Vector2 toTarget = target - position;
            float distance = toTarget.magnitude;
            if (distance <= WaypointRadius)
            {
                hasTarget = false;
                speed = Mathf.MoveTowards(speed, 0f, Braking * dt);
                pauseRemaining = rng.Range(0.10f, 0.55f);
                return;
            }

            float desiredHeading = Mathf.Atan2(toTarget.x, toTarget.y) * Mathf.Rad2Deg;
            desiredHeading += Mathf.Sin(travel * 7.3f + wobblePhase) * wobbleAmp;
            float turnRate = escapeRemaining > 0f ? TurnRateDeg * 1.8f : TurnRateDeg;
            headingDeg = Mathf.MoveTowardsAngle(headingDeg, desiredHeading, turnRate * dt);

            float desiredSpeed = MaxSpeed * legSpeedScale;
            if (escapeRemaining > 0f) desiredSpeed *= 1.55f;
            desiredSpeed *= 1f + 0.10f * Mathf.Sin(travel * 5.1f + wobblePhase);

            float brakeDistance = (speed * speed) / (2f * Mathf.Max(0.01f, Braking)) + WaypointRadius * 1.5f;
            if (distance < brakeDistance)
                desiredSpeed *= Mathf.Clamp01(0.20f + 0.80f * (distance / brakeDistance));

            float acceleration = desiredSpeed > speed ? Acceleration : Braking;
            speed = Mathf.MoveTowards(speed, desiredSpeed, acceleration * dt);

            Vector2 direction = new Vector2(Mathf.Sin(headingDeg * Mathf.Deg2Rad), Mathf.Cos(headingDeg * Mathf.Deg2Rad));
            Vector2 next = position + direction * (speed * dt);
            Vector2 clamped = Clamp(next);
            if ((clamped - next).sqrMagnitude > 0.0000001f)
            {
                // Hit the arena wall: turn inwards and pick a new target.
                position = clamped;
                hasTarget = false;
                speed *= 0.45f;
                headingDeg += 120f * (rng.Value < 0.5f ? -1f : 1f);
            }
            else
            {
                position = next;
            }

            travel += speed * dt;
        }

        void ChooseTarget(ref FlyRng rng)
        {
            float margin = BodyRadius * 1.5f;
            Vector2 low = new Vector2(Min.x + margin, Min.y + margin);
            Vector2 high = new Vector2(Max.x - margin, Max.y - margin);
            if (high.x <= low.x || high.y <= low.y) return;

            Vector2 chosen = position;
            bool found = false;

            if (HasAttraction && rng.Value < AttractionWeight)
            {
                Vector2 jitter = new Vector2(rng.Range(-0.014f, 0.014f), rng.Range(-0.014f, 0.014f));
                Vector2 food = AttractionPoint + jitter;
                food.x = Mathf.Clamp(food.x, low.x, high.x);
                food.y = Mathf.Clamp(food.y, low.y, high.y);
                if ((food - position).sqrMagnitude > 0.0004f)
                {
                    chosen = food;
                    found = true;
                }
            }

            for (int attempt = 0; attempt < 5 && !found; attempt++)
            {
                Vector2 candidate = new Vector2(rng.Range(low.x, high.x), rng.Range(low.y, high.y));
                if ((candidate - position).sqrMagnitude >= 0.0009f)
                {
                    chosen = candidate;
                    found = true;
                }
                else
                {
                    chosen = candidate;
                }
            }

            target = chosen;
            hasTarget = true;
            pauseRemaining = 0f;
            escapeRemaining = 0f;
            legSpeedScale = rng.Range(0.72f, 1.25f);
            wobbleAmp = rng.Range(2.5f, 7.5f);
            wobblePhase = rng.Range(0f, Mathf.PI * 2f);
            if (rng.Value < 0.16f)
                pauseRemaining = rng.Range(0.25f, 0.85f);
        }

        Vector2 Clamp(Vector2 point)
        {
            return new Vector2(
                Mathf.Clamp(point.x, Min.x + BodyRadius, Mathf.Max(Min.x + BodyRadius, Max.x - BodyRadius)),
                Mathf.Clamp(point.y, Min.y + BodyRadius, Mathf.Max(Min.y + BodyRadius, Max.y - BodyRadius)));
        }
    }
}
