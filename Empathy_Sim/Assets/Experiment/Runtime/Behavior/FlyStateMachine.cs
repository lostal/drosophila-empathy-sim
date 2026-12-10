using UnityEngine;

namespace FlyStudy.Behavior
{
    public enum FlyState
    {
        Idle = 0,
        Walk = 1,
        Feed = 2,
        Groom = 3,
        Startle = 4,
        Escape = 5,
        Die = 6,
        Reject = 7
    }

    /// <summary>
    /// Behaviour state machine with explicit hysteresis. The neural feeding
    /// drive decides whether feeding is allowed; the groom/escape circuit can
    /// force Groom (aDN1+aDN2) and Startle/Escape (GF). Sustained bitter
    /// contact with a suppressed MN9 readout (Feeding01 below
    /// <see cref="RejectFeedingThreshold"/>) forces Reject: the fly leaves
    /// Feed, backs away and cleans its mouth for 1-2 s. No Unity time is read
    /// here.
    /// </summary>
    public sealed class FlyStateMachine
    {
        public float ThreatStartle = 0.35f;
        public float ThreatEscape = 0.60f;
        public float ThreatCalm = 0.18f;
        public float FeedEnter = 0.32f;
        public float FeedExit = 0.18f;
        public float GroomEnter = 0.60f;
        public float GroomExit = 0.30f;

        [Tooltip("Smoothed Grooming01 at or above this value lets the neural circuit start a grooming bout.")]
        public float NeuralGroomEnter = 0.36f;

        [Tooltip("Smoothed Escape01 at or above this value starts a startle/escape sequence.")]
        public float NeuralEscapeEnter = 0.55f;

        [Tooltip("Escape01 must fall to this value before the neural escape latch clears.")]
        public float NeuralEscapeExit = 0.35f;

        [Tooltip("When a groom/escape circuit is connected, Grooming01 gates Groom instead of the behavioural urge.")]
        public bool NeuralGroomGate = false;

        [Tooltip("Feeding01 (MN9) below this value while bitter contact is active counts towards rejection.")]
        public float RejectFeedingThreshold = 0.15f;

        [Tooltip("Seconds the MN9 readout must stay suppressed during bitter contact before Reject starts.")]
        public float RejectConfirmSeconds = 0.30f;

        [Tooltip("Seconds after a Reject bout during which a new Reject cannot start.")]
        public float RejectBitterCooldownSeconds = 6f;

        public FlyState State { get; private set; } = FlyState.Idle;

        public float StateTime { get; private set; }
        public float GroomUrge { get; private set; }
        public bool ChangedThisStep { get; private set; }
        public bool IsDead => dead;

        /// <summary>True while the GF readout keeps the escape sequence latched.</summary>
        public bool NeuralEscapeLatched => neuralEscapeLatch;

        float idleTarget = 1.2f;
        float walkTarget = 2.2f;
        float feedBout = 4f;
        float groomBout = 2f;
        float feedHighTime;
        float feedLowTime;
        float threatHighTime;
        float calmTime;
        float threatCooldown;
        float groomCooldown;
        float rejectBout = 1.5f;
        float bitterLowTime;
        float bitterCooldown;
        bool neuralEscapeLatch;
        bool dead;

        public void Reset(FlyState initial = FlyState.Idle)
        {
            State = initial;
            StateTime = 0f;
            GroomUrge = 0.12f;
            ChangedThisStep = false;
            dead = false;
            idleTarget = 1.2f;
            walkTarget = 2.2f;
            feedBout = 4f;
            groomBout = 2f;
            feedHighTime = feedLowTime = threatHighTime = calmTime = 0f;
            threatCooldown = 0f;
            groomCooldown = 0f;
            rejectBout = 1.5f;
            bitterLowTime = 0f;
            bitterCooldown = 0f;
            neuralEscapeLatch = false;
        }

        public void Kill()
        {
            if (dead) return;
            dead = true;
            Enter(FlyState.Die);
        }

        public FlyState Step(float dt, FlySenses.Sense sense, float feeding, float grooming, ref FlyRng rng,
            float escape = 0f)
        {
            ChangedThisStep = false;
            if (dt <= 0f) return State;

            StateTime += dt;
            groomCooldown = Mathf.Max(0f, groomCooldown - dt);
            threatCooldown = Mathf.Max(0f, threatCooldown - dt);
            bitterCooldown = Mathf.Max(0f, bitterCooldown - dt);
            UpdateNeuralEscapeLatch(escape);

            FeedPressure(sense, feeding, dt);
            RejectPressure(sense, feeding, dt);
            ThreatPressure(sense, dt);
            GroomPressure(sense, feeding, grooming, dt);

            if (dead)
            {
                if (State != FlyState.Die) Enter(FlyState.Die);
                return State;
            }

            if (State == FlyState.Startle || State == FlyState.Escape)
            {
                if (State == FlyState.Startle && StateTime >= 0.22f &&
                    (sense.Threat01 >= ThreatEscape || neuralEscapeLatch))
                {
                    Enter(FlyState.Escape);
                    return State;
                }

                if (State == FlyState.Startle && StateTime >= 0.55f && sense.Threat01 >= 0.35f)
                {
                    Enter(FlyState.Escape);
                    return State;
                }

                // A latched GF readout keeps the escape sequence running; a
                // stationary hand alone must not freeze the fly forever.
                if (State == FlyState.Startle && StateTime >= 1.2f && !neuralEscapeLatch)
                {
                    threatCooldown = 1.2f;
                    Enter(FlyState.Idle, IdleDuration(ref rng));
                    return State;
                }

                if (StateTime >= 0.30f && calmTime >= 0.40f && !neuralEscapeLatch)
                {
                    threatCooldown = 1.2f;
                    Enter(FlyState.Idle, IdleDuration(ref rng));
                }
                else if (State == FlyState.Escape && StateTime >= 2.5f && !neuralEscapeLatch)
                {
                    // Do not let a stationary hand keep the fly running forever.
                    threatCooldown = 1.2f;
                    Enter(FlyState.Idle, IdleDuration(ref rng));
                }
                return State;
            }

            if (sense.Touch || neuralEscapeLatch ||
                (threatCooldown <= 0f && threatHighTime >= 0.09f))
            {
                // Always freeze first, even on contact: the startle beat is what
                // makes the reaction readable.
                Enter(FlyState.Startle);
                return State;
            }

            // Bitter rejection: MN9 suppressed under bitter contact leaves Feed
            // (or interrupts a walk) for a short retreat-and-clean bout. The
            // retreat target is set by the caller on the state change.
            if (State == FlyState.Reject)
            {
                if (StateTime >= rejectBout)
                {
                    bitterCooldown = RejectBitterCooldownSeconds;
                    bitterLowTime = 0f;
                    Enter(FlyState.Idle, IdleDuration(ref rng));
                }
                return State;
            }

            if (bitterCooldown <= 0f && bitterLowTime >= RejectConfirmSeconds)
            {
                rejectBout = rng.Range(1.0f, 2.0f);
                bitterLowTime = 0f;
                Enter(FlyState.Reject);
                return State;
            }

            switch (State)
            {
                case FlyState.Feed:
                    if (StateTime >= feedBout || feedLowTime >= 0.45f || (!sense.FoodContact && StateTime >= 0.55f))
                    {
                        GroomUrge = Mathf.Max(GroomUrge, 0.22f);
                        walkTarget = rng.Range(1.4f, 2.8f);
                        Enter(FlyState.Walk);
                    }
                    break;

                case FlyState.Groom:
                    if (StateTime >= groomBout || (StateTime >= 0.55f && GroomUrge < GroomExit))
                    {
                        groomCooldown = rng.Range(4f, 8f);
                        GroomUrge = 0.12f;
                        Enter(FlyState.Idle, IdleDuration(ref rng));
                    }
                    break;

                default:
                    if (sense.FoodContact && feedHighTime >= 0.20f && StateTime >= 0.25f)
                    {
                        feedBout = rng.Range(2.2f, 7.0f);
                        Enter(FlyState.Feed);
                    }
                    else if (groomCooldown <= 0f &&
                             (NeuralGroomGate
                                 ? grooming >= NeuralGroomEnter
                                 : GroomUrge >= GroomEnter || grooming >= NeuralGroomEnter))
                    {
                        groomBout = rng.Range(1.3f, 3.2f);
                        Enter(FlyState.Groom);
                    }
                    else if (State == FlyState.Idle)
                    {
                        if (StateTime >= idleTarget)
                        {
                            walkTarget = rng.Range(1.0f, 2.6f);
                            Enter(FlyState.Walk);
                        }
                    }
                    else if (State == FlyState.Walk)
                    {
                        if (StateTime >= walkTarget)
                            Enter(FlyState.Idle, IdleDuration(ref rng));
                    }
                    break;
            }

            return State;
        }

        void UpdateNeuralEscapeLatch(float escape)
        {
            if (escape >= NeuralEscapeEnter) neuralEscapeLatch = true;
            else if (escape <= NeuralEscapeExit) neuralEscapeLatch = false;
        }

        void RejectPressure(FlySenses.Sense sense, float feeding, float dt)
        {
            // Require a sustained suppression so a brief gap in the 50 ms MN9
            // spike window during normal feeding cannot trigger a rejection.
            bool suppressing = sense.BitterContact && feeding < RejectFeedingThreshold;
            bitterLowTime = suppressing ? bitterLowTime + dt : 0f;
        }

        void FeedPressure(FlySenses.Sense sense, float feeding, float dt)
        {
            bool hungry = sense.FoodContact && feeding >= FeedEnter;
            bool satisfied = !sense.FoodContact || feeding <= FeedExit;
            feedHighTime = hungry ? feedHighTime + dt : 0f;
            feedLowTime = satisfied ? feedLowTime + dt : 0f;
        }

        void ThreatPressure(FlySenses.Sense sense, float dt)
        {
            if (threatCooldown > 0f)
            {
                threatHighTime = 0f;
                calmTime = 0f;
                return;
            }

            threatHighTime = sense.Threat01 >= ThreatStartle ? threatHighTime + dt : 0f;
            calmTime = sense.Threat01 <= ThreatCalm ? calmTime + dt : 0f;
        }

        void GroomPressure(FlySenses.Sense sense, float feeding, float grooming, float dt)
        {
            if (State == FlyState.Groom)
            {
                GroomUrge = Mathf.MoveTowards(GroomUrge, 0.15f, 0.35f * dt);
                return;
            }

            if (sense.Threat01 >= ThreatStartle || sense.FoodContact && feeding >= FeedEnter)
            {
                GroomUrge = Mathf.MoveTowards(GroomUrge, 0.05f, 0.25f * dt);
                return;
            }

            float rate = State == FlyState.Idle ? 0.15f : 0.06f;
            GroomUrge = Mathf.Clamp01(GroomUrge + rate * dt + Mathf.Clamp01(grooming) * 0.06f * dt);
        }

        float IdleDuration(ref FlyRng rng) => rng.Range(0.9f, 3.0f);

        void Enter(FlyState next, float idle = -1f)
        {
            if (State == next && next != FlyState.Die) return;
            ChangedThisStep = State != next;
            State = next;
            StateTime = 0f;
            if (next == FlyState.Idle)
                idleTarget = idle >= 0f ? idle : 1.2f;
            if (next == FlyState.Die)
            {
                feedHighTime = 0f;
                threatHighTime = 0f;
            }
        }
    }
}
