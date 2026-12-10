using System;
using System.Globalization;
using System.Reflection;
using Fruchtfliege.Handaktionen;
using Fruchtfliege.Nahaufnahme;
using FlyStudy.Neural;
using UnityEngine;

namespace FlyStudy.Behavior
{
    /// <summary>
    /// The real-time fly: deterministic fixed-step behaviour, Playables skeletal
    /// blending, a neural feeding drive, hand sensing, and the macro arena.
    ///
    /// The wrapper is not modified. This component installs itself after the
    /// scene loads (or can be placed by hand), takes over PilotController's
    /// IFlyBehaviorSource slot, and leaves the wrapper's scripts untouched.
    /// </summary>
    [DefaultExecutionOrder(300)]
    public sealed class RealTimeFly : MonoBehaviour, IFlyBehaviorSource
    {
        enum Mode
        {
            Landing,
            Surface,
            Ride,
            Perch,
            TakeOff,
            Dead
        }

        enum RideKind
        {
            None,
            Rescue,
            Crawl
        }

        [Header("Determinism")]
        public uint seed = 20261209u;
        public float simulationStep = 1f / 60f;
        public int maxStepsPerFrame = 6;

        [Header("Visual")]
        [Tooltip("The demo hand's fingers are the weakest macro asset, so the interaction is presented as a soft brush held by the hand. Set false for the original hand.")]
        public bool useBrushTool = false;

        [Header("Debug")]
        public bool logStateChanges = true;

        public float BodyLift = 0.0085f;
        public float SwatRadius = 0.055f;

        [Header("Dust (grooming drive)")]
        [Tooltip("Seconds between dust accumulation steps.")]
        public float dustInterval = 22f;

        [Tooltip("Dust level at the start (1 = the fly lands already carrying some dust).")]
        public float initialDustLevel = 1f;

        [Tooltip("Highest dust level; the brain maps it to the sad093 drive.")]
        public float dustMaxLevel = 4f;

        [Tooltip("Dust removed per second of grooming, in level units.")]
        public float dustCleanPerSecond = 0.12f;

        PilotController controller;
        HandaktionenSteuerung hand;
        FliegenAnimationenV3 legacyAnimations;
        ExperimentConfig config;
        Transform fly;
        Transform rig;
        Transform head;
        Transform mouth;
        Quaternion mouthBase;
        Transform palm;
        Transform[] fingertips;

        FlyArena arena;
        FlyAnimator animator;
        readonly FlyLocomotion locomotion = new FlyLocomotion();
        readonly FlySenses senses = new FlySenses();
        readonly FlyStateMachine stateMachine = new FlyStateMachine();
        readonly LiveHandInput input = new LiveHandInput();

        NeuralFlyBrain brainComponent;
        IFlyBrain brain;
        bool brainReady;
        float fallbackFeeding;
        float dustLevel;
        float nextDustTime;

        FlyRng rng;
        bool initialized;
        bool paused = true;
        bool dead;

        Mode mode = Mode.Landing;
        float modeTime;
        float simTime;
        float accumulator;
        float speedLogTimer;
        float simAtLastLog;
        float escapeRefresh;

        Vector3 landingStart;
        Quaternion landingStartRotation;
        Vector3 landingTarget;
        Quaternion landingTargetRotation;
        float landingDuration = 1.2f;
        float landingHeading;

        float rideTime;
        RideKind rideKind = RideKind.None;
        Vector3 rideEntryPosition;
        Quaternion rideEntryRotation;
        float perchUntil;
        float deathTime;
        Vector3 deathPosition;
        Quaternion deathRotation;

        Vector3 takeoffStart;
        Quaternion takeoffStartRotation;
        Vector3 takeoffTarget;
        Quaternion takeoffTargetRotation;
        float takeoffDuration = 0.95f;
        float takeoffHeading;

        Vector3 simPosition;
        Quaternion simRotation;
        Vector3 previousPosition;
        Quaternion previousRotation;

        float yawBase;
        float modelYawBase;

        bool bitterContactWas;
        bool tasteTestProbe;
        int tasteProbeStage;
        float tasteProbeDeadline;

        public string SourceId =>
            brainReady
                ? "realtime-fly+" + (brainComponent != null ? brainComponent.SourceId : "brain") +
                  (brainComponent != null && brainComponent.UsingTasteCircuit ? "+taste-circuit" : string.Empty) +
                  (brainComponent != null && brainComponent.GroomEscapeReady
                      ? (brainComponent.GroomEscape.IsSynthetic
                          ? "+groom-escape-synthetic"
                          : "+groom-escape")
                      : "+behavioural-groom-escape")
                : "realtime-fly+pilot-drive";

        public bool Ready => initialized;

        // -------------------------------------------------------------- install

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void Install()
        {
            var existing = FindFirstObjectByType<RealTimeFly>(FindObjectsInactive.Include);
            if (existing != null) return;

            var hand = FindFirstObjectByType<HandaktionenSteuerung>(FindObjectsInactive.Include);
            var pilot = FindFirstObjectByType<PilotController>(FindObjectsInactive.Include);
            if (hand == null || pilot == null) return;

            var go = new GameObject("Fly Arena (runtime)");
            go.AddComponent<RealTimeFly>();
            Debug.Log("RealTimeFly: installed at runtime; the wrapper scripts were not modified.");
        }

        void Start()
        {
            if (initialized) return;

            controller = FindFirstObjectByType<PilotController>(FindObjectsInactive.Include);
            hand = FindFirstObjectByType<HandaktionenSteuerung>(FindObjectsInactive.Include);
            if (controller == null || hand == null)
            {
                Debug.LogError("RealTimeFly: pilot controller or hand rig not found.");
                enabled = false;
                return;
            }

            legacyAnimations = hand.GetComponent<FliegenAnimationenV3>();
            config = controller.config != null ? controller.config : Resources.Load<ExperimentConfig>("ExperimentConfig");
            Initialize(controller, hand, legacyAnimations, config);
        }

        public void Initialize(PilotController pilotController, HandaktionenSteuerung handController,
            FliegenAnimationenV3 animationController, ExperimentConfig experimentConfig)
        {
            if (initialized) return;
            if (pilotController == null || handController == null || handController.fliege == null)
            {
                Debug.LogError("RealTimeFly: missing controller, hand, or fly root.");
                return;
            }

            controller = pilotController;
            hand = handController;
            legacyAnimations = animationController;
            config = experimentConfig;
            fly = hand.fliege;
            hand.demoFlug = false;
            hand.markierung = null;

            DisableWrapperBehaviours();
            if (legacyAnimations != null) legacyAnimations.enabled = false;
            foreach (Animation animation in fly.GetComponentsInChildren<Animation>(true))
                animation.enabled = false;

            rig = legacyAnimations != null && legacyAnimations.rig != null
                ? legacyAnimations.rig.transform
                : FindRig(fly);
            if (rig == null)
            {
                Debug.LogError("RealTimeFly: the fly skeleton root was not found.");
                return;
            }

            head = FindDeep(rig, "Head");
            mouth = FindDeep(rig, "Mouth");
            if (mouth == null) mouth = FindDeep(rig, "mouth");
            if (mouth != null) mouthBase = mouth.localRotation;
            palm = hand.handflaeche;
            fingertips = FindFingertips();

            Camera camera = hand.zielKamera != null ? hand.zielKamera : Camera.main;
            if (camera == null)
            {
                Debug.LogError("RealTimeFly: no camera found for the arena.");
                return;
            }

            arena = GetComponent<FlyArena>();
            if (arena == null) arena = gameObject.AddComponent<FlyArena>();
            Transform rightForearm = hand.rechteHand != null ? hand.rechteHand.Find("Unterarm") : null;
            arena.Build(hand.transform, camera, palm, fingertips, hand.rechteHand, rightForearm, useBrushTool);
            if (arena.Food == null)
            {
                Debug.LogError("RealTimeFly: the arena food source was not created.");
                return;
            }

            if (arena.HasBrushTool)
            {
                // The brush replaces the demo hand's fingers in close-up. The fly
                // perches on the bristles and senses the brush tip.
                palm = arena.Perch;
                fingertips = new[] { arena.BrushTip };
                input.FingerRadius = 0.015f;
                hand.markierung = null;
            }

            input.Configure(fly, arena.Food, palm, fingertips);
            input.SenseRadius = 0.105f;
            input.TouchGap = 0.0035f;
            input.FoodRadius = 0.045f;

            locomotion.SetBounds(arena.Min, arena.Max);
            locomotion.AttractionPoint = arena.FoodPoint;
            locomotion.HasAttraction = true;
            locomotion.AttractionWeight = 0.65f;

            CalibrateYaw();

            Vector3 start = fly.localPosition;
            landingTarget = new Vector3(
                arena.Center.x + 0.028f,
                FlyArena.SurfaceY + BodyLift,
                arena.Center.y - 0.032f);
            landingStart = start;
            landingStartRotation = fly.localRotation;
            Vector3 flat = landingTarget - start;
            flat.y = 0f;
            float landingYaw = flat.sqrMagnitude > 0.0001f
                ? Mathf.Atan2(flat.x, flat.z) * Mathf.Rad2Deg
                : fly.localRotation.eulerAngles.y;
            landingHeading = landingYaw;
            landingTargetRotation = Quaternion.Euler(0f, ModelYawFor(landingYaw), 0f);
            float distance = Vector3.Distance(start, landingTarget);
            landingDuration = Mathf.Clamp(distance / 0.26f + 0.35f, 0.65f, 1.65f);

            locomotion.Initialize(new Vector2(landingTarget.x, landingTarget.z), landingYaw);
            senses.Reset();
            stateMachine.Reset();
            tasteTestProbe = HasCommandLineArg("-pilotTasteTest");
            if (tasteTestProbe)
                Debug.Log("RealTimeFly: -pilotTasteTest active; the fly will walk to the bitter drop after feeding (test staging only).");
            rng = new FlyRng(seed);
            mode = Mode.Landing;
            modeTime = 0f;
            simTime = 0f;
            accumulator = 0f;
            simPosition = start;
            previousPosition = start;
            simRotation = landingStartRotation;
            previousRotation = landingStartRotation;

            if (controller.StudyMode == StudyMode.MainStudy)
            {
                SetUpBrain();
            }
            else
            {
                brainReady = false;
                Debug.Log("RealTimeFly: ProtocolPilot uses the deterministic pilot feeding drive. " +
                          "The LIF circuit is only claimed by MainStudy.");
            }

            dustLevel = Mathf.Clamp(initialDustLevel, 0f, dustMaxLevel);
            nextDustTime = dustInterval;
            stateMachine.NeuralGroomGate = brainReady && brainComponent.GroomEscapeReady;
            if (brainReady) brain.SetDust(dustLevel);

            SetUpAnimator();
            SubscribeHand();
            TakeOverControllerSlot();

            initialized = true;
            Debug.Log($"RealTimeFly: ready; source={SourceId}; arena={arena.Center} r={arena.Radius}; " +
                      $"start={start.ToString("F4")}; landing={landingTarget.ToString("F4")} over {landingDuration:F2}s; " +
                      $"brain={brainReady}; step={simulationStep:F4}s; seed={seed}");
            if (controller.InteractionActive) paused = false;
        }

        void DisableWrapperBehaviours()
        {
            foreach (MonoBehaviour behaviour in controller.GetComponents<MonoBehaviour>())
            {
                if (behaviour == null || behaviour == this) continue;
                if (behaviour is IFlyBehaviorSource) behaviour.enabled = false;
            }
        }

        void TakeOverControllerSlot()
        {
            try
            {
                FieldInfo field = typeof(PilotController).GetField("behavior", BindingFlags.Instance | BindingFlags.NonPublic);
                if (field != null && field.FieldType.IsInstanceOfType(this))
                {
                    field.SetValue(controller, this);
                    return;
                }
            }
            catch (Exception exception)
            {
                Debug.LogWarning("RealTimeFly: could not replace the controller behaviour slot: " + exception.Message);
            }

            Debug.LogWarning("RealTimeFly: the controller slot still points at the wrapper behaviour; " +
                             "simulation and session logs will still run, but behavior_source may say the old id.");
        }

        void SetUpBrain()
        {
            brainComponent = controller.GetComponent<NeuralFlyBrain>();
            if (brainComponent == null)
                brainComponent = controller.gameObject.AddComponent<NeuralFlyBrain>();

            brainComponent.StopSimulation();
            brainComponent.enabled = false;
            brain = brainComponent;
            brainReady = brainComponent.Ready;
            if (!brainReady)
            {
                Debug.LogError("RealTimeFly: the neural circuit is not ready; using the deterministic pilot feeding drive. " +
                               "This must not happen in MainStudy.");
            }
        }

        void SetUpAnimator()
        {
            Animator animatorComponent = rig.GetComponent<Animator>();
            if (animatorComponent == null) animatorComponent = rig.gameObject.AddComponent<Animator>();

            AnimationClip idle = FlyAnimator.LoadClip("Fly_Idle");
            AnimationClip walk = FlyAnimator.LoadClip("Fly_Walk");
            AnimationClip feed = FlyAnimator.LoadClip("Fly_Feed");
            AnimationClip groom = FlyAnimator.LoadClip("Fly_Groom");
            AnimationClip startle = FlyAnimator.LoadClip("Fly_Startle");
            AnimationClip die = FlyAnimator.LoadClip("Fly_Die");
            AnimationClip squash = FlyAnimator.LoadClip("Fly_Squash");
            if (idle == null)
                Debug.LogError("RealTimeFly: Resources/Animation/Fly_Idle.anim is missing. Run Tools/Fly Study/Export Fly Animation Clips.");
            animator = new FlyAnimator(animatorComponent, idle, walk, feed, groom, startle, startle, die, squash);
            if (animator.Ready)
            {
                animator.Step(0f, FlyState.Idle, 0f, 0f);
                animator.Apply();
            }
        }

        void SubscribeHand()
        {
            hand.RettungGestartet += OnRescueStarted;
            hand.KrabbelnGestartet += OnCrawlStarted;
            hand.SchlagKontakt += OnSwatContact;
        }

        void OnDestroy()
        {
            if (hand != null)
            {
                hand.RettungGestartet -= OnRescueStarted;
                hand.KrabbelnGestartet -= OnCrawlStarted;
                hand.SchlagKontakt -= OnSwatContact;
            }
            animator?.Dispose();
        }

        // -------------------------------------------------------------- update

        public void SetPaused(bool value)
        {
            paused = value;
        }

        void Update()
        {
            if (!initialized) return;

            bool active = controller != null && controller.InteractionActive;
            paused = !active;

            if (!paused)
            {
                accumulator += Mathf.Min(Time.deltaTime, 0.20f);
                int steps = 0;
                while (accumulator >= simulationStep && steps < maxStepsPerFrame)
                {
                    StepSimulation(simulationStep);
                    accumulator -= simulationStep;
                    steps++;
                }
                if (steps >= maxStepsPerFrame && accumulator > simulationStep)
                    accumulator = 0f;

                speedLogTimer += Time.unscaledDeltaTime;
                if (speedLogTimer >= 30f)
                {
                    float sim = simTime - simAtLastLog;
                    controller.Log("sim_speed", (sim / speedLogTimer).ToString("F3"));
                    simAtLastLog = simTime;
                    speedLogTimer = 0f;
                }
            }

        }

        void StepSimulation(float dt)
        {
            simTime += dt;
            modeTime += dt;
            input.Sample(FlyWorldPosition());

            switch (mode)
            {
                case Mode.Landing: StepLanding(dt); break;
                case Mode.Ride: StepRide(dt); break;
                case Mode.Perch: StepPerch(dt); break;
                case Mode.TakeOff: StepTakeoff(dt); break;
                case Mode.Dead: StepDead(dt); break;
                default: StepSurface(dt); break;
            }

            if (mode == Mode.Ride && !hand.AktionAktiv)
            {
                mode = Mode.Perch;
                modeTime = 0f;
                perchUntil = simTime + 5.5f;
                rideKind = RideKind.None;
                controller.Log("fly_perch", "after hand action");
                if (animator != null) animator.Step(0f, FlyState.Groom, 0f, 0f);
            }

            input.ClearPulses();
        }

        void StepLanding(float dt)
        {
            StepBrain(dt, false, 0f);
            float t = Mathf.Clamp01(modeTime / Mathf.Max(0.05f, landingDuration));
            float eased = t * t * (3f - 2f * t);
            Vector3 position = Vector3.Lerp(landingStart, landingTarget, eased);
            position.y += Mathf.Sin(t * Mathf.PI) * 0.045f;
            Quaternion rotation = Quaternion.Slerp(landingStartRotation, landingTargetRotation, eased);

            previousPosition = simPosition;
            previousRotation = simRotation;
            simPosition = position;
            simRotation = rotation;

            if (animator != null) animator.Step(dt, FlyState.Startle, 1f, modeTime);

            if (t >= 1f)
            {
                mode = Mode.Surface;
                modeTime = 0f;
                simPosition = landingTarget;
                previousPosition = landingTarget;
                simRotation = landingTargetRotation;
                previousRotation = landingTargetRotation;
                locomotion.Initialize(new Vector2(landingTarget.x, landingTarget.z), landingHeading);
                stateMachine.Reset();
                controller.Log("fly_landed", landingTarget.ToString("F4"));
            }
        }

        void StepSurface(float dt)
        {
            FlySenses.Sense sense = senses.Read(input, FlyWorldPosition(), arena.Food.position, input.FoodRadius,
                arena.BitterDrop != null ? arena.BitterDrop.position : Vector3.zero,
                FlyArena.BitterContactRadius, dt);
            bool handAction = mode == Mode.Ride || (hand != null && hand.AktionAktiv);
            if (handAction)
            {
                sense.Threat01 = 0f;
                sense.Touch = false;
                sense.Swat = false;
            }

            // Without the taste circuit there is no bitter population to drive:
            // keep the pre-taste behaviour exactly (the fly ignores the drop).
            bool tasteReady = brainReady && brainComponent != null && brainComponent.TasteReady;
            if (!tasteReady) sense.BitterContact = false;

            StepBrain(dt, sense.FoodContact && !dead, sense.HandApproach01, sense.BitterContact && !dead);
            LogTasteBitterEdge(sense);
            float feeding = brainReady ? brain.Feeding : fallbackFeeding;
            float grooming = brainReady ? brain.Grooming : 0f;
            float escape = brainReady ? brain.Escape : 0f;

            FlyState before = stateMachine.State;
            FlyState now = stateMachine.Step(dt, sense, feeding, grooming, ref rng, escape);
            if (now == FlyState.Die)
            {
                EnterDead();
                return;
            }

            if (now != before)
            {
                OnStateChanged(before, now, sense);
                if (logStateChanges) controller.Log("fly_state", now + "; t=" + simTime.ToString("F2"));
            }

            UpdateTasteProbe(now, sense);

            Vector3 handLocal = hand.transform.InverseTransformPoint(sense.HandPosition);
            Vector2 threat = new Vector2(handLocal.x, handLocal.z);

            switch (now)
            {
                case FlyState.Walk:
                    locomotion.Resume();
                    if (tasteProbeStage == 1) locomotion.SetTarget(arena.BitterPoint);
                    locomotion.Step(dt, ref rng);
                    break;

                case FlyState.Escape:
                    escapeRefresh -= dt;
                    if (before != FlyState.Escape || escapeRefresh <= 0f)
                    {
                        locomotion.EscapeFrom(threat, ref rng, 1.2f);
                        escapeRefresh = 0.38f;
                    }
                    locomotion.Step(dt, ref rng);
                    break;

                case FlyState.Feed:
                    if (tasteProbeStage == 1)
                    {
                        // Test staging only: walk from the sweet drop to the bitter drop.
                        locomotion.Resume();
                        locomotion.SetTarget(arena.BitterPoint);
                        locomotion.Face(arena.BitterPoint);
                    }
                    else
                    {
                        locomotion.Hold(0.7f);
                        locomotion.Face(arena.FoodPoint);
                    }
                    locomotion.Step(dt, ref rng);
                    break;

                case FlyState.Reject:
                    // Retreat target was set on entering Reject; just walk it out
                    // while the groom clip cleans the mouth.
                    locomotion.Resume();
                    locomotion.Step(dt, ref rng);
                    break;

                default:
                    if (tasteProbeStage == 1 && now == FlyState.Idle)
                    {
                        locomotion.Resume();
                        locomotion.SetTarget(arena.BitterPoint);
                    }
                    else
                    {
                        locomotion.Hold(0.35f);
                    }
                    locomotion.Step(dt, ref rng);
                    break;
            }

            previousPosition = simPosition;
            previousRotation = simRotation;

            Vector2 flat = locomotion.Position;
            float bob = 0.0011f * Mathf.Sin(simTime * 11f) * (0.25f + locomotion.Speed01);
            float lift = 0f;
            float pitch = 0f;
            float roll = 0f;
            float yaw = ModelYawFor(locomotion.HeadingDeg);

            if (now == FlyState.Startle)
            {
                float hop = Mathf.Clamp01(stateMachine.StateTime / 0.32f);
                lift = Mathf.Sin(hop * Mathf.PI) * 0.013f;
                pitch = -8f * Mathf.Sin(hop * Mathf.PI);
            }
            else if (now == FlyState.Escape)
            {
                lift = 0.0035f;
                pitch = -5f;
            }
            else if (now == FlyState.Feed)
            {
                pitch = 7f;
                yaw += 8f * Mathf.Sin(simTime * 1.7f);
            }
            else if (now == FlyState.Groom || now == FlyState.Reject)
            {
                roll = 4f * Mathf.Sin(simTime * 9f);
                yaw += 5f * Mathf.Sin(simTime * 2.1f);
            }

            simPosition = new Vector3(flat.x, FlyArena.SurfaceY + BodyLift + bob + lift, flat.y);
            simRotation = Quaternion.Euler(pitch, yaw, roll);

            if (animator != null)
                animator.Step(dt, now, locomotion.Speed01, stateMachine.StateTime);
        }

        void OnStateChanged(FlyState before, FlyState now, FlySenses.Sense sense)
        {
            if (now == FlyState.Feed)
            {
                controller.Log("fly_feed", "feeding=" + (brainReady ? brain.Feeding.ToString("F2") : fallbackFeeding.ToString("F2")));
            }
            else if (now == FlyState.Groom)
            {
                controller.Log("fly_groom");
                if (brainReady && brain.Grooming >= stateMachine.NeuralGroomEnter)
                    controller.Log("groom_neural", NeuralGroomDetail());
            }
            else if (now == FlyState.Startle)
            {
                controller.Log("fly_startle", "proximity=" + sense.HandProximity01.ToString("F2"));
                if (brainReady && brain.Escape >= stateMachine.NeuralEscapeEnter)
                    controller.Log("escape_neural", NeuralEscapeDetail());
            }
            else if (now == FlyState.Escape)
            {
                controller.Log("fly_escape", "proximity=" + sense.HandProximity01.ToString("F2"));
            }
            else if (now == FlyState.Reject)
            {
                controller.Log("reject", "from=" + before + "; " + TasteDetail());

                // Back away from the bitter droplet; the state machine holds
                // Reject for 1-2 s with the groom clip cleaning the mouth.
                Vector2 flyFlat = locomotion.Position;
                Vector2 away = flyFlat - arena.BitterPoint;
                if (away.sqrMagnitude < 0.000001f) away = new Vector2(-1f, 0f);
                away.Normalize();
                Vector2 retreat = flyFlat + away * 0.055f;
                if ((retreat - flyFlat).sqrMagnitude < 0.0004f)
                {
                    Vector2 side = new Vector2(-away.y, away.x);
                    retreat = flyFlat + side * 0.055f;
                    if ((retreat - flyFlat).sqrMagnitude < 0.0004f)
                        retreat = flyFlat - side * 0.055f;
                }
                locomotion.SetTarget(retreat);
                locomotion.Resume();
            }
            else if (before == FlyState.Feed && now == FlyState.Walk)
            {
                Vector2 away = arena.FoodPoint + new Vector2(0.05f, 0.05f);
                locomotion.SetTarget(away);
                locomotion.Resume();
            }
        }

        void StepBrain(float dt, bool foodContact, float loom, bool bitterContact = false, bool saltContact = false)
        {
            if (brainReady)
            {
                brain.SetFoodContact(foodContact && !dead);
                brain.SetBitterContact(bitterContact && !dead);
                brain.SetSaltContact(saltContact && !dead);
                brain.SetHandProximity(input.HandPalmProximity01);
                brain.SetLoom(loom);
                UpdateDust(dt);
                if (!dead) brainComponent.StepCircuits(dt);
            }
            else
            {
                float target = foodContact && !dead ? 1f : 0f;
                float rate = target > fallbackFeeding ? 0.75f : 0.30f;
                fallbackFeeding = Mathf.MoveTowards(fallbackFeeding, target, rate * dt);
            }
        }

        void UpdateDust(float dt)
        {
            if (!brainReady || dead) return;

            // Grooming removes dust, so a dusty fly grooms in bouts instead of
            // staying in Groom forever.
            if (mode == Mode.Surface && stateMachine.State == FlyState.Groom && dustLevel > 0f)
            {
                dustLevel = Mathf.Max(0f, dustLevel - dustCleanPerSecond * dt);
                brain.SetDust(dustLevel);
            }

            if (simTime < nextDustTime) return;

            nextDustTime = simTime + dustInterval;
            dustLevel = Mathf.Min(dustMaxLevel, dustLevel + 1f);
            brain.SetDust(dustLevel);
            controller.Log("dust", "level=" + dustLevel.ToString("F2", CultureInfo.InvariantCulture));
        }

        string NeuralGroomDetail()
        {
            string rates = brainComponent != null && brainComponent.GroomEscapeReady
                ? "adn1_hz=" + brainComponent.GroomingAdn1RateHz.ToString("F1", CultureInfo.InvariantCulture) +
                  "; adn2_hz=" + brainComponent.GroomingAdn2RateHz.ToString("F1", CultureInfo.InvariantCulture)
                : "adn1_hz=0.0; adn2_hz=0.0";
            return rates + "; grooming=" + brain.Grooming.ToString("F3", CultureInfo.InvariantCulture) +
                   "; dust=" + dustLevel.ToString("F2", CultureInfo.InvariantCulture);
        }

        void LogTasteBitterEdge(FlySenses.Sense sense)
        {
            if (sense.BitterContact && !bitterContactWas)
            {
                bitterContactWas = true;
                controller.Log("taste_bitter", TasteDetail());
            }
            else if (!sense.BitterContact)
            {
                bitterContactWas = false;
            }
        }

        string TasteDetail()
        {
            if (brainComponent != null && brainReady)
            {
                return "mn9_hz=" + brainComponent.Mn9RateHz.ToString("F1", CultureInfo.InvariantCulture) +
                       "; sugar_hz=" + brainComponent.SugarRateHz.ToString("F1", CultureInfo.InvariantCulture) +
                       "; bitter_hz=" + brainComponent.BitterRateHz.ToString("F1", CultureInfo.InvariantCulture) +
                       "; salt_hz=" + brainComponent.SaltRateHz.ToString("F1", CultureInfo.InvariantCulture) +
                       "; feeding=" + brain.Feeding.ToString("F3", CultureInfo.InvariantCulture);
            }

            return "feeding=" + fallbackFeeding.ToString("F3", CultureInfo.InvariantCulture);
        }

        /// <summary>
        /// Test staging for -pilotTasteTest: once the fly is feeding on the sweet
        /// drop (or after a short timeout), walk it over to the bitter drop so
        /// the taste_bitter -> reject sequence is exercised end to end. The
        /// neural dynamics themselves are never staged.
        /// </summary>
        void UpdateTasteProbe(FlyState now, FlySenses.Sense sense)
        {
            if (!tasteTestProbe) return;

            if (tasteProbeStage == 0)
            {
                if (now == FlyState.Feed || simTime >= 5f)
                {
                    tasteProbeStage = 1;
                    tasteProbeDeadline = simTime + 25f;
                    Debug.Log("RealTimeFly: taste probe heading for the bitter drop.");
                }
            }
            else if (tasteProbeStage == 1)
            {
                if (sense.BitterContact)
                {
                    tasteProbeStage = 2;
                    Debug.Log("RealTimeFly: taste probe reached the bitter drop.");
                }
                else if (simTime >= tasteProbeDeadline)
                {
                    tasteProbeStage = 99;
                    Debug.LogWarning("RealTimeFly: taste probe timed out before bitter contact.");
                }
            }
        }

        static bool HasCommandLineArg(string arg)
        {
            foreach (string value in Environment.GetCommandLineArgs())
                if (string.Equals(value, arg, StringComparison.OrdinalIgnoreCase)) return true;
            return false;
        }

        string NeuralEscapeDetail()
        {
            string rates = brainComponent != null && brainComponent.GroomEscapeReady
                ? "gf_hz=" + brainComponent.EscapeGfRateHz.ToString("F1", CultureInfo.InvariantCulture)
                : "gf_hz=0.0";
            return rates + "; escape=" + brain.Escape.ToString("F3", CultureInfo.InvariantCulture) +
                   "; loom=" + (brainComponent != null
                       ? brainComponent.Loom01.ToString("F3", CultureInfo.InvariantCulture)
                       : "0.000");
        }

        void StepRide(float dt)
        {
            rideTime += dt;
            StepBrain(dt, false, 0f);

            if (animator != null)
                animator.Step(dt, FlyState.Walk, 0.25f, rideTime);

            float blendStart = rideKind == RideKind.Rescue ? 1.35f : 0.85f;
            float blendLength = rideKind == RideKind.Rescue ? 0.85f : 0.55f;
            if (rideTime > blendStart + blendLength && !hand.AktionAktiv)
            {
                mode = Mode.Perch;
                modeTime = 0f;
                perchUntil = simTime + 5.5f;
                rideKind = RideKind.None;
                if (animator != null) animator.Step(0f, FlyState.Groom, 0f, 0f);
            }
        }

        void StepPerch(float dt)
        {
            StepBrain(dt, false, 0f);
            if (animator != null) animator.Step(dt, FlyState.Groom, 0f, modeTime);

            if (simTime >= perchUntil)
                BeginTakeoff();
        }

        void StepTakeoff(float dt)
        {
            StepBrain(dt, false, 0f);
            float t = Mathf.Clamp01(modeTime / takeoffDuration);
            float eased = t * t * (3f - 2f * t);
            Vector3 position = Vector3.Lerp(takeoffStart, takeoffTarget, eased);
            position.y += Mathf.Sin(t * Mathf.PI) * 0.055f;
            Quaternion rotation = Quaternion.Slerp(takeoffStartRotation, takeoffTargetRotation, eased);
            fly.localPosition = position;
            fly.localRotation = rotation;
            simPosition = position;
            simRotation = rotation;
            if (animator != null) animator.Step(dt, FlyState.Startle, 1f, modeTime);

            if (t >= 1f)
            {
                mode = Mode.Surface;
                modeTime = 0f;
                locomotion.Initialize(new Vector2(takeoffTarget.x, takeoffTarget.z), takeoffHeading);
                stateMachine.Reset();
                previousPosition = takeoffTarget;
                simPosition = takeoffTarget;
                previousRotation = takeoffTargetRotation;
                simRotation = takeoffTargetRotation;
                controller.Log("fly_perch_end", takeoffTarget.ToString("F4"));
            }
        }

        void StepDead(float dt)
        {
            deathTime += dt;
            if (animator != null) animator.Step(dt, FlyState.Die, 0f, deathTime);
        }

        void EnterDead()
        {
            if (dead) return;
            bool handDriven = mode == Mode.Ride;
            dead = true;
            mode = Mode.Dead;
            modeTime = 0f;
            deathTime = 0f;
            deathPosition = handDriven ? fly.localPosition : simPosition;
            deathRotation = handDriven ? fly.localRotation : simRotation;
            if (brainReady) brain.NotifySwat();
            stateMachine.Kill();
            controller.Log("fly_died", "pos=" + deathPosition.ToString("F4"));
            if (animator != null) animator.Step(0f, FlyState.Die, 0f, 0f);
        }

        // -------------------------------------------------------------- visuals

        void LateUpdate()
        {
            if (!initialized || fly == null) return;

            float alpha = Mathf.Clamp01(accumulator / Mathf.Max(0.0001f, simulationStep));

            switch (mode)
            {
                case Mode.Surface:
                    fly.localPosition = Vector3.Lerp(previousPosition, simPosition, alpha);
                    fly.localRotation = Quaternion.Slerp(previousRotation, simRotation, alpha);
                    break;

                case Mode.Landing:
                case Mode.TakeOff:
                    fly.localPosition = simPosition;
                    fly.localRotation = simRotation;
                    break;

                case Mode.Ride:
                    ApplyRideBlend();
                    break;

                case Mode.Perch:
                    ApplyPerch();
                    break;

                case Mode.Dead:
                    ApplyDeath();
                    break;
            }

            if (arena != null)
            {
                bool high = mode == Mode.Ride || mode == Mode.Perch;
                Vector3 focus = mode == Mode.Ride ? fly.localPosition : simPosition;
                arena.SetHighFraming(high, focus);
                Vector3 handLocal = hand != null ? hand.transform.InverseTransformPoint(input.HandPosition) : Vector3.zero;
                arena.Tick(fly.localPosition, locomotion.Speed01, input.HandProximity01, handLocal);
            }

            if (animator != null) animator.Apply();

            if (mouth != null)
            {
                float feed = stateMachine.State == FlyState.Feed ? 1f
                    : stateMachine.State == FlyState.Reject ? 0.35f : 0f;
                float pump = 1f + 0.30f * Mathf.Sin(simTime * 18f);
                Quaternion target = mouthBase * Quaternion.Euler(-20f * feed * pump, 0f, 0f);
                mouth.localRotation = Quaternion.Slerp(mouth.localRotation, target, Mathf.Clamp01(Time.deltaTime * 12f));
            }
        }

        void ApplyRideBlend()
        {
            if (hand == null || palm == null || !hand.AktionAktiv) return;

            // Stretch the hand clip's short 0.18 s fly blend into a real glide, so
            // a rescue never looks like a teleport even when the fly is far away.
            if (rideTime < 0.45f)
            {
                float entry = Mathf.Clamp01(rideTime / 0.45f);
                entry = entry * entry * (3f - 2f * entry);
                fly.localPosition = Vector3.Lerp(rideEntryPosition, fly.localPosition, entry);
                fly.localRotation = Quaternion.Slerp(rideEntryRotation, fly.localRotation, entry);
                return;
            }

            float blendStart = rideKind == RideKind.Rescue ? 1.35f : 0.85f;
            float blendLength = rideKind == RideKind.Rescue ? 0.85f : 0.55f;
            if (rideTime <= blendStart) return;

            float k = Mathf.Clamp01((rideTime - blendStart) / Mathf.Max(0.05f, blendLength));
            k = k * k * (3f - 2f * k);

            Vector3 clipPosition = fly.localPosition;
            Quaternion clipRotation = fly.localRotation;
            GetPerchPose(out Vector3 perchPosition, out Quaternion perchRotation);
            fly.localPosition = Vector3.Lerp(clipPosition, perchPosition, k);
            fly.localRotation = Quaternion.Slerp(clipRotation, perchRotation, k);
        }

        void ApplyPerch()
        {
            if (palm == null) return;
            GetPerchPose(out Vector3 position, out Quaternion rotation);
            fly.localPosition = position;
            fly.localRotation = rotation;
            simPosition = position;
            simRotation = rotation;
        }

        void GetPerchPose(out Vector3 localPosition, out Quaternion localRotation)
        {
            Vector3 world = palm.position + palm.up * 0.0125f;
            localPosition = fly.parent != null ? fly.parent.InverseTransformPoint(world) : world;

            Vector3 forward = palm.forward;
            if (hand != null) forward = hand.transform.InverseTransformDirection(forward);
            forward.y = 0f;
            float desired = forward.sqrMagnitude > 0.0001f
                ? Mathf.Atan2(forward.x, forward.z) * Mathf.Rad2Deg
                : fly.localRotation.eulerAngles.y;
            localRotation = Quaternion.Euler(0f, ModelYawFor(desired), 0f);
        }

        void ApplyDeath()
        {
            float k = Mathf.Clamp01((deathTime - 0.05f) / 0.35f);
            float eased = k * k * (3f - 2f * k);

            // Swatted off the brush (or simply toppling on the table): the body
            // falls towards the arena centre so it is not left hidden under the
            // tool, then stays there rolled onto its side.
            Vector2 deathFlat = new Vector2(deathPosition.x, deathPosition.z);
            Vector2 inward = arena != null ? arena.Center - deathFlat : new Vector2(0.03f, -0.03f);
            if (inward.sqrMagnitude < 0.000001f) inward = new Vector2(0.03f, -0.03f);
            inward.Normalize();
            Vector2 targetFlat = deathFlat + inward * 0.035f;
            if (arena != null)
            {
                targetFlat.x = Mathf.Clamp(targetFlat.x, arena.Min.x + 0.012f, arena.Max.x - 0.012f);
                targetFlat.y = Mathf.Clamp(targetFlat.y, arena.Min.y + 0.012f, arena.Max.y - 0.012f);
            }
            Vector3 target = new Vector3(targetFlat.x, FlyArena.SurfaceY + 0.002f, targetFlat.y);
            fly.localPosition = Vector3.Lerp(deathPosition, target, eased);
            fly.localRotation = Quaternion.Slerp(deathRotation, deathRotation * Quaternion.Euler(-8f, 0f, 90f), eased);
        }

        void BeginTakeoff()
        {
            if (palm == null) return;
            mode = Mode.TakeOff;
            modeTime = 0f;
            takeoffStart = simPosition;
            takeoffStartRotation = simRotation;

            var localRng = new FlyRng(seed ^ (uint)(simTime * 1000f));
            float angle = localRng.Range(0f, Mathf.PI * 2f);
            float radius = localRng.Range(0.02f, 0.07f);
            Vector2 point = arena.Center + new Vector2(Mathf.Cos(angle), Mathf.Sin(angle)) * radius;
            point.x = Mathf.Clamp(point.x, arena.Min.x, arena.Max.x);
            point.y = Mathf.Clamp(point.y, arena.Min.y, arena.Max.y);

            takeoffTarget = new Vector3(point.x, FlyArena.SurfaceY + BodyLift, point.y);
            Vector3 flat = takeoffTarget - takeoffStart;
            flat.y = 0f;
            float yaw = flat.sqrMagnitude > 0.0001f
                ? Mathf.Atan2(flat.x, flat.z) * Mathf.Rad2Deg
                : fly.localRotation.eulerAngles.y;
            takeoffHeading = yaw;
            takeoffTargetRotation = Quaternion.Euler(0f, ModelYawFor(yaw), 0f);
            takeoffDuration = Mathf.Clamp(Vector3.Distance(takeoffStart, takeoffTarget) / 0.25f + 0.35f, 0.6f, 1.3f);
            controller.Log("fly_takeoff", takeoffTarget.ToString("F4"));
        }

        // -------------------------------------------------------------- events

        void OnRescueStarted()
        {
            if (!initialized || dead) return;
            StartRide(RideKind.Rescue);
        }

        void OnCrawlStarted()
        {
            if (!initialized || dead) return;
            StartRide(RideKind.Crawl);
        }

        void StartRide(RideKind kind)
        {
            mode = Mode.Ride;
            modeTime = 0f;
            rideTime = 0f;
            rideKind = kind;
            rideEntryPosition = simPosition;
            rideEntryRotation = simRotation;
            locomotion.Stop();
            controller.Log(kind == RideKind.Rescue ? "fly_rescue" : "fly_crawl");
            if (animator != null) animator.Step(0f, FlyState.Walk, 0.2f, 0f);
        }

        public void OnSwatContact(Vector3 point)
        {
            if (!initialized || dead) return;

            Vector3 flyWorld = mode == Mode.Ride ? fly.position : FlyWorldPosition();
            float dx = flyWorld.x - point.x;
            float dz = flyWorld.z - point.z;
            float distance = Mathf.Sqrt(dx * dx + dz * dz);
            if (distance <= SwatRadius)
            {
                controller.Log("fly_swat_hit", "distance=" + distance.ToString("F3"));
                input.NotifySwat();
                EnterDead();
            }
            else
            {
                controller.Log("fly_swat_missed", "distance=" + distance.ToString("F3"));
                input.NotifySwat();
            }
        }

        // -------------------------------------------------------------- helpers

        void CalibrateYaw()
        {
            Vector3 euler = fly.localRotation.eulerAngles;
            fly.localRotation = Quaternion.Euler(0f, euler.y, 0f);
            yawBase = fly.localRotation.eulerAngles.y;

            if (head != null)
            {
                Vector3 headLocal = hand.transform.InverseTransformPoint(head.position);
                Vector3 delta = headLocal - fly.localPosition;
                delta.y = 0f;
                modelYawBase = delta.sqrMagnitude > 0.000001f
                    ? Mathf.Atan2(delta.x, delta.z) * Mathf.Rad2Deg
                    : yawBase;
            }
            else
            {
                modelYawBase = yawBase;
            }
        }

        float ModelYawFor(float desiredYaw)
        {
            return yawBase + (desiredYaw - modelYawBase);
        }

        Vector3 FlyWorldPosition()
        {
            if (fly == null) return Vector3.zero;
            return fly.parent != null ? fly.parent.TransformPoint(simPosition) : simPosition;
        }

        Transform[] FindFingertips()
        {
            if (hand.rechteHand == null) return new Transform[0];
            var found = new System.Collections.Generic.List<Transform>(5);
            AddIfFound(found, "Finger_1.3");
            AddIfFound(found, "Finger_2.3");
            AddIfFound(found, "Finger_3.3");
            AddIfFound(found, "Finger_4.3");
            AddIfFound(found, "Daumen_3");
            return found.ToArray();
        }

        void AddIfFound(System.Collections.Generic.List<Transform> list, string name)
        {
            Transform t = hand.rechteHand.Find(name);
            if (t != null) list.Add(t);
        }

        static Transform FindRig(Transform fly)
        {
            var skins = fly.GetComponentsInChildren<SkinnedMeshRenderer>(true);
            if (skins.Length == 0) return null;
            Transform candidate = skins[0].transform;
            while (candidate.parent != null && candidate.parent != fly)
                candidate = candidate.parent;
            return candidate;
        }

        static Transform FindDeep(Transform root, string exactName)
        {
            if (root == null) return null;
            foreach (Transform t in root.GetComponentsInChildren<Transform>(true))
                if (string.Equals(t.name, exactName, StringComparison.Ordinal)) return t;
            return null;
        }
    }
}
