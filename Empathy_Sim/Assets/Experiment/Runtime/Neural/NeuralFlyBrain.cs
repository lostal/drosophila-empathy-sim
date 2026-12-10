using System;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Threading;
using FlyStudy.Neural;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace FlyStudy.Behavior
{
    /// <summary>
    /// Runtime bridge between the LIF circuits and the fly behaviour layer.
    ///
    /// The feeding circuit is stepped at 1 kHz on a background thread; the
    /// groom/escape circuit is stepped by <see cref="StepCircuits"/> from the
    /// fixed simulation loop. Unity only reads the published rate snapshots, so
    /// the render thread never blocks on the simulation. Feeding comes from the
    /// feeding circuit (MN9); Grooming and Escape come from the second circuit
    /// (aDN1+aDN2 and GF) and stay at 0 when that asset is absent.
    /// </summary>
    [DefaultExecutionOrder(150)]
    public sealed class NeuralFlyBrain : MonoBehaviour, IFlyBrain
    {
        [Header("Circuit (Resources path, no extension)")]
        [SerializeField] string circuitResourcePath = "Neural/circuit_v1";
        [SerializeField] string manifestResourcePath = "Neural/circuit_manifest";

        [Header("Groom / escape circuit (Resources paths, no extension)")]
        [SerializeField] string groomEscapeResourcePath = GroomEscapeCircuit.DefaultResourcePath;
        [SerializeField] string groomEscapeManifestPath = GroomEscapeCircuit.DefaultManifestPath;

        [Header("Simulation")]
        [Tooltip("0 uses the manifest seed, then LifCircuit.DefaultSeed.")]
        [SerializeField] int randomSeed = 0;
        [SerializeField] bool logTelemetry = false;

        [Header("Readouts")]
        [Tooltip("Poisson rate applied to sugar_grn while food contact is active.")]
        [SerializeField] float sugarDriveHz = 150f;
        [SerializeField] float feedingNormalizeHz = 100f;

        [Header("Groom / escape drives")]
        [Tooltip("sad093 Poisson drive per dust level, in Hz.")]
        [SerializeField] float dustHzPerLevel = 20f;
        [Tooltip("Highest dust level the drive mapping accepts.")]
        [SerializeField] float maxDustLevel = 4f;
        [Tooltip("LC4/LPLC2 Poisson drive at full loom, in Hz.")]
        [SerializeField] float loomDriveHz = 100f;
        [Tooltip("Share of proximity that keeps driving LC4 when the hand rests still.")]
        [SerializeField, Range(0f, 1f)] float loomResidual = 0.05f;
        [Tooltip("How fast the loom response adapts to a static hand, in proximity units per second.")]
        [SerializeField] float loomAdaptationPerSecond = 0.35f;

        public event Action<NeuralTelemetry> Telemetry;

        CircuitAsset circuitAsset;
        CircuitManifest manifest;
        LifCircuit circuit;
        GroomEscapeCircuit groomEscape;

        Thread worker;
        volatile bool workerRunning;
        volatile bool workerFaulted;
        string workerError;

        int sugarIndex = -1;
        int mn9Index = -1;
        int sezIndex = -1;

        bool foodContact;
        bool swatted;
        float handProximity;
        float handAdaptedProximity;
        float loom01;
        float dustLevel;
        int touchCount;
        float lastTouchTime;
        bool initialized;

        float nextTelemetryTime;
        float[] telemetryRates;
        StringBuilder telemetryBuilder;
        string lastTelemetryLine;

        public bool Ready =>
            circuit != null && circuit.Ready && sugarIndex >= 0 && mn9Index >= 0 && sezIndex >= 0;

        public string SourceId =>
            manifest != null && manifest.IsSynthetic ? "lif-synthetic" : "lif-circuit";

        public INeuralCircuit Circuit => circuit;

        public GroomEscapeCircuit GroomEscape => groomEscape;

        public bool GroomEscapeReady => groomEscape != null && groomEscape.Ready;

        public bool IsSynthetic => manifest != null && manifest.IsSynthetic;

        public int SugarPopulationIndex => sugarIndex;

        public int FeedingPopulationIndex => mn9Index;

        public int SezPopulationIndex => sezIndex;

        public string LastTelemetryLine => lastTelemetryLine;

        public int TouchCount => touchCount;

        public float HandProximity => handProximity;

        public float Loom01 => loom01;

        public float DustLevel => dustLevel;

        public float LastTouchTime => lastTouchTime;

        public long Tick => circuit != null ? circuit.Tick : 0L;

        public double SimulatedSeconds => circuit != null ? circuit.SimulatedSeconds : 0.0;

        public float Feeding =>
            Ready ? Mathf.Clamp01(circuit.RateHz(mn9Index) / Mathf.Max(1f, feedingNormalizeHz)) : 0f;

        public float Grooming => GroomEscapeReady ? groomEscape.Grooming01 : 0f;

        public float Escape => GroomEscapeReady ? groomEscape.Escape01 : 0f;

        public float GroomingAdn1RateHz => GroomEscapeReady ? groomEscape.Adn1RateHz : 0f;

        public float GroomingAdn2RateHz => GroomEscapeReady ? groomEscape.Adn2RateHz : 0f;

        public float EscapeGfRateHz => GroomEscapeReady ? groomEscape.GfRateHz : 0f;

        public float DustSad093RateHz => GroomEscapeReady ? groomEscape.Sad093RateHz : 0f;

        public float LoomLc4RateHz => GroomEscapeReady ? groomEscape.Lc4Lplc2RateHz : 0f;

        public float SezRateHz => Ready ? circuit.RateHz(sezIndex) : 0f;

        // Arousal is still owned by the behaviour layer.
        public float Arousal => 0f;

        public bool Alive => !swatted;

        void Awake()
        {
            LoadFromResources();
        }

        void OnEnable()
        {
            if (initialized && Ready) StartWorker();
        }

        void Start()
        {
            if (!Ready)
            {
                Debug.LogError(
                    "NeuralFlyBrain: circuit is not ready. MainStudy must not run without a valid neural circuit.");
                return;
            }

            StartWorker();
        }

        void Update()
        {
            if (workerFaulted)
            {
                workerFaulted = false;
                Debug.LogError("NeuralFlyBrain: worker thread failed: " + workerError);
            }

            if (!Ready) return;

            float now = Time.unscaledTime;
            if (now < nextTelemetryTime) return;

            nextTelemetryTime = now + 0.1f;
            PublishTelemetry();
        }

        void OnDisable()
        {
            StopWorker();
        }

        void OnDestroy()
        {
            StopWorker();
        }

        void OnApplicationQuit()
        {
            StopWorker();
        }

        public bool InitializeFromResources()
        {
            StopWorker();
            bool ok = LoadFromResources();
            if (ok && isActiveAndEnabled) StartSimulation();
            return ok;
        }

        /// <summary>Starts the 1 kHz worker. Called automatically after Awake in play mode.</summary>
        public void StartSimulation()
        {
            StartWorker();
        }

        public void StopSimulation()
        {
            StopWorker();
        }

        bool LoadFromResources()
        {
            initialized = true;

            circuitAsset = CircuitAsset.Load(circuitResourcePath);
            if (circuitAsset == null)
            {
                circuit = null;
                return false;
            }

            manifest = CircuitManifest.Load(manifestResourcePath);
            if (manifest != null)
            {
                if (!manifest.Validate(circuitAsset, out string error))
                    Debug.LogWarning("NeuralFlyBrain: manifest does not match the binary: " + error);
            }

            string sugarName = manifest != null && manifest.drive != null &&
                               !string.IsNullOrEmpty(manifest.drive.population)
                ? manifest.drive.population
                : "sugar_grn";
            string feedingName = manifest != null && manifest.readouts != null &&
                                 manifest.readouts.feeding != null &&
                                 !string.IsNullOrEmpty(manifest.readouts.feeding.population)
                ? manifest.readouts.feeding.population
                : "mn9";
            string groomingName = manifest != null && manifest.readouts != null &&
                                  manifest.readouts.grooming != null &&
                                  !string.IsNullOrEmpty(manifest.readouts.grooming.population)
                ? manifest.readouts.grooming.population
                : "sez";

            sugarIndex = circuitAsset.PopulationIndex(sugarName);
            mn9Index = circuitAsset.PopulationIndex(feedingName);
            sezIndex = circuitAsset.PopulationIndex(groomingName);

            if (sugarIndex < 0) Debug.LogError($"NeuralFlyBrain: population '{sugarName}' is missing.");
            if (mn9Index < 0) Debug.LogError($"NeuralFlyBrain: population '{feedingName}' is missing.");
            if (sezIndex < 0) Debug.LogError($"NeuralFlyBrain: population '{groomingName}' is missing.");

            if (manifest != null && manifest.drive != null && manifest.drive.rateHz > 0f)
                sugarDriveHz = manifest.drive.rateHz;
            if (manifest != null && manifest.readouts != null &&
                manifest.readouts.feeding != null && manifest.readouts.feeding.normalizeHz > 0f)
                feedingNormalizeHz = manifest.readouts.feeding.normalizeHz;

            ulong seed = randomSeed != 0
                ? (ulong)(uint)randomSeed
                : manifest != null && manifest.seed != 0
                    ? (ulong)manifest.seed
                    : LifCircuit.DefaultSeed;

            circuit = new LifCircuit(circuitAsset, seed);
            telemetryRates = new float[circuit.PopulationCount];
            telemetryBuilder = new StringBuilder(256);
            lastTelemetryLine = null;
            nextTelemetryTime = 0f;

            groomEscape = GroomEscapeCircuit.LoadFromResources(groomEscapeResourcePath, groomEscapeManifestPath);
            handAdaptedProximity = 0f;
            loom01 = 0f;
            dustLevel = 0f;

            if (IsSynthetic)
            {
                Debug.LogWarning(
                    "NeuralFlyBrain: SYNTHETIC prototype circuit loaded. This is a test asset, not a biological export; do not use it for the main study.");
            }

            Debug.Log(
                $"NeuralFlyBrain: loaded {circuitResourcePath} (neurons={circuit.NeuronCount}, synapses={circuit.SynapseCount}, " +
                $"populations={circuit.PopulationCount}, synthetic={IsSynthetic}, data={manifest?.source}); " +
                $"drive={sugarName}@{sugarDriveHz.ToString("F1", CultureInfo.InvariantCulture)}Hz; " +
                $"feeding={feedingName}; sez={groomingName}; source={SourceId}; " +
                $"groomEscape={(groomEscape != null ? groomEscape.SourceId : "behavioural-fallback")}");

            return Ready;
        }

        public void SetFoodContact(bool contact)
        {
            foodContact = contact;
            ApplyFoodDrive();
        }

        public void SetHandProximity(float normalized01)
        {
            handProximity = Mathf.Clamp01(normalized01);
        }

        /// <summary>
        /// Dust level in accumulation steps (1 = one step). The drive mapping is
        /// <see cref="dustHzPerLevel"/> and is clamped to <see cref="maxDustLevel"/>.
        /// </summary>
        public void SetDust(float level)
        {
            dustLevel = float.IsNaN(level) || level < 0f ? 0f : Mathf.Min(level, maxDustLevel);
            ApplyGroomEscapeDrives();
        }

        /// <summary>
        /// Advances both circuits by the same fixed step. RealTimeFly owns the
        /// clock so the feeding and groom/escape circuits never drift apart.
        /// </summary>
        public void StepCircuits(float deltaSeconds)
        {
            // The component is disabled by RealTimeFly so the 1 kHz worker does
            // not double-step the circuit; the render thread owns the clock.
            if (circuit != null) circuit.Step(deltaSeconds);

            if (groomEscape == null || !groomEscape.Ready) return;

            ApplyGroomEscapeDrives();
            groomEscape.Step(deltaSeconds);
        }

        public void SetLoom(float value)
        {
            loom01 = Mathf.Clamp01(value);
        }

        void UpdateLoom(float dt)
        {
            if (!(dt > 0f)) return;

            // A hand that moves closer is a loom. A hand that merely rests
            // nearby adapts down to a small residual, which matches the
            // behavioural threat habituation in FlySenses.
            float motion = Mathf.Max(0f, handProximity - handAdaptedProximity);
            loom01 = Mathf.Clamp01(motion + loomResidual * handProximity);
            handAdaptedProximity = Mathf.MoveTowards(
                handAdaptedProximity, handProximity, loomAdaptationPerSecond * dt);
        }

        void ApplyGroomEscapeDrives()
        {
            if (groomEscape == null) return;
            groomEscape.SetDustDrive(dustLevel * dustHzPerLevel);
            groomEscape.SetLoomDrive(loom01 * loomDriveHz);
        }

        public void NotifyTouch()
        {
            touchCount++;
            lastTouchTime = Time.unscaledTime;
        }

        public void NotifySwat()
        {
            if (swatted) return;
            swatted = true;
            foodContact = false;
            ApplyFoodDrive();
        }

        public void ResetSimulation(ulong seed)
        {
            if (circuit == null) return;
            circuit.Reset(seed);
            if (groomEscape != null) groomEscape.Reset();
            handAdaptedProximity = 0f;
            loom01 = 0f;
            ApplyFoodDrive();
            ApplyGroomEscapeDrives();
        }

        public float PopulationRate(int populationIndex) =>
            circuit != null ? circuit.RateHz(populationIndex) : 0f;

        public uint PopulationSpikes(int populationIndex) =>
            circuit != null ? circuit.Spikes(populationIndex) : 0u;

        void ApplyFoodDrive()
        {
            if (circuit == null || sugarIndex < 0) return;
            circuit.SetDrive(sugarIndex, foodContact && !swatted ? sugarDriveHz : 0f);
        }

        void StartWorker()
        {
            if (!Ready || worker != null) return;

            workerRunning = true;
            workerFaulted = false;
            workerError = null;

            worker = new Thread(WorkerLoop)
            {
                IsBackground = true,
                Name = "NeuralFlyBrain-LIF"
            };
            worker.Start();
        }

        void StopWorker()
        {
            workerRunning = false;

            Thread current = worker;
            worker = null;

            if (current != null && current.IsAlive)
                current.Join(500);
        }

        void WorkerLoop()
        {
            try
            {
                Stopwatch clock = Stopwatch.StartNew();
                long ticksPerMillisecond = Stopwatch.Frequency / 1000L;
                long next = 0L;

                while (workerRunning)
                {
                    long now = clock.ElapsedTicks;

                    if (now < next)
                    {
                        long aheadMs = (next - now) * 1000L / Stopwatch.Frequency;
                        if (aheadMs > 1L) Thread.Sleep(1);
                        else Thread.Sleep(0);
                        continue;
                    }

                    int steps = 0;
                    while (now >= next && workerRunning && steps < 64)
                    {
                        circuit.Step(0.001f);
                        next += ticksPerMillisecond;
                        steps++;
                        now = clock.ElapsedTicks;
                    }

                    // If the process was stalled, do not replay minutes of simulation.
                    if (now - next > ticksPerMillisecond * 100L) next = now;
                }
            }
            catch (Exception exception)
            {
                workerError = exception.ToString();
                workerFaulted = true;
                workerRunning = false;
            }
        }

        void PublishTelemetry()
        {
            circuit.CopyRates(telemetryRates);

            double seconds = circuit.SimulatedSeconds;
            long tick = circuit.Tick;

            StringBuilder builder = telemetryBuilder;
            builder.Clear();
            builder.Append("t=");
            builder.Append(seconds.ToString("F2", CultureInfo.InvariantCulture));
            builder.Append("s");

            for (int p = 0; p < telemetryRates.Length; p++)
            {
                builder.Append("; ");
                builder.Append(circuit.PopulationName(p));
                builder.Append('=');
                builder.Append(telemetryRates[p].ToString("F1", CultureInfo.InvariantCulture));
            }

            lastTelemetryLine = builder.ToString();

            Telemetry?.Invoke(new NeuralTelemetry(telemetryRates, tick, seconds));

            if (logTelemetry)
                Debug.Log("NeuralFlyBrain telemetry: " + lastTelemetryLine);
        }
    }

    /// <summary>
    /// Rate snapshot for one telemetry interval. The backing array is reused by
    /// the next publish; read it during the callback, do not retain it.
    /// </summary>
    public readonly struct NeuralTelemetry
    {
        readonly float[] rates;

        public readonly long Tick;
        public readonly double SimulatedSeconds;

        public NeuralTelemetry(float[] rates, long tick, double simulatedSeconds)
        {
            this.rates = rates;
            Tick = tick;
            SimulatedSeconds = simulatedSeconds;
        }

        public int PopulationCount => rates != null ? rates.Length : 0;

        public float Rate(int populationIndex) =>
            rates != null && populationIndex >= 0 && populationIndex < rates.Length
                ? rates[populationIndex]
                : 0f;

        /// <summary>Reused buffer; valid only during the callback.</summary>
        public float[] Rates => rates;
    }
}
