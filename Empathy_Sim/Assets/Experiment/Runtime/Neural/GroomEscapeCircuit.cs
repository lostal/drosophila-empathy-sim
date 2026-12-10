using System;
using System.Globalization;
using UnityEngine;

namespace FlyStudy.Neural
{
    /// <summary>
    /// Second fly-circuit/v1 instance, next to the feeding circuit.
    ///
    ///   dust  -> sad093   -> aDN1 + aDN2   -> Grooming01
    ///   loom  -> lc4_lplc2 -> gf           -> Escape01
    ///
    /// The engine is the same <see cref="LifCircuit"/> at a fixed 1 ms step, so
    /// the numbers stay comparable with the feeding circuit and with the
    /// stimulation runs in neural/. Grooming01 is the mean per-neuron rate of
    /// aDN1 and aDN2 divided by the grooming normalization; Escape01 is the GF
    /// rate divided by the escape normalization. Both clamp to [0, 1].
    ///
    /// The circuit is optional: if the asset or one of the required
    /// populations is missing, <see cref="LoadFromResources(string, string)"/>
    /// returns null and NeuralFlyBrain keeps Grooming/Escape at 0, which leaves
    /// the behavioural fallback in charge.
    /// </summary>
    public sealed class GroomEscapeCircuit
    {
        public const string DefaultResourcePath = "Neural/circuit_groom_escape_v1";
        public const string DefaultManifestPath = "Neural/circuit_groom_escape_v1_manifest";
        public const string FallbackManifestPath = "Neural/circuit_groom_escape_manifest";

        /// <summary>Population order fixed by the groom/escape export contract.</summary>
        public static readonly string[] SchemaPopulationNames =
        {
            "sad093", "adn1", "adn2", "lc4_lplc2", "gf", "other"
        };

        public const float DefaultGroomingNormalizeHz = 60f;
        public const float DefaultEscapeNormalizeHz = 150f;
        public const ulong DefaultSeed = 20261210UL;

        /// <summary>
        /// Downstream integration of the two readouts. The 50 ms spike window
        /// alone is very noisy with one or two readout neurons (a single spike
        /// already reads as 20 Hz), so the behaviour layer consumes a smoothed
        /// value. The raw population rates stay available for logging.
        /// </summary>
        public const float DefaultReadoutSmoothingSeconds = 0.35f;

        readonly CircuitAsset asset;
        readonly CircuitManifest manifest;
        readonly LifCircuit circuit;

        readonly int sadIndex;
        readonly int adn1Index;
        readonly int adn2Index;
        readonly int lc4Index;
        readonly int gfIndex;

        float dustDriveHz;
        float loomDriveHz;
        float grooming01;
        float escape01;

        public GroomEscapeCircuit(CircuitAsset circuitAsset, CircuitManifest circuitManifest)
        {
            if (circuitAsset == null) throw new ArgumentNullException(nameof(circuitAsset));

            asset = circuitAsset;
            manifest = circuitManifest;

            sadIndex = asset.PopulationIndex("sad093");
            adn1Index = asset.PopulationIndex("adn1");
            adn2Index = asset.PopulationIndex("adn2");
            lc4Index = asset.PopulationIndex("lc4_lplc2");
            gfIndex = asset.PopulationIndex("gf");

            float groomingNormalize = DefaultGroomingNormalizeHz;
            float escapeNormalize = DefaultEscapeNormalizeHz;
            if (manifest != null && manifest.readouts != null)
            {
                if (manifest.readouts.grooming != null && manifest.readouts.grooming.normalizeHz > 0f)
                    groomingNormalize = manifest.readouts.grooming.normalizeHz;
                if (manifest.readouts.escape != null && manifest.readouts.escape.normalizeHz > 0f)
                    escapeNormalize = manifest.readouts.escape.normalizeHz;
            }

            GroomingNormalizeHz = Mathf.Max(1f, groomingNormalize);
            EscapeNormalizeHz = Mathf.Max(1f, escapeNormalize);

            ulong seed = manifest != null && manifest.seed != 0
                ? (ulong)manifest.seed
                : DefaultSeed;
            circuit = new LifCircuit(asset, seed);
        }

        public bool Ready =>
            circuit.Ready &&
            sadIndex >= 0 && adn1Index >= 0 && adn2Index >= 0 && lc4Index >= 0 && gfIndex >= 0;

        public bool IsSynthetic => manifest != null && manifest.IsSynthetic;

        public string SourceId => IsSynthetic ? "lif-groom-escape-synthetic" : "lif-groom-escape-circuit";

        public string Source => manifest != null ? manifest.source : null;

        public INeuralCircuit Circuit => circuit;

        public CircuitAsset Asset => asset;

        public int NeuronCount => asset.NeuronCount;

        public int SynapseCount => asset.SynapseCount;

        public int PopulationCount => asset.PopulationCount;

        public long Tick => circuit.Tick;

        public double SimulatedSeconds => circuit.SimulatedSeconds;

        public float GroomingNormalizeHz { get; }

        public float EscapeNormalizeHz { get; }

        public float ReadoutSmoothingSeconds { get; set; } = DefaultReadoutSmoothingSeconds;

        public float DustDriveHz => dustDriveHz;

        public float LoomDriveHz => loomDriveHz;

        public int Sad093Index => sadIndex;

        public int Adn1Index => adn1Index;

        public int Adn2Index => adn2Index;

        public int Lc4Lplc2Index => lc4Index;

        public int GfIndex => gfIndex;

        public float Sad093RateHz => circuit.RateHz(sadIndex);

        public float Adn1RateHz => circuit.RateHz(adn1Index);

        public float Adn2RateHz => circuit.RateHz(adn2Index);

        public float Lc4Lplc2RateHz => circuit.RateHz(lc4Index);

        public float GfRateHz => circuit.RateHz(gfIndex);

        /// <summary>Mean aDN1/aDN2 drive normalized to the grooming readout.</summary>
        public float Grooming01 => Mathf.Clamp01(grooming01);

        /// <summary>GF drive normalized to the escape readout.</summary>
        public float Escape01 => Mathf.Clamp01(escape01);

        void UpdateReadouts(float deltaSeconds)
        {
            if (!Ready || !(deltaSeconds > 0f)) return;

            float mean = 0.5f * (circuit.RateHz(adn1Index) + circuit.RateHz(adn2Index));
            float groomingTarget = mean / GroomingNormalizeHz;
            float escapeTarget = circuit.RateHz(gfIndex) / EscapeNormalizeHz;

            float alpha = ReadoutSmoothingSeconds > 0f
                ? 1f - Mathf.Exp(-deltaSeconds / ReadoutSmoothingSeconds)
                : 1f;
            grooming01 += (groomingTarget - grooming01) * alpha;
            escape01 += (escapeTarget - escape01) * alpha;
        }

        public void SetDustDrive(float rateHz)
        {
            dustDriveHz = SanitizeHz(rateHz);
            if (sadIndex >= 0) circuit.SetDrive(sadIndex, dustDriveHz);
        }

        public void SetLoomDrive(float rateHz)
        {
            loomDriveHz = SanitizeHz(rateHz);
            if (lc4Index >= 0) circuit.SetDrive(lc4Index, loomDriveHz);
        }

        public void Step(float deltaSeconds)
        {
            circuit.Step(deltaSeconds);
            UpdateReadouts(deltaSeconds);
        }

        public void Reset(ulong seed)
        {
            circuit.Reset(seed);
            grooming01 = 0f;
            escape01 = 0f;
            // LifCircuit.Reset clears the drives; restore the current sensory state.
            ApplyDrives();
        }

        public void Reset()
        {
            Reset(manifest != null && manifest.seed != 0 ? (ulong)manifest.seed : DefaultSeed);
        }

        void ApplyDrives()
        {
            if (sadIndex >= 0) circuit.SetDrive(sadIndex, dustDriveHz);
            if (lc4Index >= 0) circuit.SetDrive(lc4Index, loomDriveHz);
        }

        static float SanitizeHz(float rateHz)
        {
            if (float.IsNaN(rateHz) || rateHz < 0f) return 0f;
            return Mathf.Min(rateHz, 100_000f);
        }

        public static GroomEscapeCircuit LoadFromResources() =>
            LoadFromResources(DefaultResourcePath, DefaultManifestPath);

        public static GroomEscapeCircuit LoadFromResources(string resourcePath, string manifestPath)
        {
            if (string.IsNullOrEmpty(resourcePath)) return null;

            TextAsset binary = Resources.Load<TextAsset>(resourcePath);
            if (binary == null)
            {
                Debug.LogWarning(
                    $"GroomEscapeCircuit: no TextAsset at Resources/{resourcePath}.bytes; " +
                    "grooming and escape stay on the behavioural fallback.");
                return null;
            }

            CircuitManifest manifest = LoadManifest(manifestPath);

            CircuitAsset asset;
            try
            {
                byte[] bytes = binary.bytes;
                int populationCount = CircuitAsset.ReadPopulationCount(bytes);
                string[] names = ResolvePopulationNames(manifest, populationCount);
                asset = CircuitAsset.Parse(bytes, names);
            }
            catch (Exception exception)
            {
                Debug.LogError(
                    $"GroomEscapeCircuit: invalid circuit at Resources/{resourcePath}: {exception.Message}");
                return null;
            }

            if (manifest != null && !manifest.Validate(asset, out string error))
                Debug.LogWarning("GroomEscapeCircuit: manifest does not match the binary: " + error);

            var circuit = new GroomEscapeCircuit(asset, manifest);
            if (!circuit.Ready)
            {
                Debug.LogError(
                    $"GroomEscapeCircuit: {resourcePath} is missing one of sad093/adn1/adn2/lc4_lplc2/gf; " +
                    "grooming and escape stay on the behavioural fallback.");
                return null;
            }

            Debug.Log(
                $"GroomEscapeCircuit: loaded {resourcePath} (neurons={circuit.NeuronCount}, " +
                $"synapses={circuit.SynapseCount}, synthetic={circuit.IsSynthetic}, data={circuit.Source}); " +
                $"groom={circuit.GroomingNormalizeHz.ToString("F0", CultureInfo.InvariantCulture)}Hz; " +
                $"escape={circuit.EscapeNormalizeHz.ToString("F0", CultureInfo.InvariantCulture)}Hz; " +
                $"source={circuit.SourceId}");

            if (circuit.IsSynthetic)
            {
                Debug.LogWarning(
                    "GroomEscapeCircuit: SYNTHETIC stub circuit loaded. This is a wiring test, " +
                    "not a biological export; do not present it as one.");
            }

            return circuit;
        }

        static CircuitManifest LoadManifest(string manifestPath)
        {
            CircuitManifest manifest = CircuitManifest.LoadIfPresent(manifestPath);
            if (manifest != null) return manifest;
            if (string.Equals(manifestPath, FallbackManifestPath, StringComparison.Ordinal)) return null;
            return CircuitManifest.LoadIfPresent(FallbackManifestPath);
        }

        /// <summary>
        /// The binary is authoritative for counts and topology; the manifest
        /// (when present) supplies the population names in index order. Without
        /// a manifest the contract order is assumed.
        /// </summary>
        static string[] ResolvePopulationNames(CircuitManifest manifest, int populationCount)
        {
            var names = new string[populationCount];
            for (int i = 0; i < populationCount; i++)
            {
                names[i] = i < SchemaPopulationNames.Length
                    ? SchemaPopulationNames[i]
                    : "population_" + i.ToString(CultureInfo.InvariantCulture);
            }

            if (manifest == null || manifest.populations == null) return names;

            foreach (CircuitManifest.ManifestPopulation population in manifest.populations)
            {
                if (population == null || string.IsNullOrEmpty(population.name)) continue;
                if (population.index < 0 || population.index >= populationCount) continue;
                names[population.index] = population.name;
            }

            return names;
        }
    }
}
