using System;
using System.Text;
using UnityEngine;

namespace FlyStudy.Neural
{
    /// <summary>
    /// Read-only view over one fly-circuit/v1 export.
    ///
    /// Binary layout (little-endian), produced by neural/extract_circuit.py:
    ///   header (24 bytes)
    ///     char[4]  magic          "FLYC"
    ///     uint32   version        1
    ///     uint32   neuronCount
    ///     uint32   synapseCount
    ///     uint32   populationCount
    ///     uint32   reserved       0
    ///   neuron ids        uint64[neuronCount]  FlyWire ids (not used by the LIF)
    ///   populations       uint16[neuronCount]  population index per neuron
    ///   pre               uint32[synapseCount]
    ///   post              uint32[synapseCount]
    ///   weightMv          float32[synapseCount] signed (inhibitory is negative)
    ///
    /// Population names for the taste circuit are fixed by the schema:
    ///   0 sugar_grn, 1 bitter_grn, 2 water_grn, 3 salt_grn, 4 mn9, 5 sez, 6 other.
    /// A different population count gets generic names unless the caller passes
    /// an explicit name table (used by the synthetic chain tests).
    ///
    /// There is no per-synapse delay in the file; the model's 1.8 ms delay is a
    /// constant in LifCircuit. Parsing happens once at load time; the parser
    /// builds a CSR table so the per-tick path never allocates.
    /// </summary>
    public sealed class CircuitAsset
    {
        public const uint Magic = 0x43594C46u; // "FLYC" little-endian
        public const ushort FormatVersion = 1;
        public const int HeaderSize = 24;
        public const int NeuronIdSize = 8;
        public const int PopulationIndexSize = 2;
        public const int SynapseSize = 12;

        static readonly string[] SchemaPopulationNames =
        {
            "sugar_grn", "bitter_grn", "water_grn", "salt_grn", "mn9", "sez", "other"
        };

        public readonly int NeuronCount;
        public readonly int SynapseCount;
        public readonly int PopulationCount;
        public readonly uint Reserved;

        public readonly string[] PopulationNames;
        public readonly int[] PopulationSizes;
        public readonly int[] NeuronPopulation;

        /// <summary>CSR offsets: outgoing synapses of neuron i are [SynapseStart[i], SynapseStart[i + 1]).</summary>
        public readonly int[] SynapseStart;
        public readonly int[] SynapsePost;
        public readonly float[] SynapseWeightMv;

        CircuitAsset(
            int neuronCount,
            int synapseCount,
            uint reserved,
            string[] names,
            int[] sizes,
            int[] neuronPopulation,
            int[] synapseStart,
            int[] synapsePost,
            float[] synapseWeight)
        {
            NeuronCount = neuronCount;
            SynapseCount = synapseCount;
            PopulationCount = names.Length;
            Reserved = reserved;
            PopulationNames = names;
            PopulationSizes = sizes;
            NeuronPopulation = neuronPopulation;
            SynapseStart = synapseStart;
            SynapsePost = synapsePost;
            SynapseWeightMv = synapseWeight;
        }

        public int PopulationIndex(string name)
        {
            if (string.IsNullOrEmpty(name)) return -1;
            for (int i = 0; i < PopulationNames.Length; i++)
                if (string.Equals(PopulationNames[i], name, StringComparison.Ordinal)) return i;
            return -1;
        }

        public string PopulationName(int index) =>
            index >= 0 && index < PopulationCount ? PopulationNames[index] : null;

        public int PopulationNeuronCount(int index) =>
            index >= 0 && index < PopulationCount ? PopulationSizes[index] : 0;

        public static CircuitAsset Load(string resourcePath)
        {
            if (string.IsNullOrEmpty(resourcePath)) return null;

            TextAsset asset = Resources.Load<TextAsset>(resourcePath);
            if (asset == null)
            {
                Debug.LogError($"CircuitAsset: no TextAsset at Resources/{resourcePath}.bytes");
                return null;
            }

            try
            {
                return Parse(asset.bytes);
            }
            catch (Exception exception)
            {
                Debug.LogError($"CircuitAsset: invalid circuit at Resources/{resourcePath}: {exception.Message}");
                return null;
            }
        }

        /// <summary>
        /// Population count from the header, validated but without parsing the
        /// arrays. Callers use it to supply an explicit population name table
        /// before calling <see cref="Parse(byte[], string[])"/>.
        /// </summary>
        public static int ReadPopulationCount(byte[] bytes)
        {
            if (bytes == null) throw new ArgumentNullException(nameof(bytes));
            if (bytes.Length < HeaderSize)
                throw new FormatException($"circuit is too short ({bytes.Length} bytes)");
            if (ReadU32(bytes, 0) != Magic)
                throw new FormatException("bad magic (expected FLYC)");
            if (ReadU32(bytes, 4) != FormatVersion)
                throw new FormatException($"unsupported format version {ReadU32(bytes, 4)}");

            int populationCount = checked((int)ReadU32(bytes, 16));
            if (populationCount <= 0 || populationCount > 1_000_000)
                throw new FormatException($"invalid population count {populationCount}");
            return populationCount;
        }

        public static CircuitAsset Parse(byte[] bytes)
        {
            return Parse(bytes, null);
        }

        public static CircuitAsset Parse(byte[] bytes, string[] populationNames)
        {
            if (bytes == null) throw new ArgumentNullException(nameof(bytes));
            if (bytes.Length < HeaderSize)
                throw new FormatException($"circuit is too short ({bytes.Length} bytes)");

            if (ReadU32(bytes, 0) != Magic)
                throw new FormatException("bad magic (expected FLYC)");

            uint version = ReadU32(bytes, 4);
            if (version != FormatVersion)
                throw new FormatException($"unsupported format version {version}");

            int neuronCount = checked((int)ReadU32(bytes, 8));
            int synapseCount = checked((int)ReadU32(bytes, 12));
            int populationCount = checked((int)ReadU32(bytes, 16));
            uint reserved = ReadU32(bytes, 20);

            if (neuronCount <= 0 || neuronCount > 10_000_000)
                throw new FormatException($"invalid neuron count {neuronCount}");
            if (synapseCount < 0 || synapseCount > 100_000_000)
                throw new FormatException($"invalid synapse count {synapseCount}");
            if (populationCount <= 0 || populationCount > neuronCount)
                throw new FormatException($"invalid population count {populationCount}");
            if (reserved != 0)
                throw new FormatException($"reserved header word must be 0, found {reserved}");

            long expectedLength = HeaderSize
                                  + (long)neuronCount * NeuronIdSize
                                  + (long)neuronCount * PopulationIndexSize
                                  + (long)synapseCount * SynapseSize;
            if (expectedLength != bytes.Length)
                throw new FormatException(
                    $"file size mismatch: expected {expectedLength} bytes, found {bytes.Length}");

            int offset = HeaderSize;

            for (int i = 0; i < neuronCount; i++)
            {
                ulong id = ReadU64(bytes, offset);
                offset += NeuronIdSize;
                if (id == 0UL) throw new FormatException($"neuron {i} has a zero FlyWire id");
            }

            var neuronPopulation = new int[neuronCount];
            var sizes = new int[populationCount];
            for (int i = 0; i < neuronCount; i++)
            {
                int population = ReadU16(bytes, offset);
                offset += PopulationIndexSize;
                if (population < 0 || population >= populationCount)
                    throw new FormatException($"neuron {i} has population {population} outside 0..{populationCount - 1}");
                neuronPopulation[i] = population;
                sizes[population]++;
            }

            string[] names = populationNames ?? DefaultNames(populationCount);
            if (names.Length != populationCount)
                throw new FormatException($"expected {populationCount} population names, got {names.Length}");
            for (int i = 0; i < names.Length; i++)
            {
                if (string.IsNullOrWhiteSpace(names[i]))
                    throw new FormatException($"population {i} has an empty name");
                for (int j = 0; j < i; j++)
                    if (string.Equals(names[j], names[i], StringComparison.Ordinal))
                        throw new FormatException($"duplicate population name '{names[i]}'");
            }

            var pre = new int[synapseCount];
            var post = new int[synapseCount];
            var weight = new float[synapseCount];

            // The file stores three parallel arrays, not interleaved triples.
            for (int i = 0; i < synapseCount; i++)
            {
                pre[i] = checked((int)ReadU32(bytes, offset));
                offset += 4;
            }

            for (int i = 0; i < synapseCount; i++)
            {
                post[i] = checked((int)ReadU32(bytes, offset));
                offset += 4;
            }

            for (int i = 0; i < synapseCount; i++)
            {
                weight[i] = ReadF32(bytes, offset);
                offset += 4;
            }

            for (int i = 0; i < synapseCount; i++)
            {
                if (pre[i] < 0 || pre[i] >= neuronCount || post[i] < 0 || post[i] >= neuronCount)
                    throw new FormatException($"synapse {i} references a neuron outside 0..{neuronCount - 1}");
                if (float.IsNaN(weight[i]) || float.IsInfinity(weight[i]))
                    throw new FormatException($"synapse {i} has an invalid weight");
            }

            // Build CSR indexes from the flat edge list.
            var counts = new int[neuronCount];
            for (int i = 0; i < synapseCount; i++) counts[pre[i]]++;

            var start = new int[neuronCount + 1];
            for (int i = 0; i < neuronCount; i++) start[i + 1] = start[i] + counts[i];

            var cursor = new int[neuronCount];
            Array.Copy(start, cursor, neuronCount);

            var csrPost = new int[synapseCount];
            var csrWeight = new float[synapseCount];

            for (int i = 0; i < synapseCount; i++)
            {
                int slot = cursor[pre[i]]++;
                csrPost[slot] = post[i];
                csrWeight[slot] = weight[i];
            }

            return new CircuitAsset(
                neuronCount, synapseCount, reserved,
                names, sizes, neuronPopulation,
                start, csrPost, csrWeight);
        }

        static string[] DefaultNames(int populationCount)
        {
            var names = new string[populationCount];
            bool useSchema = populationCount == SchemaPopulationNames.Length;
            for (int i = 0; i < names.Length; i++)
                names[i] = useSchema ? SchemaPopulationNames[i] : "population_" + i;
            return names;
        }

        static ushort ReadU16(byte[] bytes, int offset) =>
            (ushort)(bytes[offset] | (bytes[offset + 1] << 8));

        static uint ReadU32(byte[] bytes, int offset) =>
            (uint)(bytes[offset] |
                   (bytes[offset + 1] << 8) |
                   (bytes[offset + 2] << 16) |
                   (bytes[offset + 3] << 24));

        static ulong ReadU64(byte[] bytes, int offset) =>
            (ulong)ReadU32(bytes, offset) | ((ulong)ReadU32(bytes, offset + 4) << 32);

        static float ReadF32(byte[] bytes, int offset) =>
            BitConverter.Int32BitsToSingle((int)ReadU32(bytes, offset));
    }

    /// <summary>
    /// Side-car description of a fly-circuit/v1 export. The binary stays
    /// authoritative for topology and counts; the manifest names the source and
    /// populations and records the validation run.
    /// </summary>
    [Serializable]
    public sealed class CircuitManifest
    {
        public string schema;
        public string source;
        public string generated_at;
        public int neuron_count;
        public int synapse_count;
        public ManifestExtraction extraction;
        public ManifestPopulation[] populations;
        public ManifestValidation validation;

        // Extra fields used by the synthetic test asset; harmless in real exports.
        public bool synthetic;
        public string note;
        public long seed;
        public ManifestDrive drive;
        public ManifestReadouts readouts;

        [Serializable]
        public sealed class ManifestExtraction
        {
            public string[] seeds;
            public string rule;
            public int hops;
        }

        [Serializable]
        public sealed class ManifestPopulation
        {
            public int index;
            public string name;
            public int count;
            public string role;
        }

        [Serializable]
        public sealed class ManifestValidation
        {
            public float mn9_mean_rate_hz;
            public float mn9_rate_corr;
            public float duration_s;
            public float drive_hz;
        }

        [Serializable]
        public sealed class ManifestDrive
        {
            public string population;
            public float rateHz;
        }

        [Serializable]
        public sealed class ManifestReadouts
        {
            public ManifestReadout feeding;
            public ManifestReadout grooming;
            public ManifestReadout escape;
        }

        [Serializable]
        public sealed class ManifestReadout
        {
            public string population;
            public float normalizeHz;
        }

        public bool IsSynthetic =>
            synthetic ||
            (!string.IsNullOrEmpty(source) &&
             source.IndexOf("synthetic", StringComparison.OrdinalIgnoreCase) >= 0);

        public static CircuitManifest Load(string resourcePath) => LoadInternal(resourcePath, true);

        /// <summary>Like <see cref="Load"/> but stays silent when the file is absent.</summary>
        public static CircuitManifest LoadIfPresent(string resourcePath) => LoadInternal(resourcePath, false);

        static CircuitManifest LoadInternal(string resourcePath, bool warnWhenMissing)
        {
            if (string.IsNullOrEmpty(resourcePath)) return null;

            TextAsset asset = Resources.Load<TextAsset>(resourcePath);
            if (asset == null)
            {
                if (warnWhenMissing)
                    Debug.LogWarning($"CircuitManifest: no TextAsset at Resources/{resourcePath}.json");
                return null;
            }

            try
            {
                return JsonUtility.FromJson<CircuitManifest>(asset.text);
            }
            catch (Exception exception)
            {
                Debug.LogError($"CircuitManifest: invalid JSON at Resources/{resourcePath}: {exception.Message}");
                return null;
            }
        }

        public bool Validate(CircuitAsset circuit, out string error)
        {
            if (circuit == null)
            {
                error = "no circuit";
                return false;
            }

            if (!string.IsNullOrEmpty(schema) && schema != "fly-circuit/v1")
            {
                error = $"manifest schema '{schema}' is not fly-circuit/v1";
                return false;
            }

            if (neuron_count != 0 && neuron_count != circuit.NeuronCount)
            {
                error = $"manifest has {neuron_count} neurons, binary has {circuit.NeuronCount}";
                return false;
            }

            if (synapse_count != 0 && synapse_count != circuit.SynapseCount)
            {
                error = $"manifest has {synapse_count} synapses, binary has {circuit.SynapseCount}";
                return false;
            }

            if (populations != null)
            {
                for (int i = 0; i < populations.Length; i++)
                {
                    ManifestPopulation population = populations[i];
                    if (population == null || string.IsNullOrEmpty(population.name)) continue;

                    int index = circuit.PopulationIndex(population.name);
                    if (index < 0) index = population.index;
                    if (index < 0 || index >= circuit.PopulationCount)
                    {
                        error = $"manifest population '{population.name}' does not exist in the binary";
                        return false;
                    }

                    string binaryName = circuit.PopulationName(index);
                    if (!string.Equals(binaryName, population.name, StringComparison.Ordinal))
                    {
                        error = $"manifest population '{population.name}' maps to binary population '{binaryName}'";
                        return false;
                    }

                    if (population.count > 0 && population.count != circuit.PopulationSizes[index])
                    {
                        error = $"manifest population '{population.name}' has {population.count} neurons, binary has {circuit.PopulationSizes[index]}";
                        return false;
                    }
                }
            }

            if (drive != null && !string.IsNullOrEmpty(drive.population) &&
                circuit.PopulationIndex(drive.population) < 0)
            {
                error = $"drive population '{drive.population}' is missing from the binary";
                return false;
            }

            error = null;
            return true;
        }
    }
}
