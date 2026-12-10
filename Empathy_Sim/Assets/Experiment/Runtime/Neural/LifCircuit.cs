using System;

namespace FlyStudy.Neural
{
    /// <summary>
    /// Deterministic leaky integrate-and-fire circuit, fixed step 1 ms.
    ///
    /// Per neuron (model.py, Shiu et al. 2024):
    ///   dv/dt = (v0 - v + g) / tm
    ///   dg/dt = -g / tau
    ///   refractory: 2.2 ms, state frozen (v and g do not move)
    /// A spike sets v = vr, g = 0, and schedules g[post] += weight after 1.8 ms.
    /// Sugar GRNs are Poisson targets in model.py, so they have no refractory
    /// period and receive events as +68.75 mV directly into v.
    ///
    /// The simulation is pure C# and never touches the Unity API, so it can run
    /// on a worker thread. Public reads (RateHz, Spikes, CopyRates) take a short
    /// lock and read a consistent snapshot; the per-tick path allocates nothing.
    /// </summary>
    public sealed class LifCircuit : INeuralCircuit
    {
        public const float V0 = -52f;
        public const float VReset = -52f;
        public const float VThreshold = -45f;
        public const float MembraneTimeMs = 20f;
        public const float SynapticTimeMs = 5f;
        public const float SynapticDelayMs = 1.8f;
        public const float SynapticWeightMv = 0.275f;
        public const float SugarInputMv = 68.75f;
        public const float RefractoryTimeMs = 2.2f;

        /// <summary>1.8 ms quantized to the 1 ms step.</summary>
        public const int SynapticDelayTicks = 2;

        /// <summary>2.2 ms quantized to the 1 ms step.</summary>
        public const int RefractoryTicks = 2;

        public const int WindowMs = 50;
        public const int MaxStepsPerCall = 4096;
        public const ulong DefaultSeed = 20241209UL;

        const double TickSeconds = 0.001;
        const double MembraneDecay = 0.9512294245007140;   // exp(-1 / 20)
        const double SynapticDecay = 0.8187307530779818;   // exp(-1 / 5)
        const double FloatToUnit = 1.0 / 16777216.0;

        readonly object sync = new object();
        readonly CircuitAsset asset;

        readonly int[] neuronPopulation;
        readonly float[] driveHz;
        readonly double[] v;
        readonly double[] g;
        readonly int[] refractory;
        readonly int[] refractoryAfterSpike;
        readonly int[] tickCounts;
        readonly int[] window;
        readonly int[] windowSum;
        readonly float[] rates;
        readonly uint[] spikeTotals;
        readonly ulong[] rng;

        // Delay line: one bucket per due tick. Synapses share the model delay.
        readonly float[] delayed;

        int tick;
        int windowFilled;
        double accumulator;

        public LifCircuit(CircuitAsset circuit) : this(circuit, DefaultSeed) { }

        public LifCircuit(CircuitAsset circuit, ulong seed)
        {
            if (circuit == null) throw new ArgumentNullException(nameof(circuit));
            if (circuit.NeuronCount <= 0) throw new ArgumentException("circuit has no neurons", nameof(circuit));

            asset = circuit;

            int neuronCount = circuit.NeuronCount;
            int populationCount = circuit.PopulationCount;

            neuronPopulation = circuit.NeuronPopulation;
            driveHz = new float[populationCount];
            v = new double[neuronCount];
            g = new double[neuronCount];
            refractory = new int[neuronCount];
            refractoryAfterSpike = new int[neuronCount];
            tickCounts = new int[populationCount];
            window = new int[populationCount * WindowMs];
            windowSum = new int[populationCount];
            rates = new float[populationCount];
            spikeTotals = new uint[populationCount];
            rng = new ulong[neuronCount];
            delayed = new float[neuronCount * SynapticDelayTicks];

            for (int i = 0; i < neuronCount; i++)
            {
                string name = circuit.PopulationName(neuronPopulation[i]);
                // model.py poi(): every GRN population is a Poisson target (rfc = 0),
                // not only sugar_grn, so bitter/salt/water GRNs keep their nominal rate.
                bool isGrn = name != null && name.EndsWith("_grn", StringComparison.Ordinal);
                refractoryAfterSpike[i] = isGrn ? 0 : RefractoryTicks;
            }

            ResetInternal(seed);
        }

        public bool Ready => asset != null;

        public int NeuronCount => asset.NeuronCount;

        public int SynapseCount => asset.SynapseCount;

        public int PopulationCount => asset.PopulationCount;

        public long Tick
        {
            get { lock (sync) return tick; }
        }

        public double SimulatedSeconds
        {
            get { lock (sync) return tick * TickSeconds; }
        }

        public int PopulationIndex(string name) => asset.PopulationIndex(name);

        public string PopulationName(int populationIndex) => asset.PopulationName(populationIndex);

        public int PopulationNeuronCount(int populationIndex) =>
            asset.PopulationNeuronCount(populationIndex);

        public void SetDrive(int populationIndex, float rateHz)
        {
            if (populationIndex < 0 || populationIndex >= driveHz.Length) return;
            if (float.IsNaN(rateHz) || rateHz < 0f) rateHz = 0f;
            if (rateHz > 100_000f) rateHz = 100_000f;

            lock (sync) driveHz[populationIndex] = rateHz;
        }

        public float DriveHz(int populationIndex)
        {
            if (populationIndex < 0 || populationIndex >= driveHz.Length) return 0f;
            lock (sync) return driveHz[populationIndex];
        }

        public void Step(float deltaSeconds)
        {
            if (!(deltaSeconds > 0f)) return;

            lock (sync)
            {
                accumulator += deltaSeconds;

                int budget = MaxStepsPerCall;
                while (accumulator + 1e-9 >= TickSeconds && budget > 0)
                {
                    accumulator -= TickSeconds;
                    if (accumulator < 0.0) accumulator = 0.0;
                    TickOnce();
                    budget--;
                }

                // A long stall must not turn into an unbounded catch-up burst.
                if (budget == 0 && accumulator + 1e-9 >= TickSeconds) accumulator = 0.0;
            }
        }

        public float RateHz(int populationIndex)
        {
            if (populationIndex < 0 || populationIndex >= rates.Length) return 0f;
            lock (sync) return rates[populationIndex];
        }

        public uint Spikes(int populationIndex)
        {
            if (populationIndex < 0 || populationIndex >= spikeTotals.Length) return 0u;
            lock (sync) return spikeTotals[populationIndex];
        }

        public void CopyRates(float[] destination)
        {
            if (destination == null) return;
            lock (sync)
            {
                int count = Math.Min(destination.Length, rates.Length);
                Array.Copy(rates, destination, count);
            }
        }

        public void Reset(ulong seed)
        {
            lock (sync) ResetInternal(seed);
        }

        void ResetInternal(ulong seed)
        {
            for (int i = 0; i < v.Length; i++) v[i] = V0;
            Array.Clear(g, 0, g.Length);
            Array.Clear(refractory, 0, refractory.Length);
            Array.Clear(tickCounts, 0, tickCounts.Length);
            Array.Clear(window, 0, window.Length);
            Array.Clear(windowSum, 0, windowSum.Length);
            Array.Clear(rates, 0, rates.Length);
            Array.Clear(spikeTotals, 0, spikeTotals.Length);
            Array.Clear(driveHz, 0, driveHz.Length);
            Array.Clear(delayed, 0, delayed.Length);

            tick = 0;
            windowFilled = 0;
            accumulator = 0.0;

            for (int i = 0; i < rng.Length; i++)
            {
                ulong state = Mix(seed + (ulong)i * 0x9E3779B97F4A7C15UL);
                rng[i] = state != 0UL ? state : 0x9E3779B97F4A7C15UL;
            }
        }

        void TickOnce()
        {
            int current = tick++;

            // Uniform delay: a spike scheduled now lands in this same bucket
            // again after SynapticDelayTicks ticks, when the bucket is reused.
            int delayedOffset = (current % SynapticDelayTicks) * v.Length;
            for (int i = 0; i < v.Length; i++)
            {
                double incoming = delayed[delayedOffset + i];
                if (incoming != 0.0)
                {
                    g[i] += incoming;
                    delayed[delayedOffset + i] = 0f;
                }
            }

            for (int i = 0; i < v.Length; i++)
            {
                if (refractory[i] > 0)
                {
                    refractory[i]--;
                    continue;
                }

                g[i] *= SynapticDecay;

                double resting = V0 + g[i];
                double membrane = resting + (v[i] - resting) * MembraneDecay;

                int population = neuronPopulation[i];
                if (population >= 0)
                {
                    float rate = driveHz[population];
                    if (rate > 0f)
                    {
                        // Only driven populations draw from their stream. GRN
                        // neurons are never refractory, so their spike trains are
                        // unchanged; other driven neurons simply skip the draws
                        // they would have discarded during refractory ticks.
                        ulong x = rng[i];
                        x ^= x >> 12;
                        x ^= x << 25;
                        x ^= x >> 27;
                        rng[i] = x;
                        ulong random = x * 2685821657736338717UL;
                        double unit = (random >> 40) * FloatToUnit;

                        double probability = rate * TickSeconds;
                        if (probability > 1.0) probability = 1.0;
                        if (unit < probability) membrane += SugarInputMv;
                    }
                }

                if (membrane > VThreshold)
                {
                    membrane = VReset;
                    g[i] = 0.0;
                    refractory[i] = refractoryAfterSpike[i];

                    if (population >= 0)
                    {
                        tickCounts[population]++;
                        spikeTotals[population]++;
                    }

                    int start = asset.SynapseStart[i];
                    int end = asset.SynapseStart[i + 1];
                    for (int s = start; s < end; s++)
                        delayed[delayedOffset + asset.SynapsePost[s]] += asset.SynapseWeightMv[s];
                }

                v[i] = membrane;
            }

            int position = current % WindowMs;
            if (windowFilled < WindowMs) windowFilled = current + 1;

            for (int p = 0; p < rates.Length; p++)
            {
                int slot = p * WindowMs + position;
                int previous = window[slot];
                int currentCount = tickCounts[p];
                window[slot] = currentCount;
                windowSum[p] += currentCount - previous;

                // Mean rate per neuron in the population, averaged over the
                // last 50 ticks. This stays comparable when a population size changes.
                int populationSize = asset.PopulationSizes[p];
                double seconds = windowFilled * TickSeconds;
                rates[p] = populationSize > 0 && seconds > 0.0
                    ? (float)(windowSum[p] / (populationSize * seconds))
                    : 0f;

                tickCounts[p] = 0;
            }
        }

        static ulong Mix(ulong value)
        {
            value += 0x9E3779B97F4A7C15UL;
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
            return value ^ (value >> 31);
        }
    }
}
