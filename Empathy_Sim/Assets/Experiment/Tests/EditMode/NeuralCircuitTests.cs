using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using FlyStudy.Behavior;
using FlyStudy.Neural;
using NUnit.Framework;
using UnityEngine;

namespace FlyStudy.Tests
{
    public sealed class NeuralCircuitTests
    {
        [Test]
        public void SyntheticChain_AB_C_Fires()
        {
            // A (30 neurons) is Poisson-driven, projects to B (300), B projects to C (1).
            const int a = 30;
            const int b = 300;
            const int n = a + b + 1;
            const int c = n - 1;

            var edges = new List<Edge>(a * b + b);
            for (int pre = 0; pre < a; pre++)
                for (int post = a; post < a + b; post++)
                    edges.Add(new Edge(pre, post));

            for (int pre = a; pre < a + b; pre++)
                edges.Add(new Edge(pre, c));

            var population = new int[n];
            for (int i = 0; i < a; i++) population[i] = 0;
            for (int i = a; i < a + b; i++) population[i] = 1;
            population[c] = 2;

            CircuitAsset asset = BuildAndParse(
                n,
                new[] { "A", "B", "C" },
                population,
                edges);

            int indexA = asset.PopulationIndex("A");
            int indexB = asset.PopulationIndex("B");
            int indexC = asset.PopulationIndex("C");
            Assert.GreaterOrEqual(indexA, 0);
            Assert.GreaterOrEqual(indexB, 0);
            Assert.GreaterOrEqual(indexC, 0);

            var circuit = new LifCircuit(asset, 12345);
            circuit.SetDrive(indexA, 400f);
            for (int i = 0; i < 2500; i++) circuit.Step(0.001f);

            Assert.Greater(circuit.Spikes(indexA), 0u, "A did not fire");
            Assert.Greater(circuit.Spikes(indexB), 0u, "B did not fire");
            Assert.Greater(circuit.Spikes(indexC), 0u, "C did not fire");
            Assert.Greater(circuit.RateHz(indexC), 0f, "C has no rate");
        }

        [Test]
        public void SameSeed_SameSpikeCounts()
        {
            const int n = 20;
            var edges = new List<Edge>();
            for (int pre = 0; pre < 10; pre++)
                for (int post = 10; post < 20; post++)
                    edges.Add(new Edge(pre, post));

            var population = new int[n];
            for (int i = 10; i < n; i++) population[i] = 1;

            CircuitAsset asset = BuildAndParse(
                n,
                new[] { "in", "out" },
                population,
                edges);

            int input = asset.PopulationIndex("in");
            var first = new LifCircuit(asset, 987654321UL);
            var second = new LifCircuit(asset, 987654321UL);

            first.SetDrive(input, 250f);
            second.SetDrive(input, 250f);

            for (int i = 0; i < 2000; i++)
            {
                first.Step(0.001f);
                second.Step(0.001f);
            }

            for (int p = 0; p < asset.PopulationCount; p++)
            {
                Assert.AreEqual(first.Spikes(p), second.Spikes(p), "spike count differs for " + asset.PopulationName(p));
                Assert.AreEqual(first.RateHz(p), second.RateHz(p), "rate differs for " + asset.PopulationName(p));
            }

            Assert.Greater(first.Spikes(input), 0u, "input population never fired");
        }

        [Test]
        public void TasteCircuitAsset_HasSevenPopulationsWithRequiredNames()
        {
            TextAsset binary = Resources.Load<TextAsset>("Neural/circuit_taste_v1");
            Assert.IsNotNull(binary, "Neural/circuit_taste_v1.bytes is missing from Resources.");

            CircuitManifest manifest = CircuitManifest.Load("Neural/circuit_taste_v1_manifest");
            Assert.IsNotNull(manifest, "Neural/circuit_taste_v1_manifest.json is missing from Resources.");

            CircuitAsset asset = ParseWithManifestNames(binary.bytes, manifest);

            Assert.AreEqual(7, asset.PopulationCount, "circuit_taste_v1 must have 7 populations");
            Assert.AreEqual(4544, asset.NeuronCount, "circuit_taste_v1 neuron count changed");
            Assert.AreEqual(manifest.neuron_count, asset.NeuronCount);
            Assert.AreEqual(manifest.synapse_count, asset.SynapseCount);
            Assert.IsTrue(manifest.Validate(asset, out string error), error);

            string[] required = { "sugar_grn", "bitter_grn", "water_grn", "salt_grn", "mn9", "sez", "other" };
            foreach (string name in required)
            {
                int index = asset.PopulationIndex(name);
                Assert.GreaterOrEqual(index, 0, name + " missing");
                Assert.That(index, Is.LessThan(asset.PopulationCount));
                Assert.Greater(asset.PopulationSizes[index], 0, name + " has no neurons");
                Assert.AreEqual(name, asset.PopulationName(index));
            }

            Assert.AreEqual(1, asset.PopulationSizes[asset.PopulationIndex("mn9")], "MN9 is a single neuron");
        }

        [Test]
        public void RealCircuitAsset_LoadsAndRuns_IfPresent()
        {
            TextAsset binary = Resources.Load<TextAsset>("Neural/circuit_taste_v1");
            Assert.IsNotNull(binary, "Neural/circuit_taste_v1.bytes is missing from Resources.");

            CircuitManifest manifest = CircuitManifest.Load("Neural/circuit_taste_v1_manifest");
            Assert.IsNotNull(manifest, "Neural/circuit_taste_v1_manifest.json is missing from Resources.");

            CircuitAsset asset = ParseWithManifestNames(binary.bytes, manifest);
            Assert.Greater(asset.NeuronCount, 0);
            Assert.Greater(asset.SynapseCount, 0);
            Assert.AreEqual(7, asset.PopulationCount);

            int sugar = asset.PopulationIndex("sugar_grn");
            int mn9 = asset.PopulationIndex("mn9");
            int sez = asset.PopulationIndex("sez");
            int other = asset.PopulationIndex("other");
            Assert.GreaterOrEqual(sugar, 0, "sugar_grn missing");
            Assert.GreaterOrEqual(mn9, 0, "mn9 missing");
            Assert.GreaterOrEqual(sez, 0, "sez missing");
            Assert.GreaterOrEqual(other, 0, "other missing");

            Assert.IsTrue(manifest.Validate(asset, out string error), error);

            var circuit = new LifCircuit(asset, 424242UL);
            circuit.SetDrive(sugar, 150f);
            for (int i = 0; i < 10_000; i++) circuit.Step(0.001f);

            float mn9MeanHz = circuit.Spikes(mn9) / 10f;
            TestContext.WriteLine(
                $"real circuit 10 s: sugar_grn={circuit.Spikes(sugar) / 10f:F1} Hz, " +
                $"mn9={mn9MeanHz:F1} Hz ({circuit.Spikes(mn9)} spikes), " +
                $"sez={circuit.Spikes(sez) / 10f:F1} Hz (mean per neuron: {circuit.Spikes(sez) / (10f * asset.PopulationSizes[sez]):F1}), " +
                $"other={circuit.Spikes(other) / 10f:F1} Hz");

            Assert.Greater(circuit.Spikes(sugar), 0u, "sugar_grn did not respond to the drive");
            Assert.Greater(circuit.Spikes(mn9), 0u, "mn9 did not fire");
            Assert.Greater(circuit.Spikes(sez), 0u, "sez did not fire");
            Assert.That(mn9MeanHz, Is.InRange(5f, 300f), "mn9 rate is outside the expected range");
            Assert.Greater(circuit.RateHz(mn9), 1f, "mn9 is effectively silent");
        }

        static CircuitAsset ParseWithManifestNames(byte[] bytes, CircuitManifest manifest)
        {
            int populationCount = CircuitAsset.ReadPopulationCount(bytes);
            var names = new string[populationCount];
            for (int i = 0; i < populationCount; i++)
                names[i] = "population_" + i;

            if (manifest != null && manifest.populations != null)
            {
                foreach (CircuitManifest.ManifestPopulation population in manifest.populations)
                {
                    if (population == null || string.IsNullOrEmpty(population.name)) continue;
                    if (population.index < 0 || population.index >= populationCount) continue;
                    names[population.index] = population.name;
                }
            }

            return CircuitAsset.Parse(bytes, names);
        }

        [Test]
        public void BrainBootsWorker_AndFoodContactRaisesFeeding()
        {
            var gameObject = new GameObject("NeuralBrainTest");
            try
            {
                var brain = gameObject.AddComponent<NeuralFlyBrain>();

                // EditMode does not run Awake/OnEnable, so initialize explicitly.
                Assert.IsTrue(brain.InitializeFromResources(), "NeuralFlyBrain did not load the circuit from Resources");
                brain.StartSimulation();
                Assert.IsTrue(brain.Ready);
                Assert.IsFalse(brain.IsSynthetic);
                Assert.AreEqual("lif-circuit", brain.SourceId);

                brain.SetFoodContact(true);
                Thread.Sleep(1200);

                Assert.Greater(brain.Feeding, 0.05f, "mn9 never produced a feeding rate");
                Assert.Greater(brain.PopulationSpikes(brain.FeedingPopulationIndex), 0u);
                Assert.IsTrue(brain.Alive);

                brain.NotifySwat();
                Assert.IsFalse(brain.Alive);
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(gameObject);
            }
        }

        static CircuitAsset BuildAndParse(
            int neuronCount,
            string[] names,
            int[] neuronPopulation,
            List<Edge> edges)
        {
            using var stream = new MemoryStream();
            using var writer = new BinaryWriter(stream);

            writer.Write(CircuitAsset.Magic);
            writer.Write((uint)CircuitAsset.FormatVersion);
            writer.Write((uint)neuronCount);
            writer.Write((uint)edges.Count);
            writer.Write((uint)names.Length);
            writer.Write(0u); // reserved

            for (int i = 0; i < neuronCount; i++)
                writer.Write((ulong)(i + 1));

            for (int i = 0; i < neuronCount; i++)
                writer.Write((ushort)neuronPopulation[i]);

            foreach (Edge edge in edges)
                writer.Write((uint)edge.Pre);

            foreach (Edge edge in edges)
                writer.Write((uint)edge.Post);

            foreach (Edge edge in edges)
                writer.Write(LifCircuit.SynapticWeightMv);

            writer.Flush();
            return CircuitAsset.Parse(stream.ToArray(), names);
        }

        readonly struct Edge
        {
            public readonly int Pre;
            public readonly int Post;

            public Edge(int pre, int post)
            {
                Pre = pre;
                Post = post;
            }
        }
    }
}
