using System;
namespace FlyStudy.Neural
{
    public interface INeuralCircuit
    {
        bool Ready { get; }
        int NeuronCount { get; }
        int SynapseCount { get; }
        int PopulationIndex(string name);
        void SetDrive(int populationIndex, float rateHz);
        void Step(float deltaSeconds);
        float RateHz(int populationIndex);
        uint Spikes(int populationIndex);
        void Reset(ulong seed);
    }
}
