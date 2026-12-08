using Fruchtfliege.Handaktionen;
using Fruchtfliege.Nahaufnahme;
using UnityEngine;

namespace FlyStudy
{
    [DefaultExecutionOrder(100)]
    public sealed class PlaceholderFlyBehavior : MonoBehaviour, IFlyBehaviorSource
    {
        PilotController controller;
        HandaktionenSteuerung hand;
        FliegenAnimationenV3 animations;
        Transform fly;
        Vector3 basePosition;
        float time;
        bool paused;

        public string SourceId => "placeholder";

        public void Initialize(PilotController pilotController, HandaktionenSteuerung handController, FliegenAnimationenV3 animationController, ExperimentConfig config)
        {
            controller = pilotController;
            hand = handController;
            animations = animationController;

            if (hand == null) return;
            hand.demoFlug = false;
            fly = hand.fliege;
            if (fly == null) return;

            fly.localPosition = new Vector3(0.12f, 0.03f, -0.12f);
            fly.localRotation = Quaternion.Euler(0f, -10f, 0f);
            basePosition = fly.localPosition;
        }

        public void SetPaused(bool value)
        {
            paused = value;
        }

        void Update()
        {
            if (animations != null) animations.overrideMode = -1;

            if (paused || hand == null || fly == null || !fly.gameObject.activeSelf || hand.AktionAktiv)
                return;

            time += Time.deltaTime;
            fly.localPosition = basePosition + new Vector3(
                0.025f * Mathf.Sin(time * 0.7f),
                0f,
                0.018f * Mathf.Sin(time * 0.9f + 0.5f));
            fly.localRotation = Quaternion.Euler(0f, -10f + 18f * Mathf.Sin(time * 0.5f), 0f);

            if (animations != null) animations.overrideMode = 2; // idle/grooming on the table
        }
    }
}
