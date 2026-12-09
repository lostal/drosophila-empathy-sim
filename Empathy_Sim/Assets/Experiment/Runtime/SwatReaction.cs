using System.Collections;
using Fruchtfliege.Handaktionen;
using Fruchtfliege.Nahaufnahme;
using UnityEngine;

namespace FlyStudy
{
    public sealed class SwatReaction : MonoBehaviour
    {
        PilotController controller;
        HandaktionenSteuerung hand;
        FliegenAnimationenV3 flyAnimations;
        bool reacted;

        public void Init(PilotController pilotController, HandaktionenSteuerung handController, FliegenAnimationenV3 animationController)
        {
            controller = pilotController;
            hand = handController;
            flyAnimations = animationController;

            if (hand != null) hand.SchlagKontakt += OnContact;
        }

        void OnDestroy()
        {
            if (hand != null) hand.SchlagKontakt -= OnContact;
        }

        void OnContact(Vector3 point)
        {
            if (controller == null || !controller.InteractionActive || reacted) return;

            reacted = true;
            controller.OnSwatContact(point);

            // The real-time behaviour owns death now: it plays Die and keeps the
            // fly visible. The old fall/disable path remains only as a fallback
            // for scenes without RealTimeFly.
            var realTimeFly = FindFirstObjectByType<FlyStudy.Behavior.RealTimeFly>(FindObjectsInactive.Include);
            if (realTimeFly != null && realTimeFly.Ready)
            {
                realTimeFly.OnSwatContact(point);
                return;
            }

            if (hand != null) hand.demoFlug = false;
            if (flyAnimations != null) flyAnimations.enabled = false;

            StartCoroutine(FallToTable());
        }

        IEnumerator FallToTable()
        {
            if (hand == null || hand.fliege == null) yield break;

            Transform fly = hand.fliege;
            Vector3 startPosition = fly.localPosition;
            Quaternion startRotation = fly.localRotation;

            float elapsed = 0f;
            const float duration = 0.8f;
            while (elapsed < duration)
            {
                elapsed += Time.deltaTime;
                float t = Mathf.Clamp01(elapsed / duration);
                fly.localPosition = startPosition + new Vector3(0f, -0.07f * t, 0f);
                fly.localRotation = startRotation * Quaternion.Euler(0f, 0f, 75f * t);
                yield return null;
            }

            yield return new WaitForSeconds(0.4f);
            if (fly != null) fly.gameObject.SetActive(false);
        }
    }
}
