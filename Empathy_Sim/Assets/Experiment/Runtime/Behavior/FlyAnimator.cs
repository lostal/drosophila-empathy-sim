using System;
using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;

namespace FlyStudy.Behavior
{
    /// <summary>
    /// Real skeletal blending for the v3 fly rig using AnimationMixerPlayable.
    /// No AnimationClip.SampleAnimation is used anywhere. Clip time is advanced
    /// by the fixed simulation step, so the animation is deterministic too.
    /// </summary>
    public sealed class FlyAnimator : IDisposable
    {
        public const int IdleLayer = 0;
        public const int WalkLayer = 1;
        public const int FeedLayer = 2;
        public const int GroomLayer = 3;
        public const int StartleLayer = 4;
        public const int EscapeLayer = 5;
        public const int DieLayer = 6;
        public const int SquashLayer = 7;
        public const int LayerCount = 8;

        readonly Animator animator;
        readonly AnimationClip[] clips = new AnimationClip[LayerCount];
        readonly AnimationClipPlayable[] playables = new AnimationClipPlayable[LayerCount];
        readonly float[] weights = new float[LayerCount];
        readonly float[] targets = new float[LayerCount];
        readonly float[] times = new float[LayerCount];
        readonly float[] speeds = new float[LayerCount];

        PlayableGraph graph;
        AnimationMixerPlayable mixer;
        Avatar avatar;
        bool ready;
        FlyState lastState = (FlyState)(-1);
        float stateEnteredAt;
        float fade = 0.2f;

        public bool Ready => ready;
        public Animator Animator => animator;

        public FlyAnimator(Animator target, AnimationClip idle, AnimationClip walk, AnimationClip feed,
            AnimationClip groom, AnimationClip startle, AnimationClip escape, AnimationClip die, AnimationClip squash)
        {
            animator = target;
            if (animator == null)
            {
                Debug.LogError("FlyAnimator: no Animator on the fly rig.");
                return;
            }

            clips[IdleLayer] = idle;
            clips[WalkLayer] = walk;
            clips[FeedLayer] = feed;
            clips[GroomLayer] = groom;
            clips[StartleLayer] = startle != null ? startle : escape;
            clips[EscapeLayer] = escape != null ? escape : startle;
            clips[DieLayer] = die;
            clips[SquashLayer] = squash;

            if (clips[IdleLayer] == null)
            {
                Debug.LogError("FlyAnimator: idle clip is missing; the fly cannot animate.");
                return;
            }

            for (int i = 0; i < LayerCount; i++)
            {
                if (clips[i] == null)
                {
                    clips[i] = clips[IdleLayer];
                    Debug.LogWarning("FlyAnimator: clip layer " + i + " missing; using idle.");
                }
            }

            animator.enabled = true;
            animator.applyRootMotion = false;
            animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;
            if (animator.avatar == null)
            {
                avatar = AvatarBuilder.BuildGenericAvatar(animator.gameObject, string.Empty);
                animator.avatar = avatar;
                animator.Rebind();
                animator.Update(0f);
            }

            graph = PlayableGraph.Create("FlyAnimator");
            graph.SetTimeUpdateMode(DirectorUpdateMode.Manual);
            AnimationPlayableOutput output = AnimationPlayableOutput.Create(graph, "Fly", animator);
            mixer = AnimationMixerPlayable.Create(graph, LayerCount, true);
            output.SetSourcePlayable(mixer);

            for (int i = 0; i < LayerCount; i++)
            {
                AnimationClipPlayable playable = AnimationClipPlayable.Create(graph, clips[i]);
                playable.SetApplyFootIK(false);
                playable.SetApplyPlayableIK(false);
                playable.SetSpeed(0.0);
                graph.Connect(playable, 0, mixer, i);
                playables[i] = playable;
                mixer.SetInputWeight(i, i == IdleLayer ? 1f : 0f);
                weights[i] = i == IdleLayer ? 1f : 0f;
                targets[i] = weights[i];
                speeds[i] = 1f;
            }

            graph.Play();
            ready = true;
            Apply();
        }

        /// <summary>Advances the blend and clip clocks by one fixed simulation step.</summary>
        public void Step(float dt, FlyState state, float speed01, float stateTime)
        {
            if (!ready) return;

            if (state != lastState)
            {
                lastState = state;
                stateEnteredAt = stateTime;
                fade = FadeFor(state);
                if (state == FlyState.Startle || state == FlyState.Escape)
                {
                    times[StartleLayer] = 0f;
                    times[EscapeLayer] = 0f;
                }
                if (state == FlyState.Groom || state == FlyState.Reject) times[GroomLayer] = 0f;
                if (state == FlyState.Feed) times[FeedLayer] = 0f;
                if (state == FlyState.Die)
                {
                    times[SquashLayer] = 0f;
                    times[DieLayer] = 0f;
                }
            }

            for (int i = 0; i < LayerCount; i++)
                targets[i] = 0f;

            int layer = LayerFor(state, stateTime);
            targets[layer] = 1f;

            float fadeStep = dt / Mathf.Max(0.05f, fade);
            for (int i = 0; i < LayerCount; i++)
            {
                weights[i] = Mathf.MoveTowards(weights[i], targets[i], fadeStep);
                weights[i] = Mathf.Clamp01(weights[i]);
            }

            float total = 0f;
            for (int i = 0; i < LayerCount; i++) total += weights[i];
            if (total < 0.0001f)
            {
                weights[layer] = 1f;
                for (int i = 0; i < LayerCount; i++) if (i != layer) weights[i] = 0f;
                total = 1f;
            }

            for (int i = 0; i < LayerCount; i++)
                mixer.SetInputWeight(i, weights[i] / total);

            float walkRate = Mathf.Lerp(0.80f, 1.65f, Mathf.Clamp01(speed01));
            if (state == FlyState.Escape) walkRate = 1.7f;
            speeds[IdleLayer] = 1f;
            speeds[WalkLayer] = walkRate;
            speeds[FeedLayer] = 0.92f;
            speeds[GroomLayer] = 1f;
            speeds[StartleLayer] = 1.25f;
            speeds[EscapeLayer] = 1.55f;
            speeds[DieLayer] = 1.0f;
            speeds[SquashLayer] = 1f;

            for (int i = 0; i < LayerCount; i++)
            {
                float length = clips[i] != null ? clips[i].length : 0f;
                float next = times[i] + dt * speeds[i];
                if (length > 0.001f)
                {
                    if (i == DieLayer || i == SquashLayer)
                        next = Mathf.Min(next, length - 0.001f);
                    else
                        next = Mathf.Repeat(next, length);
                }
                times[i] = next;
                playables[i].SetTime(next);
                playables[i].SetSpeed(0.0);
            }
        }

        /// <summary>Writes the current playable state to the skeleton. Call in LateUpdate.</summary>
        public void Apply()
        {
            if (!ready || !graph.IsValid()) return;
            graph.Evaluate(0f);
        }

        int LayerFor(FlyState state, float stateTime)
        {
            switch (state)
            {
                case FlyState.Walk: return WalkLayer;
                case FlyState.Feed: return FeedLayer;
                case FlyState.Groom: return GroomLayer;
                case FlyState.Reject: return GroomLayer; // mouth cleaning while backing away
                case FlyState.Startle: return StartleLayer;
                case FlyState.Escape: return EscapeLayer;
                case FlyState.Die: return stateTime < 0.20f ? SquashLayer : DieLayer;
                default: return IdleLayer;
            }
        }

        float FadeFor(FlyState state)
        {
            switch (state)
            {
                case FlyState.Startle: return 0.10f;
                case FlyState.Escape: return 0.12f;
                case FlyState.Die: return 0.08f;
                case FlyState.Feed: return 0.24f;
                case FlyState.Groom: return 0.26f;
                case FlyState.Reject: return 0.26f;
                default: return 0.18f;
            }
        }

        public void Dispose()
        {
            if (graph.IsValid()) graph.Destroy();
            if (avatar != null)
            {
                UnityEngine.Object.Destroy(avatar);
                avatar = null;
            }
            ready = false;
        }

        public static AnimationClip LoadClip(string name)
        {
            return Resources.Load<AnimationClip>("Animation/" + name);
        }
    }
}
