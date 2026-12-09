using UnityEngine;

namespace Fruchtfliege.Nahaufnahme
{
    [DefaultExecutionOrder(150)]
    public sealed class FliegenAnimationenV3 : MonoBehaviour
    {
        public GameObject rig;
        public AnimationClip fly, crawl, idle;
        public AnimationClip drink;
        [HideInInspector] public float aktionsmodus;
        [HideInInspector] public float aktionszeit;
        public int overrideMode = -1;
        float freieZeit;
        int vorher = -1;

        void LateUpdate()
        {
            if (!rig || !fly || !crawl || !idle) return;
            if (overrideMode >= 0)
            {
                if (overrideMode != vorher) freieZeit = 0;
                vorher = overrideMode;
                freieZeit += Time.deltaTime;
                AnimationClip clip = overrideMode == 1 ? crawl : (overrideMode == 3 ? drink : idle);
                Spiele(clip != null ? clip : idle, freieZeit);
                return;
            }
            int modus = Mathf.RoundToInt(aktionsmodus);
            if (modus != vorher) freieZeit = 0;
            freieZeit += Time.deltaTime;
            vorher = modus;
            if (modus == 2)                   // Krabbeln: Rigbewegung, Position weiterhin aus dem Handclip.
            {
                if (aktionszeit < 1.34f) Spiele(crawl, aktionszeit);
                else Spiele(idle, .22f + aktionszeit - 1.34f);
            }
            else if (modus == 1)              // Retten: Aufstieg auf den Finger, dann ruhig festhalten.
            {
                if (aktionszeit < .40f) Spiele(fly, aktionszeit);
                else if (aktionszeit >= 1.0f && aktionszeit < 1.40f) Spiele(crawl, aktionszeit - 1.0f);
                else Spiele(idle, aktionszeit);
            }
            else Spiele(fly, freieZeit);
        }

        void Spiele(AnimationClip clip, float sekunden)
        {
            if (clip != null && clip.length > .001f) clip.SampleAnimation(rig, Mathf.Repeat(sekunden, clip.length));
        }
    }
}
