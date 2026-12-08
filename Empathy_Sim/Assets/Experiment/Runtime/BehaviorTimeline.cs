using System;

namespace FlyStudy
{
    [Serializable]
    public sealed class BehaviorTimeline
    {
        public string schema;
        public string source;
        public string paper;
        public string model_version;
        public string dataset;
        public string trial;
        public string time_unit;
        public float duration;
        public float time_stretch;
        public float[] neural_segment;
        public float feeding_threshold;
        public float groom_threshold;
        public string generated_at;
        public string source_file;
        public string source_sha256;
        public BehaviorFrame[] frames;
    }

    [Serializable]
    public sealed class BehaviorFrame
    {
        public float t;
        public float x;
        public float y;
        public float z;
        public float yaw;
        public string state;
        public float mn9_rate_hz;
        public float feeding;
    }
}
