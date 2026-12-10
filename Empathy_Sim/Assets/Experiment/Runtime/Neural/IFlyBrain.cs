namespace FlyStudy.Behavior
{
    public interface IFlyBrain
    {
        float Feeding { get; }
        float Grooming { get; }
        float Escape { get; }
        float Arousal { get; }
        bool Alive { get; }

        /// <summary>Level of dust on the fly in accumulation steps (0 = clean).</summary>
        void SetDust(float level);
        void SetFoodContact(bool contact);
        void SetHandProximity(float normalized01);

        /// <summary>0 = no looming, 1 = fast approach of the hand.</summary>
        void SetLoom(float normalized01);
        void NotifyTouch();
        void NotifySwat();
    }
}
