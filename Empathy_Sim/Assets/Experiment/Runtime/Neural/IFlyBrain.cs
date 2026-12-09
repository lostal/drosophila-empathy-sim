namespace FlyStudy.Behavior
{
    public interface IFlyBrain
    {
        float Feeding { get; }
        float Grooming { get; }
        float Escape { get; }
        float Arousal { get; }
        bool Alive { get; }
        void SetFoodContact(bool contact);
        void SetHandProximity(float normalized01);
        void NotifyTouch();
        void NotifySwat();
    }
}
