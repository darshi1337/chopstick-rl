// Episode length, reward weights and observation scales. Shared by Training and
// Visualization scenes; Python configs mirror these values.

using UnityEngine;

namespace Chopstick.Environment
{
    [CreateAssetMenu(fileName = "EpisodeConfig", menuName = "Chopstick/Episode Config")]
    public class EpisodeConfig : ScriptableObject
    {
        public int maxEpisodeSteps = 2000;

        [Header("Step reward weights")]
        public float progressWeight = 500f;
        public float horizontalWeight = 10f;
        public float horizontalSlowdownGain = 20f;
        public float orientationWeight = 20f;
        public float velocityWeight = 0.05f;
        public float angularWeight = 100f;
        public float fuelWeight = 0.0001f;
        public float timePenalty = 5f;
        public float slowdownGain = 40f;
        public float slowdownRange = 150f;
        public float descentWeight = 2f;
        public float descentVmax = 45f;
        public float descentBrake = 4f;
        public float descentFinalH = 6f;
        public float descentFinalK = 0.5f;
        public float descentScale = 20f;
        public float descentErrCap = 16f;
        public float lateralVelocityWeight = 2f;
        public float lateralVelocityGain = 0.08f;
        public float lateralVelocityMax = 10f;
        public float lateralVelocityScale = 10f;
        public float rewardScale = 0.01f;

        [Header("Terminal rewards")]
        public float catchReward = 20000f;
        public float crashPenalty = 20000f;
        public float unsafePenalty = 20000f;
        public float missPenalty = 20000f;
        public float timeoutPenalty = 5000f;

        [Header("Observation scales")]
        public float positionScale = 100f;
        public float velocityScale = 100f;
        public float angularScale = 5f;
        public float dynamicPressureScale = 10000f;
    }
}
