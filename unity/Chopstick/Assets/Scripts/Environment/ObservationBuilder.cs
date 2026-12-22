// Produces the fixed 36-float numerical observation shared by all algorithms.
// Order is documented in docs/ENVIRONMENT.md and must not change silently.

using UnityEngine;
using Chopstick.Catching;
using Chopstick.Physics;

namespace Chopstick.Environment
{
    public class ObservationBuilder : MonoBehaviour
    {
        private EpisodeConfig config;
        private RocketPhysics rocket;
        private WindEnvironment wind;
        private CatchValidator validator;
        private Vector3 targetCenter;
        private float maxWindSpeed;

        public void Configure(
            EpisodeConfig episodeConfig,
            RocketPhysics rocketPhysics,
            WindEnvironment windField,
            CatchValidator catchValidator,
            Vector3 catchTarget,
            float windMax)
        {
            config = episodeConfig;
            rocket = rocketPhysics;
            wind = windField;
            validator = catchValidator;
            targetCenter = catchTarget;
            maxWindSpeed = Mathf.Max(0.001f, windMax);
        }

        public float[] Build()
        {
            float[] observation = new float[36];
            if (config == null || rocket == null)
            {
                return observation;
            }

            Rigidbody body = rocket.GetComponent<Rigidbody>();
            Vector3 position = rocket.transform.position;
            Vector3 velocity = body.linearVelocity;
            Quaternion rotation = rocket.transform.rotation;
            Vector3 angular = body.angularVelocity;
            Vector3 relativePosition = position - targetCenter;

            observation[0] = position.x / config.positionScale;
            observation[1] = position.y / config.positionScale;
            observation[2] = position.z / config.positionScale;
            observation[3] = velocity.x / config.velocityScale;
            observation[4] = velocity.y / config.velocityScale;
            observation[5] = velocity.z / config.velocityScale;
            observation[6] = rotation.x;
            observation[7] = rotation.y;
            observation[8] = rotation.z;
            observation[9] = rotation.w;
            observation[10] = angular.x / config.angularScale;
            observation[11] = angular.y / config.angularScale;
            observation[12] = angular.z / config.angularScale;
            observation[13] = rocket.FuelFraction;
            observation[14] = targetCenter.x / config.positionScale;
            observation[15] = targetCenter.y / config.positionScale;
            observation[16] = targetCenter.z / config.positionScale;
            observation[17] = relativePosition.x / config.positionScale;
            observation[18] = relativePosition.y / config.positionScale;
            observation[19] = relativePosition.z / config.positionScale;
            observation[20] = velocity.x / config.velocityScale;
            observation[21] = velocity.y / config.velocityScale;
            observation[22] = velocity.z / config.velocityScale;
            observation[23] = 0f;
            observation[24] = 0f;
            observation[25] = 0f;
            observation[26] = 1f;

            float[] arms = validator != null
                ? validator.GetArmState()
                : new[] { 1f, 1f, 0f, 0f, 0f, 0f };
            observation[27] = arms[0];
            observation[28] = arms[1];
            observation[29] = arms[2];

            Vector3 windVector = wind != null ? wind.Sample(wind.SimulationTime) : Vector3.zero;
            observation[30] = windVector.x / maxWindSpeed;
            observation[31] = windVector.y / maxWindSpeed;
            observation[32] = windVector.z / maxWindSpeed;
            observation[33] = rocket.FinPitchNormalized;
            observation[34] = rocket.FinYawNormalized;
            observation[35] = rocket.DynamicPressure / config.dynamicPressureScale;
            return observation;
        }
    }
}
