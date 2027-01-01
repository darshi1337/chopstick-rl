// Deterministic, seedable wind disturbance model.
// Steady component plus smooth Perlin gusts; spatially uniform over the vehicle.

using UnityEngine;
using Chopstick.Physics;

namespace Chopstick.Environment
{
    public class WindEnvironment : MonoBehaviour
    {
        private RocketPhysicsConfig config;
        private float noiseOffset;
        private float simulationTime;
        private float? maxSpeedOverride;
        private float? gustRateOverride;

        public float SimulationTime { get { return simulationTime; } }

        public void Configure(RocketPhysicsConfig physicsConfig)
        {
            config = physicsConfig;
            SetSeed(config.windSeed);
        }

        public void SetSeed(int seed)
        {
            noiseOffset = seed * 0.017f;
        }

        // Per-episode values; null restores the configured ones. The shared
        // config asset is never modified.
        public void SetOverrides(float? maxSpeed, float? gustRate)
        {
            maxSpeedOverride = maxSpeed;
            gustRateOverride = gustRate;
        }

        public void ResetTime()
        {
            simulationTime = 0f;
        }

        public void Advance(float dt)
        {
            simulationTime += Mathf.Max(0f, dt);
        }

        public Vector3 Sample(float time)
        {
            if (config == null)
            {
                return Vector3.zero;
            }

            float t = time * (gustRateOverride ?? config.windGustRate);
            float x = Mathf.PerlinNoise(noiseOffset, t + 0.13f) * 2f - 1f;
            float y = Mathf.PerlinNoise(noiseOffset + 11.3f, t + 0.57f) * 2f - 1f;
            float z = Mathf.PerlinNoise(noiseOffset + 23.7f, t + 1.11f) * 2f - 1f;
            return new Vector3(x, y * 0.25f, z) * (maxSpeedOverride ?? config.maxWindSpeed);
        }
    }
}
