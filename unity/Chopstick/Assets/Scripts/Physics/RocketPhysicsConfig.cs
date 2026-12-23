// All rocket physics parameters are configurable through this ScriptableObject.
// Defaults are documented in docs/PHYSICS.md. No SpaceX proprietary data is used.

using UnityEngine;

namespace Chopstick.Physics
{
    [CreateAssetMenu(fileName = "RocketPhysicsConfig", menuName = "Chopstick/Rocket Physics Config")]
    public class RocketPhysicsConfig : ScriptableObject
    {
        [Header("Mass and gravity")]
        public Vector3 gravity = new Vector3(0f, -9.81f, 0f);
        public float dryMass = 25000f;
        public float propellantMass = 350000f;
        public Vector3 inertiaTensor = new Vector3(1.2e7f, 7.0e5f, 1.2e7f);

        [Header("Engine")]
        public float maxThrust = 7357500f; // 2 * (dryMass + propellantMass) * 9.81
        public float specificImpulse = 330f;
        public float standardGravity = 9.80665f;
        public float throttleSlewRate = 2f;
        public float ignitionDelay = 0.25f;
        public float shutdownDelay = 0.15f;
        public float engineOffsetBelowOrigin = 1.0f;

        [Header("Gimbal and RCS")]
        public float maxGimbalDegrees = 7f;
        public float gimbalSlewDegreesPerSecond = 20f;
        public Vector3 maxRcsTorque = new Vector3(4.0e6f, 2.0e6f, 4.0e6f);

        [Header("Grid fins (aerodynamic control)")]
        public float maxFinDegrees = 20f;
        public float finSlewDegreesPerSecond = 30f;
        public float finPitchTorquePerPressure = 250f;
        public float finYawTorquePerPressure = 250f;
        public float finDragArea = 6f;

        [Header("Atmosphere and wind")]
        public float dragCoefficientArea = 8f;
        public float seaLevelDensity = 1.225f;
        public float densityScaleHeight = 8500f;
        public float maxWindSpeed = 12f;
        public float windGustRate = 0.08f;
        public int windSeed = 42;

        [Header("Damping and initial state")]
        public float angularDamping = 0.25f;
        public Vector3 initialPosition = new Vector3(18f, 500f, 0f);
        public float initialTiltDegrees = 4f;
        public Vector3 initialTiltAxis = new Vector3(0f, 0f, 1f);
        public float catchHeight = 74f;

        public Quaternion InitialRotation
        {
            get
            {
                if (Mathf.Abs(initialTiltDegrees) < 0.0001f ||
                    initialTiltAxis.sqrMagnitude < 0.0001f)
                {
                    return Quaternion.identity;
                }
                return Quaternion.AngleAxis(initialTiltDegrees, initialTiltAxis.normalized);
            }
        }

        public float InitialTotalMass
        {
            get { return dryMass + propellantMass; }
        }

        public float HoverThrottle
        {
            get
            {
                float weight = InitialTotalMass * -gravity.y;
                return maxThrust > 0f ? Mathf.Clamp01(weight / maxThrust) : 0f;
            }
        }
    }
}
