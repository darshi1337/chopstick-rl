// Rigid-body dynamics for the booster: gravity, quadratic drag, thrust with
// rate-limited throttle/gimbal, RCS and grid-fin torque, fuel consumption and
// wind. Grid-fin hinge transforms are animated for visualization.
// Physics runs only in FixedUpdate and is driven by Time.fixedDeltaTime.

using UnityEngine;
using Chopstick.Control;
using Chopstick.Environment;

namespace Chopstick.Physics
{
    [DefaultExecutionOrder(-100)]
    [RequireComponent(typeof(Rigidbody))]
    public class RocketPhysics : MonoBehaviour
    {
        private RocketPhysicsConfig config;
        private Rigidbody body;
        private WindEnvironment wind;
        private RocketControl command;

        private float fuel;
        private float actualThrottle;
        private float gimbalXDegrees;
        private float gimbalZDegrees;
        private float ignitionClock;
        private float shutdownClock;
        private bool engineRunning;
        private Transform[] finPivots = new Transform[4];
        private Quaternion[] finRestRotations =
        {
            Quaternion.identity,
            Quaternion.identity,
            Quaternion.identity,
            Quaternion.identity,
        };
        private float finPitchDegrees;
        private float finYawDegrees;

        public float FuelRemaining { get { return fuel; } }
        public float InitialFuel { get; private set; }
        public bool ManualStepping { get; set; }
        public float FuelFraction
        {
            get { return config != null && config.propellantMass > 0f ? fuel / config.propellantMass : 0f; }
        }
        public float ActualThrottle { get { return actualThrottle; } }
        public float GimbalXDegrees { get { return gimbalXDegrees; } }
        public float GimbalZDegrees { get { return gimbalZDegrees; } }
        public bool EngineRunning { get { return engineRunning; } }
        public Vector3 LastThrustForce { get; private set; }
        public Vector3 CurrentWind { get; private set; }
        public float AirDensity { get; private set; }
        public float DynamicPressure { get; private set; }
        public float FinPitchNormalized
        {
            get { return config != null ? finPitchDegrees / config.maxFinDegrees : 0f; }
        }
        public float FinYawNormalized
        {
            get { return config != null ? finYawDegrees / config.maxFinDegrees : 0f; }
        }
        public float Altitude { get { return Mathf.Max(0f, transform.position.y); } }

        public void Configure(RocketPhysicsConfig physicsConfig, WindEnvironment windField)
        {
            config = physicsConfig;
            wind = windField;
            fuel = config.propellantMass;
            InitialFuel = fuel;
            body = GetComponent<Rigidbody>();
            body.useGravity = false; // gravity is applied explicitly from config
            body.linearDamping = 0f;
            body.angularDamping = config.angularDamping;
            body.mass = config.InitialTotalMass;
            body.inertiaTensor = config.inertiaTensor;
            body.inertiaTensorRotation = Quaternion.identity;
            FindFinPivots();
        }

        public void SetControl(RocketControl control)
        {
            command = control;
        }

        public void ResetTo(
            Vector3 position, Quaternion rotation,
            Vector3 velocity = default, float fuelFraction = 1f)
        {
            if (config == null)
            {
                return;
            }

            fuel = config.propellantMass * fuelFraction;
            InitialFuel = fuel;
            actualThrottle = 0f;
            gimbalXDegrees = 0f;
            gimbalZDegrees = 0f;
            finPitchDegrees = 0f;
            finYawDegrees = 0f;
            ApplyFinRotations();
            ignitionClock = 0f;
            shutdownClock = 0f;
            engineRunning = false;
            command = RocketControl.Zero;
            LastThrustForce = Vector3.zero;
            CurrentWind = Vector3.zero;
            body.mass = config.dryMass + fuel;
            body.inertiaTensor = config.inertiaTensor;
            body.position = position;
            body.rotation = rotation;
            body.linearVelocity = velocity;
            body.angularVelocity = Vector3.zero;
            transform.SetPositionAndRotation(position, rotation);
            // Otherwise the reset observation repeats the last episode's value.
            CurrentWind = wind != null ? wind.Sample(wind.SimulationTime) : Vector3.zero;
            AirDensity = config.seaLevelDensity * Mathf.Exp(-Altitude / config.densityScaleHeight);
            DynamicPressure = velocity == Vector3.zero
                ? 0f : 0.5f * AirDensity * (velocity - CurrentWind).sqrMagnitude;
        }

        private void Awake()
        {
            body = GetComponent<Rigidbody>();
        }

        private void FixedUpdate()
        {
            if (ManualStepping)
            {
                return;
            }
            Step(Time.fixedDeltaTime);
        }

        public void Step(float dt)
        {
            if (config == null || body == null || dt <= 0f)
            {
                return;
            }

            UpdateEngineState(dt);
            UpdateGimbal(dt);
            UpdateFins(dt);

            float thrust = engineRunning && fuel > 0f ? actualThrottle * config.maxThrust : 0f;
            float massFlow = thrust / (config.specificImpulse * config.standardGravity);
            fuel = Mathf.Max(0f, fuel - massFlow * dt);
            body.mass = config.dryMass + fuel;
            body.inertiaTensor = config.inertiaTensor;

            Vector3 gravityForce = config.gravity * body.mass;
            CurrentWind = wind != null ? wind.Sample(wind.SimulationTime) : Vector3.zero;
            Vector3 relativeVelocity = body.linearVelocity - CurrentWind;
            AirDensity = config.seaLevelDensity * Mathf.Exp(-Altitude / config.densityScaleHeight);
            DynamicPressure = 0.5f * AirDensity * relativeVelocity.sqrMagnitude;
            Vector3 dragForce = -0.5f * AirDensity * config.dragCoefficientArea *
                relativeVelocity.magnitude * relativeVelocity;
            float finLoad = Mathf.Abs(FinPitchNormalized) + Mathf.Abs(FinYawNormalized);
            dragForce += -relativeVelocity.normalized * DynamicPressure *
                config.finDragArea * (1f + 0.5f * finLoad);

            float gx = gimbalXDegrees * Mathf.Deg2Rad;
            float gz = gimbalZDegrees * Mathf.Deg2Rad;
            Vector3 localThrust = new Vector3(
                Mathf.Sin(gx),
                Mathf.Cos(gx) * Mathf.Cos(gz),
                Mathf.Sin(gz));
            Vector3 thrustWorld = transform.rotation * localThrust * thrust;
            LastThrustForce = thrustWorld;

            Vector3 enginePosition = transform.TransformPoint(
                new Vector3(0f, -config.engineOffsetBelowOrigin, 0f));
            body.AddForce(gravityForce + dragForce, ForceMode.Force);
            if (thrust > 0f)
            {
                body.AddForceAtPosition(thrustWorld, enginePosition, ForceMode.Force);
            }

            // Body axes: X = pitch, Y = roll (long axis), Z = yaw.
            Vector3 rcsLocal = new Vector3(
                command.rcsPitch * config.maxRcsTorque.x,
                command.rcsRoll * config.maxRcsTorque.y,
                command.rcsYaw * config.maxRcsTorque.z);
            body.AddTorque(transform.rotation * rcsLocal, ForceMode.Force);

            Vector3 finTorqueLocal = new Vector3(
                FinPitchNormalized * config.finPitchTorquePerPressure,
                0f,
                FinYawNormalized * config.finYawTorquePerPressure) * DynamicPressure;
            body.AddTorque(transform.rotation * finTorqueLocal, ForceMode.Force);
        }

        private void UpdateEngineState(float dt)
        {
            bool wantsThrust = command.throttle > 0.001f;
            if (wantsThrust)
            {
                shutdownClock = 0f;
                if (!engineRunning)
                {
                    ignitionClock += dt;
                    if (ignitionClock >= config.ignitionDelay)
                    {
                        engineRunning = true;
                    }
                }
            }
            else
            {
                ignitionClock = 0f;
                if (engineRunning)
                {
                    shutdownClock += dt;
                    if (shutdownClock >= config.shutdownDelay)
                    {
                        engineRunning = false;
                    }
                }
            }

            float target = engineRunning ? Mathf.Clamp01(command.throttle) : 0f;
            actualThrottle = Mathf.MoveTowards(
                actualThrottle, target, config.throttleSlewRate * dt);
        }

        private void UpdateGimbal(float dt)
        {
            float step = config.gimbalSlewDegreesPerSecond * dt;
            float limit = config.maxGimbalDegrees;
            float targetX = Mathf.Clamp(command.gimbalX, -1f, 1f) * limit;
            float targetZ = Mathf.Clamp(command.gimbalZ, -1f, 1f) * limit;
            gimbalXDegrees = Mathf.MoveTowards(gimbalXDegrees, targetX, step);
            gimbalZDegrees = Mathf.MoveTowards(gimbalZDegrees, targetZ, step);
        }

        private void UpdateFins(float dt)
        {
            float step = config.finSlewDegreesPerSecond * dt;
            float limit = config.maxFinDegrees;
            float targetPitch = Mathf.Clamp(command.finPitch, -1f, 1f) * limit;
            float targetYaw = Mathf.Clamp(command.finYaw, -1f, 1f) * limit;
            finPitchDegrees = Mathf.MoveTowards(finPitchDegrees, targetPitch, step);
            finYawDegrees = Mathf.MoveTowards(finYawDegrees, targetYaw, step);
            ApplyFinRotations();
        }

        private void FindFinPivots()
        {
            for (int index = 0; index < 4; index++)
            {
                string name = "Rocket_GridFin_" + index + "_Pivot";
                foreach (Transform child in GetComponentsInChildren<Transform>(true))
                {
                    if (child.name == name)
                    {
                        finPivots[index] = child;
                        finRestRotations[index] = child.localRotation;
                        break;
                    }
                }
            }
        }

        private void ApplyFinRotations()
        {
            // Fins 0/2 sit on +/-X and control pitch; fins 1/3 sit on +/-Z and
            // control yaw. Each pair rotates about its radial hinge axis.
            float[] angles =
            {
                finPitchDegrees,
                finYawDegrees,
                -finPitchDegrees,
                -finYawDegrees,
            };
            for (int index = 0; index < 4; index++)
            {
                Transform pivot = finPivots[index];
                if (pivot == null)
                {
                    continue;
                }
                Vector3 radial = new Vector3(pivot.localPosition.x, 0f, pivot.localPosition.z);
                if (radial.sqrMagnitude < 1e-6f)
                {
                    radial = Vector3.right;
                }
                pivot.localRotation =
                    Quaternion.AngleAxis(angles[index], radial.normalized)
                    * finRestRotations[index];
            }
        }
    }
}
