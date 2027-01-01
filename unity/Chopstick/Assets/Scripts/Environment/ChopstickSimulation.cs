// Runtime bootstrap that attaches the physics components to the imported model,
// owns the wind field and routes the active control source into the rocket.
// The RL bridge (Phase 5) replaces the control source via SetControlSource().

using UnityEngine;
using UnityEngine.SceneManagement;
using Chopstick.Control;
using Chopstick.Physics;
using Chopstick.Catching;

namespace Chopstick.Environment
{
    [DefaultExecutionOrder(-300)]
    public class ChopstickSimulation : MonoBehaviour
    {
        public RocketPhysicsConfig config;
        public CatchConfig catchConfig;

        private RocketPhysics rocket;
        private WindEnvironment wind;
        private CatchValidator validator;
        private ManualKeyboardController manual;
        private RocketExhaustFlame exhaust;
        private IControlSource controlSource;
        private bool manualStepping;

        public RocketPhysics Rocket { get { return rocket; } }
        public WindEnvironment Wind { get { return wind; } }
        public CatchValidator Validator { get { return validator; } }

        private void Awake()
        {
            if (config == null)
            {
                config = ScriptableObject.CreateInstance<RocketPhysicsConfig>();
            }

            wind = gameObject.AddComponent<WindEnvironment>();
            wind.Configure(config);

            GameObject rocketRoot = FindRocketRoot();
            Rigidbody body = rocketRoot.GetComponent<Rigidbody>();
            if (body == null)
            {
                body = rocketRoot.AddComponent<Rigidbody>();
            }
            body.useGravity = false;
            body.linearDamping = 0f;
            body.angularDamping = config.angularDamping;

            if (rocketRoot.GetComponent<Collider>() == null)
            {
                BoxCollider collider = rocketRoot.AddComponent<BoxCollider>();
                collider.center = new Vector3(0f, 35f, 0f);
                collider.size = new Vector3(9f, 70f, 9f);
            }

            rocket = rocketRoot.GetComponent<RocketPhysics>();
            if (rocket == null)
            {
                rocket = rocketRoot.AddComponent<RocketPhysics>();
            }
            rocket.Configure(config, wind);

            exhaust = rocketRoot.GetComponent<RocketExhaustFlame>();
            if (exhaust == null)
            {
                exhaust = rocketRoot.AddComponent<RocketExhaustFlame>();
            }
            exhaust.Configure(config, rocket, body);

            if (catchConfig == null)
            {
                catchConfig = ScriptableObject.CreateInstance<CatchConfig>();
            }
            validator = gameObject.GetComponent<CatchValidator>();
            if (validator == null)
            {
                validator = gameObject.AddComponent<CatchValidator>();
            }
            validator.Configure(catchConfig, body, rocketRoot.transform, rocket);
            AddTowerColliders();

            manual = gameObject.AddComponent<ManualKeyboardController>();
            controlSource = manual;
            ResetEpisode();
        }

        private void FixedUpdate()
        {
            if (manualStepping)
            {
                return;
            }
            if (validator != null && manual != null && manual.ArmClosed.HasValue)
            {
                validator.SetArmClosed(manual.ArmClosed);
            }
            if (rocket != null && controlSource != null)
            {
                rocket.SetControl(controlSource.GetControl());
            }
        }

        public void EnableManualStepping()
        {
            manualStepping = true;
            UnityEngine.Physics.simulationMode = SimulationMode.Script;
            if (rocket != null)
            {
                rocket.ManualStepping = true;
            }
            if (validator != null)
            {
                validator.ManualStepping = true;
            }
        }

        public void Step(float dt)
        {
            if (validator != null && manual != null && manual.ArmClosed.HasValue)
            {
                validator.SetArmClosed(manual.ArmClosed);
            }
            if (rocket != null && controlSource != null)
            {
                rocket.SetControl(controlSource.GetControl());
            }
            if (wind != null)
            {
                wind.Advance(dt);
            }
            if (rocket != null)
            {
                rocket.Step(dt);
            }
            if (validator != null)
            {
                validator.StepArms(dt);
            }
            UnityEngine.Physics.Simulate(dt);
            if (validator != null)
            {
                validator.EvaluateStep(dt);
            }
        }

        public void SetControlSource(IControlSource source)
        {
            controlSource = source != null ? source : manual;
        }

        public void ResetEpisode(ResetOptions options = null)
        {
            if (validator != null)
            {
                validator.ResetCatch();
            }
            if (wind != null)
            {
                wind.ResetTime();
                wind.SetOverrides(options?.windMaxSpeed, options?.windGustRate);
            }
            if (rocket != null)
            {
                Quaternion rotation = config.InitialRotation;
                if (options != null && options.tiltDegrees.HasValue)
                {
                    rotation = Quaternion.AngleAxis(
                        options.tiltDegrees.Value, config.initialTiltAxis.normalized);
                }
                rocket.ResetTo(
                    options?.position ?? config.initialPosition,
                    rotation,
                    options?.velocity ?? Vector3.zero,
                    options?.fuelFraction ?? 1f);
            }
            if (exhaust != null)
            {
                exhaust.ResetFlame();
            }
            if (manual != null)
            {
                manual.ResetControl();
            }
        }

        private void AddTowerColliders()
        {
            foreach (GameObject root in SceneManager.GetActiveScene().GetRootGameObjects())
            {
                if (!root.name.Contains("Mechazilla") && !root.name.Contains("Tower"))
                {
                    continue;
                }
                foreach (MeshFilter filter in root.GetComponentsInChildren<MeshFilter>(true))
                {
                    if (IsArmPart(filter.transform) || filter.sharedMesh == null ||
                        filter.gameObject.GetComponent<Collider>() != null)
                    {
                        continue;
                    }
                    MeshCollider collider = filter.gameObject.AddComponent<MeshCollider>();
                    collider.sharedMesh = filter.sharedMesh;
                }
                return;
            }
        }

        private static bool IsArmPart(Transform transform)
        {
            for (Transform current = transform; current != null; current = current.parent)
            {
                if (current.name.StartsWith("ChopstickArm_"))
                {
                    return true;
                }
            }
            return false;
        }

        private static GameObject FindRocketRoot()
        {
            GameObject named = GameObject.Find("SuperHeavy");
            if (named != null)
            {
                return named;
            }

            foreach (GameObject root in SceneManager.GetActiveScene().GetRootGameObjects())
            {
                if (root.name.Contains("Rocket") || root.name.Contains("SuperHeavy"))
                {
                    return root;
                }
                foreach (Transform child in root.GetComponentsInChildren<Transform>(true))
                {
                    if (child.name.Contains("Rocket_Barrel"))
                    {
                        return root;
                    }
                }
            }

            throw new MissingReferenceException(
                "[Chopstick] no rocket root found; open a scene built by ChopstickSceneBuilder");
        }
    }
}
