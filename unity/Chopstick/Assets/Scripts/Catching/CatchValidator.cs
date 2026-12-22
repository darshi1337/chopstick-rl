// Validates a catch against ALL configured conditions. Tower contact alone
// never produces success. Emits diagnostics for the observation/reward system.

using UnityEngine;
using UnityEngine.SceneManagement;
using Chopstick.Physics;

namespace Chopstick.Catching
{
    [DefaultExecutionOrder(-50)]
    public class CatchValidator : MonoBehaviour
    {
        private CatchConfig config;
        private Rigidbody body;
        private Transform rocketRoot;
        private RocketPhysics rocketPhysics;
        private CatchingArm positiveArm;
        private CatchingArm negativeArm;
        private Transform positivePin;
        private Transform negativePin;
        private CatchCollisionProbe probe;
        private float dwellSeconds;
        private bool manualStepping;

        public bool ManualStepping
        {
            get { return manualStepping; }
            set
            {
                manualStepping = value;
                if (positiveArm != null)
                {
                    positiveArm.ManualStepping = value;
                }
                if (negativeArm != null)
                {
                    negativeArm.ManualStepping = value;
                }
            }
        }

        public bool Success { get; private set; }
        public bool UnsafeContact { get; private set; }
        public string LastFailureReason { get; private set; }
        public CatchResult LastResult { get; private set; }
        public float FuelRemaining { get; set; }

        public event System.Action<CatchResult> OnCatch;
        public event System.Action<string> OnUnsafeContact;

        public void Configure(
            CatchConfig catchConfig,
            Rigidbody rocketBody,
            Transform rocketTransform,
            RocketPhysics physics)
        {
            config = catchConfig;
            body = rocketBody;
            rocketRoot = rocketTransform;
            rocketPhysics = physics;

            Transform positivePivot = FindTransform(config.positivePivotName);
            Transform negativePivot = FindTransform(config.negativePivotName);
            Transform positiveTip = FindTransform(config.positiveArmTipName);
            Transform negativeTip = FindTransform(config.negativeArmTipName);
            positivePin = FindTransform(config.positivePinName);
            negativePin = FindTransform(config.negativePinName);

            if (positivePivot == null || negativePivot == null || positivePin == null || negativePin == null)
            {
                Debug.LogError("[Chopstick] catch hardpoints or arm pivots not found in scene");
                return;
            }

            positiveArm = positivePivot.gameObject.GetComponent<CatchingArm>();
            if (positiveArm == null)
            {
                positiveArm = positivePivot.gameObject.AddComponent<CatchingArm>();
            }
            positiveArm.Configure(config, positivePivot, positiveTip, true);

            negativeArm = negativePivot.gameObject.GetComponent<CatchingArm>();
            if (negativeArm == null)
            {
                negativeArm = negativePivot.gameObject.AddComponent<CatchingArm>();
            }
            negativeArm.Configure(config, negativePivot, negativeTip, false);

            probe = rocketRoot.gameObject.GetComponent<CatchCollisionProbe>();
            if (probe == null)
            {
                probe = rocketRoot.gameObject.AddComponent<CatchCollisionProbe>();
            }
            probe.Configure(this);
            ManualStepping = manualStepping;
            ResetCatch();
        }

        public void ResetCatch()
        {
            Success = false;
            UnsafeContact = false;
            dwellSeconds = 0f;
            LastFailureReason = string.Empty;
            LastResult = new CatchResult();
            if (positiveArm != null)
            {
                positiveArm.ResetArm();
            }
            if (negativeArm != null)
            {
                negativeArm.ResetArm();
            }
            if (body != null)
            {
                body.isKinematic = false;
            }
        }

        public float[] GetArmState()
        {
            float positiveAngle = positiveArm != null ? positiveArm.NormalizedAngle() : 1f;
            float negativeAngle = negativeArm != null ? negativeArm.NormalizedAngle() : 1f;
            float positiveEngaged = positiveArm != null && positiveArm.IsEngaged ? 1f : 0f;
            float negativeEngaged = negativeArm != null && negativeArm.IsEngaged ? 1f : 0f;
            float positiveDistance = PinTipDistance(positivePin, positiveArm);
            float negativeDistance = PinTipDistance(negativePin, negativeArm);
            return new[]
            {
                positiveAngle, negativeAngle, positiveEngaged, negativeEngaged,
                Mathf.Clamp01(positiveDistance / 10f), Mathf.Clamp01(negativeDistance / 10f)
            };
        }

        public void ReportContact(Collision collision)
        {
            if (Success || config == null)
            {
                return;
            }
            string name = collision.gameObject.name + " " + collision.collider.name;
            bool tower = name.Contains("Tower") || name.Contains("Chopstick") || name.Contains("Mechazilla");
            if (tower)
            {
                UnsafeContact = true;
                LastFailureReason = "unsafe_tower_contact";
                if (OnUnsafeContact != null)
                {
                    OnUnsafeContact(LastFailureReason);
                }
            }
            else if (collision.relativeVelocity.magnitude > config.maxCatchSpeed * 3f)
            {
                LastFailureReason = "crash";
            }
        }

        private void Update()
        {
            if (ManualStepping)
            {
                return;
            }
            UpdateArmTargets();
        }

        private void UpdateArmTargets()
        {
            if (config == null || positiveArm == null || rocketRoot == null)
            {
                return;
            }
            Vector3 pinPoint = positivePin != null ? positivePin.position : rocketRoot.position;
            bool shouldClose = Vector3.Distance(pinPoint, config.targetCenter) < config.armCloseDistance;
            positiveArm.SetClosed(shouldClose);
            negativeArm.SetClosed(shouldClose);
        }

        private void FixedUpdate()
        {
            if (ManualStepping)
            {
                return;
            }
            Evaluate(Time.fixedDeltaTime);
        }

        public void Step(float dt)
        {
            UpdateArmTargets();
            if (positiveArm != null)
            {
                positiveArm.Step(dt);
            }
            if (negativeArm != null)
            {
                negativeArm.Step(dt);
            }
            Evaluate(dt);
        }

        private void Evaluate(float dt)
        {
            if (config == null || Success || body == null || positivePin == null || negativePin == null)
            {
                return;
            }
            if (positiveArm == null || negativeArm == null)
            {
                return;
            }

            float distance = Mathf.Max(
                PinTipDistance(positivePin, positiveArm), PinTipDistance(negativePin, negativeArm));
            float vertical = Mathf.Max(
                Mathf.Abs(positivePin.position.y - config.armHeight),
                Mathf.Abs(negativePin.position.y - config.armHeight));
            float horizontal = Mathf.Max(
                HorizontalDistance(positivePin.position, positiveArm.Tip.position),
                HorizontalDistance(negativePin.position, negativeArm.Tip.position));
            float tilt = Vector3.Angle(rocketRoot.up, Vector3.up);
            float relativeVelocity = body.linearVelocity.magnitude;
            float angularVelocity = body.angularVelocity.magnitude * Mathf.Rad2Deg;

            bool aligned = distance <= config.tipDistanceTolerance
                && vertical <= config.verticalTolerance
                && horizontal <= config.horizontalTolerance;
            bool safe = tilt <= config.maxTiltDegrees
                && relativeVelocity <= config.maxCatchSpeed
                && angularVelocity <= config.maxAngularSpeedDegrees;
            bool engaged = positiveArm.IsEngaged && negativeArm.IsEngaged;

            if (aligned && safe && engaged && !UnsafeContact)
            {
                dwellSeconds += dt;
                if (dwellSeconds >= config.minDwellSeconds)
                {
                    CompleteCatch(distance, relativeVelocity, tilt, angularVelocity);
                }
            }
            else
            {
                dwellSeconds = 0f;
                LastFailureReason = !aligned ? "misaligned"
                    : !safe ? "unsafe_state"
                    : !engaged ? "arms_not_engaged"
                    : "unsafe_contact";
            }
        }

        private void CompleteCatch(float distance, float velocity, float tilt, float angular)
        {
            Success = true;
            body.linearVelocity = Vector3.zero;
            body.angularVelocity = Vector3.zero;
            body.isKinematic = true;
            LastResult = new CatchResult
            {
                success = true,
                reason = "catch_validated",
                positionError = distance,
                relativeVelocity = velocity,
                orientationErrorDegrees = tilt,
                angularVelocityDegrees = angular,
                fuelRemaining = rocketPhysics != null ? rocketPhysics.FuelFraction : 0f,
                dwellSeconds = dwellSeconds
            };
            if (OnCatch != null)
            {
                OnCatch(LastResult);
            }
            Debug.Log("[Chopstick] successful catch: " + LastResult.ToString());
        }

        private static float PinTipDistance(Transform pin, CatchingArm arm)
        {
            return arm != null && arm.Tip != null && pin != null
                ? Vector3.Distance(pin.position, arm.Tip.position)
                : float.MaxValue;
        }

        private static float HorizontalDistance(Vector3 a, Vector3 b)
        {
            return Mathf.Sqrt((a.x - b.x) * (a.x - b.x) + (a.z - b.z) * (a.z - b.z));
        }

        private static Transform FindTransform(string name)
        {
            foreach (GameObject root in SceneManager.GetActiveScene().GetRootGameObjects())
            {
                foreach (Transform child in root.GetComponentsInChildren<Transform>(true))
                {
                    if (child.name == name)
                    {
                        return child;
                    }
                }
            }
            return null;
        }
    }
}
