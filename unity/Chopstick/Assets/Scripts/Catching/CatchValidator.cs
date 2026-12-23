// Validates a catch against ALL configured conditions. Tower contact alone
// never produces success. A validated catch is latched to the arm until reset.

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
        private FixedJoint catchJoint;
        private bool? commandedClosed;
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
        public float CatchTipDistance { get; private set; }
        public float CatchVerticalError { get; private set; }
        public float CatchHorizontalError { get; private set; }
        public float CatchTiltDegrees { get; private set; }
        public float CatchSpeed { get; private set; }
        public float CatchAngularSpeedDegrees { get; private set; }
        public float DwellSeconds { get { return dwellSeconds; } }
        public bool HasAlignmentMetrics { get; private set; }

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

            if (positivePivot == null || negativePivot == null || positiveTip == null ||
                negativeTip == null || positivePin == null || negativePin == null)
            {
                Debug.LogError("[Chopstick] catch hardpoints, arm tips or arm pivots not found in scene");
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

            ConfigurePinCollider(positivePin);
            ConfigurePinCollider(negativePin);

            probe = rocketRoot.gameObject.GetComponent<CatchCollisionProbe>();
            if (probe == null)
            {
                probe = rocketRoot.gameObject.AddComponent<CatchCollisionProbe>();
            }
            probe.Configure(this);
            ManualStepping = manualStepping;
            ResetCatch();
        }

        public void SetArmClosed(bool? closed)
        {
            // Null restores proximity-based automatic arm control. A boolean
            // supplies an explicit open/close command for one physics step.
            commandedClosed = closed;
        }

        public void ResetCatch()
        {
            Success = false;
            UnsafeContact = false;
            commandedClosed = null;
            dwellSeconds = 0f;
            LastFailureReason = string.Empty;
            LastResult = new CatchResult();
            CatchTipDistance = 0f;
            CatchVerticalError = 0f;
            CatchHorizontalError = 0f;
            CatchTiltDegrees = 0f;
            CatchSpeed = 0f;
            CatchAngularSpeedDegrees = 0f;
            HasAlignmentMetrics = false;
            if (catchJoint != null)
            {
                catchJoint.connectedBody = null;
                Destroy(catchJoint);
                catchJoint = null;
            }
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
                body.WakeUp();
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
            bool armContact = name.Contains("Chopstick_Arm");
            bool pinContact = name.Contains("Rocket_CatchPin");
            bool tower = name.Contains("Tower") || name.Contains("Chopstick") ||
                name.Contains("Mechazilla");
            if (tower && !armContact && !pinContact)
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

        private void FixedUpdate()
        {
            if (ManualStepping)
            {
                return;
            }
            StepArms(Time.fixedDeltaTime);
            Evaluate(Time.fixedDeltaTime);
        }

        public void Step(float dt)
        {
            StepArms(dt);
            Evaluate(dt);
        }

        public void StepArms(float dt)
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
        }

        public void EvaluateStep(float dt)
        {
            Evaluate(dt);
        }

        private void UpdateArmTargets()
        {
            if (config == null || positiveArm == null || rocketRoot == null || Success)
            {
                return;
            }
            Vector3 pinPoint = positivePin != null ? positivePin.position : rocketRoot.position;
            bool shouldClose = commandedClosed.HasValue
                ? commandedClosed.Value
                : Vector3.Distance(pinPoint, config.targetCenter) < config.armCloseDistance;
            positiveArm.SetClosed(shouldClose);
            negativeArm.SetClosed(shouldClose);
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

            CatchTipDistance = distance;
            CatchVerticalError = vertical;
            CatchHorizontalError = horizontal;
            CatchTiltDegrees = tilt;
            CatchSpeed = relativeVelocity;
            CatchAngularSpeedDegrees = angularVelocity;
            HasAlignmentMetrics = true;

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
            AttachRocket();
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

        private void AttachRocket()
        {
            body.linearVelocity = Vector3.zero;
            body.angularVelocity = Vector3.zero;

            if (positiveArm == null || positiveArm.Body == null)
            {
                body.isKinematic = true;
                return;
            }

            catchJoint = body.gameObject.AddComponent<FixedJoint>();
            catchJoint.autoConfigureConnectedAnchor = false;
            catchJoint.connectedBody = positiveArm.Body;
            catchJoint.anchor = Vector3.zero;
            catchJoint.connectedAnchor = positiveArm.transform.InverseTransformPoint(
                body.transform.position);
            catchJoint.breakForce = Mathf.Infinity;
            catchJoint.breakTorque = Mathf.Infinity;
            catchJoint.enableCollision = false;
            body.isKinematic = true;
        }

        private void ConfigurePinCollider(Transform pin)
        {
            if (pin == null || pin.GetComponent<Collider>() != null)
            {
                return;
            }
            SphereCollider collider = pin.gameObject.AddComponent<SphereCollider>();
            collider.center = Vector3.zero;
            collider.radius = Mathf.Max(0.05f, config.catchPinRadius);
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
