// Scripted Mechazilla arm mechanism. The RL agent controls the rocket only in
// the first version; these arms open/close from a proximity rule and report
// their state to the observation and validation systems.

using UnityEngine;

namespace Chopstick.Catching
{
    public class CatchingArm : MonoBehaviour
    {
        private CatchConfig config;
        private Transform pivot;
        private Transform tip;
        private bool positiveSide;
        private float targetAngle;
        private float currentAngle;
        private Quaternion restLocalRotation = Quaternion.identity;

        public bool ManualStepping { get; set; }

        public bool IsEngaged
        {
            get
            {
                return config != null && Mathf.Abs(currentAngle - config.closedAngleDegrees)
                    <= config.armEngagedToleranceDegrees;
            }
        }

        public Transform Tip { get { return tip; } }

        public void Configure(
            CatchConfig catchConfig, Transform pivotTransform, Transform tipTransform, bool isPositiveSide)
        {
            config = catchConfig;
            pivot = pivotTransform;
            tip = tipTransform;
            positiveSide = isPositiveSide;
            restLocalRotation = pivot.localRotation;
            ResetArm();
        }

        public void SetClosed(bool closed)
        {
            if (config == null)
            {
                return;
            }
            targetAngle = closed ? config.closedAngleDegrees : OpenAngle();
        }

        public float NormalizedAngle()
        {
            if (config == null)
            {
                return 0f;
            }
            float span = Mathf.Max(0.001f, Mathf.Abs(OpenAngle() - config.closedAngleDegrees));
            return Mathf.Clamp((currentAngle - config.closedAngleDegrees) / span, -1f, 1f);
        }

        public void ResetArm()
        {
            if (config == null)
            {
                return;
            }
            targetAngle = OpenAngle();
            currentAngle = targetAngle;
            ApplyRotation();
        }

        private float OpenAngle()
        {
            return positiveSide ? config.openAngleDegrees : -config.openAngleDegrees;
        }

        private void Update()
        {
            if (ManualStepping || config == null || pivot == null)
            {
                return;
            }
            Step(Time.deltaTime);
        }

        public void Step(float dt)
        {
            if (config == null || pivot == null || dt <= 0f)
            {
                return;
            }
            currentAngle = Mathf.MoveTowards(
                currentAngle, targetAngle, config.armSpeedDegreesPerSecond * dt);
            ApplyRotation();
        }

        private void ApplyRotation()
        {
            // Preserve the FBX import rest orientation and hinge the arm around
            // the world vertical axis through the pivot.
            Quaternion parentRotation = pivot.parent != null
                ? pivot.parent.rotation
                : Quaternion.identity;
            Quaternion hinge = Quaternion.AngleAxis(-currentAngle, Vector3.up);
            pivot.localRotation =
                Quaternion.Inverse(parentRotation) * hinge * parentRotation * restLocalRotation;
        }
    }
}
