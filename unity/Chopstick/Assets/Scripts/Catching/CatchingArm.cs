// Motor-driven Mechazilla arm. CatchValidator owns the fixed-step command so
// the visual pivot and its colliders move together during Physics.Simulate().

using UnityEngine;

namespace Chopstick.Catching
{
    public class CatchingArm : MonoBehaviour
    {
        private CatchConfig config;
        private Transform pivot;
        private Transform tip;
        private Rigidbody body;
        private bool positiveSide;
        private float targetAngle;
        private float currentAngle;
        private Quaternion restLocalRotation = Quaternion.identity;

        public bool ManualStepping { get; set; }
        public Rigidbody Body { get { return body; } }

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

            body = pivot.GetComponent<Rigidbody>();
            if (body == null)
            {
                body = pivot.gameObject.AddComponent<Rigidbody>();
            }
            body.isKinematic = true;
            body.useGravity = false;

            if (config.createArmColliders)
            {
                AddArmColliders();
            }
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
            ApplyRotation(false);
        }

        private float OpenAngle()
        {
            return positiveSide ? config.openAngleDegrees : -config.openAngleDegrees;
        }

        public void Step(float dt)
        {
            if (config == null || pivot == null || dt <= 0f)
            {
                return;
            }
            currentAngle = Mathf.MoveTowards(
                currentAngle, targetAngle, config.armSpeedDegreesPerSecond * dt);
            ApplyRotation(true);
        }

        private void AddArmColliders()
        {
            foreach (MeshFilter filter in pivot.GetComponentsInChildren<MeshFilter>(true))
            {
                if (filter.sharedMesh == null || filter.gameObject.GetComponent<Collider>() != null)
                {
                    continue;
                }
                Bounds bounds = filter.sharedMesh.bounds;
                if (bounds.size.sqrMagnitude < 0.0001f)
                {
                    continue;
                }
                BoxCollider collider = filter.gameObject.AddComponent<BoxCollider>();
                collider.center = bounds.center;
                collider.size = bounds.size;
            }
        }

        private void ApplyRotation(bool moveBody)
        {
            // Preserve the FBX import rest orientation and hinge the arm around
            // the world vertical axis through the pivot.
            Quaternion parentRotation = pivot.parent != null
                ? pivot.parent.rotation
                : Quaternion.identity;
            Quaternion hinge = Quaternion.AngleAxis(-currentAngle, Vector3.up);
            Quaternion localRotation = Quaternion.Inverse(parentRotation) * hinge
                * parentRotation * restLocalRotation;

            if (moveBody && body != null && body.isKinematic)
            {
                body.MoveRotation(parentRotation * localRotation);
                return;
            }

            pivot.localRotation = localRotation;
            if (body != null)
            {
                body.rotation = pivot.rotation;
            }
        }
    }
}
