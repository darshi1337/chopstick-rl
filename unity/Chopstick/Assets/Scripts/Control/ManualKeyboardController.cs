// Keyboard control using the exact same eight-channel interface as the RL agents.
// W/S throttle, A/D gimbal X, Q/E gimbal Z,
// I/K RCS pitch, J/L RCS yaw, U/O RCS roll,
// Z/C grid-fin pitch, V/B grid-fin yaw. N closes the catch arms and M opens them.

using UnityEngine;

namespace Chopstick.Control
{
    [DefaultExecutionOrder(-250)]
    public class ManualKeyboardController : MonoBehaviour, IControlSource
    {
        [SerializeField] private float throttleStepPerSecond = 0.8f;
        [SerializeField] private float axisStepPerSecond = 2.0f;

        private RocketControl current;

        public bool? ArmClosed { get; private set; }

        public RocketControl GetControl()
        {
            return current;
        }

        public void ResetControl()
        {
            current = RocketControl.Zero;
            ArmClosed = null;
        }

        private void Update()
        {
            if (Input.GetKeyDown(KeyCode.N))
            {
                ArmClosed = true;
            }
            if (Input.GetKeyDown(KeyCode.M))
            {
                ArmClosed = false;
            }

            float dt = Time.deltaTime;
            current.throttle += Axis(KeyCode.W, KeyCode.S) * throttleStepPerSecond * dt;
            current.gimbalX += Axis(KeyCode.D, KeyCode.A) * axisStepPerSecond * dt;
            current.gimbalZ += Axis(KeyCode.E, KeyCode.Q) * axisStepPerSecond * dt;
            current.rcsPitch += Axis(KeyCode.I, KeyCode.K) * axisStepPerSecond * dt;
            current.rcsYaw += Axis(KeyCode.L, KeyCode.J) * axisStepPerSecond * dt;
            current.rcsRoll += Axis(KeyCode.O, KeyCode.U) * axisStepPerSecond * dt;
            current.finPitch += Axis(KeyCode.C, KeyCode.Z) * axisStepPerSecond * dt;
            current.finYaw += Axis(KeyCode.B, KeyCode.V) * axisStepPerSecond * dt;

            current = new RocketControl(
                current.throttle,
                current.gimbalX,
                current.gimbalZ,
                current.rcsPitch,
                current.rcsYaw,
                current.rcsRoll,
                current.finPitch,
                current.finYaw);
        }

        private static float Axis(KeyCode positive, KeyCode negative)
        {
            float value = 0f;
            if (Input.GetKey(positive))
            {
                value += 1f;
            }
            if (Input.GetKey(negative))
            {
                value -= 1f;
            }
            return value;
        }
    }
}
