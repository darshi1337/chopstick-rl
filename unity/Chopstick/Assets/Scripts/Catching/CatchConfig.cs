// Tunable conditions for a valid Mechazilla catch. A catch is NEVER inferred
// from generic tower contact; every condition below must pass simultaneously.

using UnityEngine;

namespace Chopstick.Catching
{
    [CreateAssetMenu(fileName = "CatchConfig", menuName = "Chopstick/Catch Config")]
    public class CatchConfig : ScriptableObject
    {
        [Header("Hardpoints")]
        public string positivePinName = "Rocket_CatchPin_PosY";
        public string negativePinName = "Rocket_CatchPin_NegY";
        public string positiveArmTipName = "Chopstick_Arm_PosY_HornBack";
        public string negativeArmTipName = "Chopstick_Arm_NegY_HornBack";
        public string positivePivotName = "ChopstickArm_PosY_Pivot";
        public string negativePivotName = "ChopstickArm_NegY_Pivot";

        [Header("Alignment tolerances (metres / degrees)")]
        public float tipDistanceTolerance = 2.8f;
        public float verticalTolerance = 2.0f;
        public float horizontalTolerance = 2.0f;
        public float maxTiltDegrees = 6f;

        [Header("Safety limits")]
        public float maxCatchSpeed = 4f;
        public float maxAngularSpeedDegrees = 12f;
        public float minDwellSeconds = 0.15f;

        [Header("Arm mechanism")]
        public float openAngleDegrees = 25f;
        public float closedAngleDegrees = 0f;
        public float armSpeedDegreesPerSecond = 18f;
        public float armEngagedToleranceDegrees = 1.5f;
        public float armCloseDistance = 12f;
        public bool createArmColliders = true;

        [Header("Physical hardpoints")]
        public float catchPinRadius = 0.8f;

        [Header("Catch location")]
        public float armHeight = 74f;
        public Vector3 targetCenter = new Vector3(18f, 74f, 0f);
    }
}
