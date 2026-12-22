// The single shared reward function. Component values are reported in `info`
// so Python can verify that they sum to the returned scalar reward.

using UnityEngine;
using Chopstick.Catching;
using Chopstick.Physics;

namespace Chopstick.Environment
{
    public class RewardCalculator : MonoBehaviour
    {
        private EpisodeConfig config;
        private RocketPhysics rocket;
        private Rigidbody body;
        private Vector3 targetCenter;
        private Transform positivePin;
        private Transform negativePin;
        private float previousDistance;
        private float previousFuel;

        public float StepReward { get; private set; }
        public float EpisodeReward { get; private set; }
        public float TerminalReward { get; private set; }
        public float ProgressReward { get; private set; }
        public float HorizontalReward { get; private set; }
        public float OrientationReward { get; private set; }
        public float VelocityReward { get; private set; }
        public float AngularReward { get; private set; }
        public float FuelReward { get; private set; }
        public float TimeReward { get; private set; }
        public float DescentReward { get; private set; }
        public float LateralVelocityReward { get; private set; }
        public float LastDistance { get; private set; }
        public float Scale { get { return config != null ? config.rewardScale : 1f; } }

        public void Configure(
            EpisodeConfig episodeConfig,
            RocketPhysics rocketPhysics,
            Vector3 catchTarget)
        {
            config = episodeConfig;
            rocket = rocketPhysics;
            body = rocketPhysics.GetComponent<Rigidbody>();
            targetCenter = catchTarget;
            positivePin = rocket != null ? FindPin(rocket.transform, "Rocket_CatchPin_PosY") : null;
            negativePin = rocket != null ? FindPin(rocket.transform, "Rocket_CatchPin_NegY") : null;
            Reset();
        }

        public void Reset()
        {
            StepReward = 0f;
            EpisodeReward = 0f;
            TerminalReward = 0f;
            ProgressReward = 0f;
            HorizontalReward = 0f;
            OrientationReward = 0f;
            VelocityReward = 0f;
            AngularReward = 0f;
            FuelReward = 0f;
            TimeReward = 0f;
            DescentReward = 0f;
            LateralVelocityReward = 0f;
            if (config == null || body == null)
            {
                return;
            }
            previousDistance = Vector3.Distance(PinPosition(), targetCenter);
            LastDistance = previousDistance;
            previousFuel = rocket != null ? rocket.FuelRemaining : 0f;
        }

        public float ComputeStep()
        {
            if (config == null || body == null)
            {
                return 0f;
            }

            Vector3 pin = PinPosition();
            float distance = Vector3.Distance(pin, targetCenter);
            float speed = body.linearVelocity.magnitude;
            float angular = body.angularVelocity.magnitude;
            float tiltRad = Vector3.Angle(rocket.transform.up, Vector3.up) * Mathf.Deg2Rad;
            float fuel = rocket != null ? rocket.FuelRemaining : 0f;
            float fuelDelta = Mathf.Max(0f, previousFuel - fuel);

            ProgressReward = config.progressWeight * (previousDistance - distance)
                / config.positionScale;
            float horizontalError = Mathf.Sqrt(
                (pin.x - targetCenter.x) * (pin.x - targetCenter.x)
                + (pin.z - targetCenter.z) * (pin.z - targetCenter.z));
            float near = Mathf.Clamp01(
                1f - distance / Mathf.Max(1f, config.slowdownRange));
            HorizontalReward = -config.horizontalWeight * horizontalError
                / config.positionScale * (1f + config.horizontalSlowdownGain * near);
            OrientationReward = -config.orientationWeight * tiltRad;
            VelocityReward = -config.velocityWeight * speed / config.velocityScale
                * (1f + config.slowdownGain * near);
            AngularReward = -config.angularWeight * angular / config.angularScale;
            FuelReward = -config.fuelWeight * fuelDelta;
            TimeReward = -config.timePenalty;

            // One-sided quadratic penalty for descending faster than the braking
            // curve. Avoids penalizing the high-altitude start while discouraging
            // dives that cannot brake before the catch arms.
            float height = pin.y - targetCenter.y;
            float desiredVy;
            if (height > config.descentFinalH)
            {
                desiredVy = -Mathf.Min(
                    config.descentVmax,
                    Mathf.Sqrt(Mathf.Max(0f, 2f * config.descentBrake * height)));
            }
            else
            {
                desiredVy = -Mathf.Clamp(
                    config.descentFinalK * Mathf.Max(height, 0f), 0f, 1.2f);
            }
            if (height < -0.5f)
            {
                desiredVy = Mathf.Clamp(-0.5f * height, 0f, 2f);
            }
            float scale = Mathf.Max(1e-6f, config.descentScale);
            float over = Mathf.Max(0f, desiredVy - body.linearVelocity.y) / scale;
            DescentReward = -config.descentWeight * Mathf.Min(
                over * over, config.descentErrCap);

            float desiredVx = Mathf.Clamp(
                config.lateralVelocityGain * (targetCenter.x - pin.x),
                -config.lateralVelocityMax, config.lateralVelocityMax);
            float desiredVz = Mathf.Clamp(
                config.lateralVelocityGain * (targetCenter.z - pin.z),
                -config.lateralVelocityMax, config.lateralVelocityMax);
            LateralVelocityReward = -config.lateralVelocityWeight * (
                Mathf.Abs(body.linearVelocity.x - desiredVx)
                + Mathf.Abs(body.linearVelocity.z - desiredVz))
                / config.lateralVelocityScale;

            float raw = ProgressReward + HorizontalReward + OrientationReward
                + VelocityReward + AngularReward + FuelReward + TimeReward
                + DescentReward + LateralVelocityReward;
            StepReward = raw * config.rewardScale;
            EpisodeReward += StepReward;

            previousDistance = distance;
            LastDistance = distance;
            previousFuel = fuel;
            return StepReward;
        }

        public void ApplyTerminal(string reason)
        {
            if (config == null)
            {
                return;
            }
            float raw = reason == "catch_validated" ? config.catchReward
                : reason == "crash" ? -config.crashPenalty
                : reason == "unsafe_tower_contact" ? -config.unsafePenalty
                : reason == "timeout" ? -config.timeoutPenalty
                : -config.missPenalty;
            TerminalReward = raw * config.rewardScale;
            EpisodeReward += TerminalReward;
        }

        private static Transform FindPin(Transform root, string name)
        {
            Transform direct = root.Find(name);
            if (direct != null)
            {
                return direct;
            }
            GameObject found = GameObject.Find(name);
            return found != null ? found.transform : null;
        }

        private Vector3 PinPosition()
        {
            if (positivePin != null && negativePin != null)
            {
                // The two catch pins straddle the booster centerline; use their
                // midpoint so the horizontal target matches the tower center.
                return (positivePin.position + negativePin.position) * 0.5f;
            }
            if (positivePin != null)
            {
                return positivePin.position;
            }
            if (negativePin != null)
            {
                return negativePin.position;
            }
            if (rocket != null)
            {
                return rocket.transform.position + rocket.transform.up * 66f;
            }
            return Vector3.zero;
        }
    }
}
