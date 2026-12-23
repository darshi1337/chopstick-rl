// On-screen flight and catch telemetry for the live Game view.
// Press H during Play mode to hide or show the overlay.

using System.Globalization;
using UnityEngine;
using UnityEngine.SceneManagement;
using Chopstick.Catching;
using Chopstick.Communication;
using Chopstick.Physics;

namespace Chopstick.Environment
{
    [DefaultExecutionOrder(1000)]
    public class TelemetryHud : MonoBehaviour
    {
        private static readonly Color PanelColor = new Color(0.03f, 0.05f, 0.08f, 0.82f);
        private static readonly Color HeaderColor = new Color(0.06f, 0.24f, 0.34f, 0.94f);
        private static readonly Color RowBandColor = new Color(1f, 1f, 1f, 0.035f);
        private static readonly Color BorderColor = new Color(0.30f, 0.52f, 0.65f, 0.55f);
        private static readonly Color AccentColor = new Color(0.25f, 0.85f, 1f, 1f);
        private static readonly Color LabelColor = new Color(0.70f, 0.80f, 0.88f, 1f);
        private static readonly Color ValueColor = new Color(0.97f, 0.99f, 1f, 1f);
        private static readonly Color GoodColor = new Color(0.35f, 0.95f, 0.56f, 1f);
        private static readonly Color WarnColor = new Color(1f, 0.78f, 0.25f, 1f);
        private static readonly Color BadColor = new Color(1f, 0.38f, 0.36f, 1f);

        private ChopstickSimulation simulation;
        private ChopstickBridge bridge;
        private RocketPhysics rocket;
        private CatchValidator validator;
        private CatchConfig catchConfig;
        private Rigidbody body;
        private Transform catchPin;

        private bool visible = true;
        private float styleScale = -1f;
        private GUIStyle headerStyle;
        private GUIStyle labelStyle;
        private GUIStyle valueStyle;
        private GUIStyle smallStyle;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Bootstrap()
        {
            if (FindFirstObjectByType<TelemetryHud>() != null)
            {
                return;
            }
            GameObject host = new GameObject("Chopstick Telemetry HUD");
            host.AddComponent<TelemetryHud>();
        }

        private void Awake()
        {
            ResolveReferences();
        }

        private void Update()
        {
            if (Input.GetKeyDown(KeyCode.H))
            {
                visible = !visible;
            }
            ResolveReferences();
        }

        private void ResolveReferences()
        {
            if (simulation == null)
            {
                simulation = FindFirstObjectByType<ChopstickSimulation>();
            }
            if (simulation == null)
            {
                return;
            }
            if (bridge == null)
            {
                bridge = simulation.GetComponent<ChopstickBridge>();
            }
            if (rocket == null)
            {
                rocket = simulation.Rocket;
            }
            if (validator == null)
            {
                validator = simulation.Validator;
            }
            if (catchConfig == null)
            {
                catchConfig = simulation.catchConfig;
            }
            if (rocket != null && body == null)
            {
                body = rocket.GetComponent<Rigidbody>();
            }
            if (catchPin == null && catchConfig != null)
            {
                catchPin = FindTransformByName(catchConfig.positivePinName);
            }
        }

        private static Transform FindTransformByName(string name)
        {
            if (string.IsNullOrEmpty(name))
            {
                return null;
            }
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

        private void OnGUI()
        {
            if (!visible || Event.current.type != EventType.Repaint)
            {
                return;
            }
            ResolveReferences();
            if (simulation == null || rocket == null)
            {
                return;
            }

            float s = Mathf.Clamp(
                Mathf.Min(Screen.width / 860f, Screen.height / 540f), 0.84f, 1.6f);
            EnsureStyles(s);

            float margin = 14f * s;
            float top = 12f * s;
            float headerHeight = 27f * s;
            float rowHeight = 18f * s;
            float gap = 12f * s;
            float leftWidth = 306f * s;
            float rightWidth = 254f * s;

            const int leftRows = 17;
            const int rightRows = 10;
            Rect leftRect = new Rect(
                margin, top, leftWidth, headerHeight + leftRows * rowHeight + 8f * s);
            float rightX = Screen.width - margin - rightWidth;
            if (rightX < leftRect.xMax + 8f * s)
            {
                rightX = leftRect.xMax + gap;
            }
            Rect rightRect = new Rect(
                rightX, top, rightWidth,
                headerHeight + rightRows * rowHeight + 8f * s);

            Vector3 position = rocket.transform.position;
            Vector3 velocity = body != null ? body.linearVelocity : Vector3.zero;
            float speed = velocity.magnitude;
            float verticalSpeed = velocity.y;
            float horizontalSpeed = Mathf.Sqrt(
                velocity.x * velocity.x + velocity.z * velocity.z);
            float angularRate = body != null
                ? body.angularVelocity.magnitude * Mathf.Rad2Deg : 0f;
            float altitude = Mathf.Max(0f, position.y);
            Vector3 target = catchConfig != null
                ? catchConfig.targetCenter : new Vector3(18f, 74f, 0f);
            float targetHeight = target.y;
            Vector3 pinPosition = catchPin != null ? catchPin.position : position;
            float pinAltitude = Mathf.Max(0f, pinPosition.y);
            float pinToTarget = Vector3.Distance(pinPosition, target);
            Vector3 up = rocket.transform.up;
            float tilt = Vector3.Angle(up, Vector3.up);
            float leanX = Mathf.Atan2(up.x, Mathf.Max(0.0001f, up.y)) * Mathf.Rad2Deg;
            float leanZ = Mathf.Atan2(up.z, Mathf.Max(0.0001f, up.y)) * Mathf.Rad2Deg;
            float throttlePercent = rocket.ActualThrottle * 100f;
            float thrustMegaNewtons = rocket.LastThrustForce.magnitude / 1000000f;
            float fuelPercent = rocket.FuelFraction * 100f;
            float mass = body != null ? body.mass : 0f;
            float dynamicPressureKpa = rocket.DynamicPressure / 1000f;
            float windSpeed = rocket.CurrentWind.magnitude;
            float maxFinDegrees = simulation.config != null ? simulation.config.maxFinDegrees : 20f;
            float finPitch = rocket.FinPitchNormalized * maxFinDegrees;
            float finYaw = rocket.FinYawNormalized * maxFinDegrees;

            float catchTiltLimit = catchConfig != null ? catchConfig.maxTiltDegrees : 0f;
            float catchSpeedLimit = catchConfig != null ? catchConfig.maxCatchSpeed : 0f;
            float catchAngularLimit = catchConfig != null
                ? catchConfig.maxAngularSpeedDegrees : 0f;

            DrawPanel(leftRect, headerHeight, s, "CHOPSTICK TELEMETRY", "H : hide");
            DrawPanel(rightRect, headerHeight, s, "CATCH GATE", EpisodeLabel());
            DrawDivider(leftRect, headerHeight, s);
            DrawDivider(rightRect, headerHeight, s);

            int leftRow = 0;
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "DIST FROM GROUND", F(altitude, "0.0") + " m", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "CATCH PIN / TARGET ALT", F(pinAltitude, "0.0") + " / " +
                F(targetHeight, "0.0") + " m", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "PIN TO TARGET (3D)", F(pinToTarget, "0.0") + " m", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "SPEED", F(speed, "0.0") + " m/s", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "VERTICAL SPEED", Signed(verticalSpeed, "0.0") + " m/s",
                verticalSpeed <= 0.1f ? ValueColor : WarnColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "HORIZONTAL SPEED", F(horizontalSpeed, "0.0") + " m/s", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "TILT FROM VERTICAL", F(tilt, "0.0") + " deg",
                TiltColor(tilt, catchTiltLimit));
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "LEAN X / Z", Signed(leanX, "+0.0;-0.0") + " / " +
                Signed(leanZ, "+0.0;-0.0") + " deg", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "ANGULAR RATE", F(angularRate, "0.0") + " deg/s",
                angularRate <= catchAngularLimit ? ValueColor : WarnColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "THROTTLE", F(throttlePercent, "0") + "%  " +
                (rocket.EngineRunning ? "ENGINE ON" : "ENGINE OFF"),
                rocket.EngineRunning ? GoodColor : LabelColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "THRUST", F(thrustMegaNewtons, "0.00") + " MN", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "GIMBAL X / Z", Signed(rocket.GimbalXDegrees, "+0.0;-0.0") + " / " +
                Signed(rocket.GimbalZDegrees, "+0.0;-0.0") + " deg", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "FINS PITCH / YAW", Signed(finPitch, "+0.0;-0.0") + " / " +
                Signed(finYaw, "+0.0;-0.0") + " deg", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "FUEL", F(fuelPercent, "0.0") + "%  (" +
                F(rocket.FuelRemaining, "0") + " kg)",
                FuelColor(fuelPercent));
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "MASS", F(mass, "0") + " kg", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "DYN PRESSURE", F(dynamicPressureKpa, "0.00") + " kPa", ValueColor);
            Row(leftRect, headerHeight, rowHeight, s, leftRow++,
                "WIND", F(windSpeed, "0.0") + " m/s", ValueColor);

            bool hasMetrics = validator != null && validator.HasAlignmentMetrics;
            float tipDistance = validator != null ? validator.CatchTipDistance : 0f;
            float verticalError = validator != null ? validator.CatchVerticalError : 0f;
            float horizontalError = validator != null ? validator.CatchHorizontalError : 0f;
            float catchTilt = validator != null ? validator.CatchTiltDegrees : 0f;
            float catchSpeed = validator != null ? validator.CatchSpeed : 0f;
            float catchAngular = validator != null
                ? validator.CatchAngularSpeedDegrees : 0f;
            float[] arms = validator != null
                ? validator.GetArmState() : new[] { 1f, 1f, 0f, 0f, 0f, 0f };
            float armOpenLeft = Mathf.Abs(arms[0]) * 100f;
            float armOpenRight = Mathf.Abs(arms[1]) * 100f;
            bool armEngagedLeft = arms[2] > 0.5f;
            bool armEngagedRight = arms[3] > 0.5f;
            float dwell = validator != null ? validator.DwellSeconds : 0f;
            float minDwell = catchConfig != null ? catchConfig.minDwellSeconds : 0f;
            string status;
            Color statusColor = Status(out status);

            int rightRow = 0;
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "STATUS", status, statusColor);
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "TIP DISTANCE", Metric(tipDistance, hasMetrics, "0.0") + " / " +
                F(catchConfig != null ? catchConfig.tipDistanceTolerance : 0f, "0.0") + " m",
                hasMetrics ? LimitColor(tipDistance,
                    catchConfig != null ? catchConfig.tipDistanceTolerance : 0f) : LabelColor);
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "VERTICAL ERROR", Metric(verticalError, hasMetrics, "0.0") + " / " +
                F(catchConfig != null ? catchConfig.verticalTolerance : 0f, "0.0") + " m",
                hasMetrics ? LimitColor(verticalError,
                    catchConfig != null ? catchConfig.verticalTolerance : 0f) : LabelColor);
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "HORIZONTAL ERR", Metric(horizontalError, hasMetrics, "0.0") + " / " +
                F(catchConfig != null ? catchConfig.horizontalTolerance : 0f, "0.0") + " m",
                hasMetrics ? LimitColor(horizontalError,
                    catchConfig != null ? catchConfig.horizontalTolerance : 0f) : LabelColor);
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "TILT", Metric(catchTilt, hasMetrics, "0.0") + " / " +
                F(catchTiltLimit, "0.0") + " deg",
                hasMetrics ? LimitColor(catchTilt, catchTiltLimit) : LabelColor);
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "SPEED", Metric(catchSpeed, hasMetrics, "0.0") + " / " +
                F(catchSpeedLimit, "0.0") + " m/s",
                hasMetrics ? LimitColor(catchSpeed, catchSpeedLimit) : LabelColor);
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "ANGULAR", Metric(catchAngular, hasMetrics, "0.0") + " / " +
                F(catchAngularLimit, "0.0") + " deg/s",
                hasMetrics ? LimitColor(catchAngular, catchAngularLimit) : LabelColor);
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "ARMS OPEN L / R", F(armOpenLeft, "0") + "% / " +
                F(armOpenRight, "0") + "%", ValueColor);
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "ARMS ENGAGED", (armEngagedLeft ? "YES" : "NO") + " / " +
                (armEngagedRight ? "YES" : "NO"),
                armEngagedLeft && armEngagedRight ? GoodColor : ValueColor);
            Row(rightRect, headerHeight, rowHeight, s, rightRow++,
                "DWELL", F(dwell, "0.00") + " / " + F(minDwell, "0.00") + " s",
                dwell > 0f ? GoodColor : ValueColor);
        }

        private Color Status(out string status)
        {
            if (validator != null && validator.Success)
            {
                status = "CAUGHT";
                return GoodColor;
            }
            if (validator != null && validator.UnsafeContact)
            {
                status = "UNSAFE CONTACT";
                return BadColor;
            }
            if (validator != null && validator.LastFailureReason == "crash")
            {
                status = "CRASH";
                return BadColor;
            }
            if (validator == null || catchConfig == null || rocket == null)
            {
                status = "NO DATA";
                return LabelColor;
            }

            float distance = Vector3.Distance(
                rocket.transform.position, catchConfig.targetCenter);
            if (!validator.HasAlignmentMetrics)
            {
                status = distance < 40f ? "FINAL APPROACH" : "INBOUND";
                return distance < 40f ? AccentColor : ValueColor;
            }

            bool aligned =
                validator.CatchTipDistance <= catchConfig.tipDistanceTolerance &&
                validator.CatchVerticalError <= catchConfig.verticalTolerance &&
                validator.CatchHorizontalError <= catchConfig.horizontalTolerance;
            bool safe =
                validator.CatchTiltDegrees <= catchConfig.maxTiltDegrees &&
                validator.CatchSpeed <= catchConfig.maxCatchSpeed &&
                validator.CatchAngularSpeedDegrees <= catchConfig.maxAngularSpeedDegrees;
            bool engaged = validator.GetArmState()[2] > 0.5f &&
                validator.GetArmState()[3] > 0.5f;

            if (aligned && safe && engaged)
            {
                status = "CATCH READY";
                return GoodColor;
            }
            if (aligned && safe)
            {
                status = "ARMS CLOSING";
                return WarnColor;
            }
            if (aligned)
            {
                status = "ALIGN / UNSAFE";
                return WarnColor;
            }
            if (distance < 40f)
            {
                status = "FINAL APPROACH";
                return AccentColor;
            }
            status = "INBOUND";
            return ValueColor;
        }

        private string EpisodeLabel()
        {
            if (bridge == null)
            {
                return "EP --  STEP --";
            }
            return "EP " + bridge.CurrentEpisode + "  STEP " + bridge.CurrentStep;
        }

        private static Color TiltColor(float tilt, float limit)
        {
            if (limit <= 0f)
            {
                return ValueColor;
            }
            if (tilt <= limit)
            {
                return GoodColor;
            }
            if (tilt <= limit * 2f)
            {
                return WarnColor;
            }
            return BadColor;
        }

        private static Color FuelColor(float percent)
        {
            if (percent > 40f)
            {
                return GoodColor;
            }
            if (percent > 20f)
            {
                return WarnColor;
            }
            return BadColor;
        }

        private static Color LimitColor(float value, float limit)
        {
            if (limit <= 0f)
            {
                return ValueColor;
            }
            if (value <= limit)
            {
                return GoodColor;
            }
            if (value <= limit * 2f)
            {
                return WarnColor;
            }
            return BadColor;
        }

        private void EnsureStyles(float scale)
        {
            if (labelStyle != null && Mathf.Abs(scale - styleScale) < 0.01f)
            {
                return;
            }
            styleScale = scale;
            int labelSize = Mathf.Max(10, Mathf.RoundToInt(12.5f * scale));
            int valueSize = Mathf.Max(10, Mathf.RoundToInt(13f * scale));
            int headerSize = Mathf.Max(11, Mathf.RoundToInt(13.5f * scale));
            int smallSize = Mathf.Max(9, Mathf.RoundToInt(10.5f * scale));

            labelStyle = MakeStyle(labelSize, FontStyle.Normal, TextAnchor.MiddleLeft);
            valueStyle = MakeStyle(valueSize, FontStyle.Bold, TextAnchor.MiddleRight);
            headerStyle = MakeStyle(headerSize, FontStyle.Bold, TextAnchor.MiddleLeft);
            smallStyle = MakeStyle(smallSize, FontStyle.Normal, TextAnchor.MiddleRight);
        }

        private static GUIStyle MakeStyle(int fontSize, FontStyle fontStyle, TextAnchor anchor)
        {
            GUIStyle style = new GUIStyle(GUI.skin.label);
            style.fontSize = fontSize;
            style.fontStyle = fontStyle;
            style.alignment = anchor;
            style.wordWrap = false;
            style.clipping = TextClipping.Clip;
            style.richText = false;
            style.padding = new RectOffset(0, 0, 0, 0);
            style.margin = new RectOffset(0, 0, 0, 0);
            return style;
        }

        private void DrawPanel(
            Rect rect, float headerHeight, float scale, string title, string caption)
        {
            Fill(rect, PanelColor);
            Fill(new Rect(rect.x, rect.y, rect.width, headerHeight), HeaderColor);
            Fill(new Rect(rect.x, rect.y, 3f * scale, rect.height), AccentColor);
            Fill(new Rect(rect.x, rect.y, rect.width, 1f * scale), BorderColor);
            Fill(new Rect(rect.x, rect.yMax - 1f * scale, rect.width, 1f * scale), BorderColor);
            Fill(new Rect(rect.xMax - 1f * scale, rect.y, 1f * scale, rect.height), BorderColor);

            float pad = 9f * scale;
            SetColor(headerStyle, ValueColor);
            GUI.Label(
                new Rect(rect.x + pad, rect.y, rect.width - pad * 2f, headerHeight),
                title, headerStyle);
            SetColor(smallStyle, LabelColor);
            GUI.Label(
                new Rect(rect.x + pad, rect.y, rect.width - pad * 2f, headerHeight),
                caption, smallStyle);
        }

        private void DrawDivider(Rect rect, float headerHeight, float scale)
        {
            Fill(
                new Rect(rect.x, rect.y + headerHeight, rect.width, 1f * scale),
                BorderColor);
        }

        private void Row(
            Rect panel, float headerHeight, float rowHeight, float scale, int index,
            string label, string value, Color valueColor)
        {
            float pad = 9f * scale;
            float y = panel.y + headerHeight + 4f * scale + index * rowHeight;
            if ((index & 1) == 1)
            {
                Fill(new Rect(panel.x + 3f * scale, y, panel.width - 4f * scale, rowHeight),
                    RowBandColor);
            }
            float labelWidth = panel.width * 0.53f;
            float valueWidth = panel.width - labelWidth - pad * 2f;
            SetColor(labelStyle, LabelColor);
            GUI.Label(
                new Rect(panel.x + pad, y, labelWidth, rowHeight), label, labelStyle);
            SetColor(valueStyle, valueColor);
            GUI.Label(
                new Rect(panel.x + pad + labelWidth, y, valueWidth, rowHeight),
                value, valueStyle);
        }

        private static void Fill(Rect rect, Color color)
        {
            Color previous = GUI.color;
            GUI.color = color;
            GUI.DrawTexture(rect, Texture2D.whiteTexture);
            GUI.color = previous;
        }

        private static void SetColor(GUIStyle style, Color color)
        {
            style.normal.textColor = color;
        }

        private static string F(float value, string format)
        {
            return value.ToString(format, CultureInfo.InvariantCulture);
        }

        private static string Signed(float value, string format)
        {
            return value.ToString(format, CultureInfo.InvariantCulture);
        }

        private static string Metric(float value, bool valid, string format)
        {
            return valid ? F(value, format) : "--";
        }
    }
}
