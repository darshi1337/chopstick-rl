// Procedural engine exhaust plume. Builds a pair of additive lathed meshes
// below the rocket nozzle and scales their length and brightness with throttle.

using UnityEngine;
using Chopstick.Physics;

namespace Chopstick.Environment
{
    public class RocketExhaustFlame : MonoBehaviour
    {
        private const int Sides = 16;
        private const int Rings = 7;

        private RocketPhysics rocket;
        private Rigidbody body;
        private Transform flameRoot;
        private Transform outerPlume;
        private Transform innerCore;
        private MeshRenderer outerRenderer;
        private MeshRenderer innerRenderer;
        private Material outerMaterial;
        private Material innerMaterial;
        private Light glow;
        private float currentThrottle;
        private bool configured;

        public void Configure(
            RocketPhysicsConfig config, RocketPhysics rocketPhysics, Rigidbody rocketBody)
        {
            rocket = rocketPhysics;
            body = rocketBody;

            flameRoot = new GameObject("Exhaust Plume").transform;
            flameRoot.SetParent(transform, false);
            flameRoot.localPosition = new Vector3(
                0f, -config.engineOffsetBelowOrigin, 0f);
            flameRoot.localRotation = Quaternion.identity;

            Shader shader = Shader.Find("Chopstick/ExhaustFlame");
            if (shader == null)
            {
                shader = Shader.Find("Sprites/Default");
            }

            outerPlume = CreateLayer(
                "Outer", shader,
                BuildPlumeMesh(
                    36f, 3.6f, 6.4f,
                    new Color(1f, 0.72f, 0.26f, 0.88f),
                    new Color(1f, 0.34f, 0.07f, 0.62f),
                    new Color(0.50f, 0.04f, 0.01f, 0f)),
                out outerRenderer, out outerMaterial);

            innerCore = CreateLayer(
                "Core", shader,
                BuildPlumeMesh(
                    21f, 2.1f, 3.4f,
                    new Color(1f, 0.98f, 0.84f, 0.98f),
                    new Color(1f, 0.76f, 0.30f, 0.72f),
                    new Color(1f, 0.20f, 0.04f, 0f)),
                out innerRenderer, out innerMaterial);

            GameObject glowObject = new GameObject("Engine Glow");
            glowObject.transform.SetParent(flameRoot, false);
            glowObject.transform.localPosition = new Vector3(0f, 1.5f, 0f);
            glow = glowObject.AddComponent<Light>();
            glow.type = LightType.Point;
            glow.color = new Color(1f, 0.56f, 0.22f);
            glow.range = 65f;
            glow.intensity = 0f;
            glow.shadows = LightShadows.None;
            glow.enabled = false;

            configured = true;
            ApplyVisual(0f);
        }

        public void ResetFlame()
        {
            currentThrottle = 0f;
            if (configured)
            {
                ApplyVisual(0f);
            }
        }

        private void Update()
        {
            if (!configured)
            {
                return;
            }
            float target = 0f;
            if (rocket != null && rocket.EngineRunning && rocket.ActualThrottle > 0.001f)
            {
                target = Mathf.Clamp01(rocket.ActualThrottle);
            }
            if (body != null && body.isKinematic)
            {
                target = 0f;
            }
            currentThrottle = Mathf.MoveTowards(
                currentThrottle, target, Time.deltaTime * 4.5f);

            float now = Time.time;
            float lengthFlicker = 0.88f + 0.12f * Mathf.PerlinNoise(now * 17f, 0.37f);
            float widthFlicker = 0.92f + 0.08f * Mathf.PerlinNoise(now * 23f, 4.11f);
            float lengthScale = Mathf.Sqrt(currentThrottle) * lengthFlicker;
            float widthScale = (0.5f + 0.5f * currentThrottle) * widthFlicker;

            outerPlume.localScale = new Vector3(widthScale, lengthScale, widthScale);
            innerCore.localScale = new Vector3(
                widthScale * 0.92f,
                lengthScale * (0.94f + 0.06f * lengthFlicker),
                widthScale * 0.92f);

            if (outerMaterial != null)
            {
                outerMaterial.SetFloat("_Intensity", 1.05f + 0.15f * lengthFlicker);
            }
            if (innerMaterial != null)
            {
                innerMaterial.SetFloat("_Intensity", 1.18f + 0.18f * widthFlicker);
            }
            if (glow != null)
            {
                glow.intensity = 3.2f * currentThrottle * lengthFlicker;
            }

            bool visible = currentThrottle > 0.015f;
            outerRenderer.enabled = visible;
            innerRenderer.enabled = visible;
            if (glow != null)
            {
                glow.enabled = visible;
            }
        }

        private void ApplyVisual(float throttle)
        {
            bool visible = throttle > 0.015f;
            outerRenderer.enabled = visible;
            innerRenderer.enabled = visible;
            if (glow != null)
            {
                glow.enabled = false;
            }
            if (!visible)
            {
                return;
            }
            float widthScale = 0.5f + 0.5f * throttle;
            float lengthScale = Mathf.Sqrt(throttle);
            outerPlume.localScale = new Vector3(widthScale, lengthScale, widthScale);
            innerCore.localScale = new Vector3(
                widthScale * 0.92f, lengthScale * 0.94f, widthScale * 0.92f);
        }

        private Transform CreateLayer(
            string layerName, Shader shader, Mesh mesh,
            out MeshRenderer renderer, out Material material)
        {
            GameObject layer = new GameObject(layerName);
            layer.transform.SetParent(flameRoot, false);
            MeshFilter filter = layer.AddComponent<MeshFilter>();
            filter.sharedMesh = mesh;
            renderer = layer.AddComponent<MeshRenderer>();
            material = new Material(shader);
            material.name = "Exhaust" + layerName;
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            renderer.receiveShadows = false;
            renderer.lightProbeUsage = UnityEngine.Rendering.LightProbeUsage.Off;
            renderer.reflectionProbeUsage = UnityEngine.Rendering.ReflectionProbeUsage.Off;
            renderer.enabled = false;
            return layer.transform;
        }

        private static Mesh BuildPlumeMesh(
            float length, float nozzleRadius, float bellyRadius,
            Color nozzleColor, Color midColor, Color tipColor)
        {
            int ringCount = Rings + 1;
            Vector3[] vertices = new Vector3[ringCount * Sides];
            Color[] colors = new Color[vertices.Length];
            int[] triangles = new int[Rings * Sides * 6];

            for (int ring = 0; ring < ringCount; ring++)
            {
                float t = (float)ring / Rings;
                float radius;
                if (t < 0.22f)
                {
                    float blend = Mathf.SmoothStep(0f, 1f, t / 0.22f);
                    radius = Mathf.Lerp(nozzleRadius, bellyRadius, blend);
                }
                else
                {
                    float taper = (t - 0.22f) / 0.78f;
                    radius = bellyRadius * Mathf.Pow(Mathf.Max(0f, 1f - taper), 0.85f);
                }

                Color color = t < 0.34f
                    ? Color.Lerp(nozzleColor, midColor, t / 0.34f)
                    : Color.Lerp(midColor, tipColor, (t - 0.34f) / 0.66f);

                for (int side = 0; side < Sides; side++)
                {
                    float angle = (float)side / Sides * Mathf.PI * 2f;
                    int index = ring * Sides + side;
                    vertices[index] = new Vector3(
                        Mathf.Cos(angle) * radius,
                        -t * length,
                        Mathf.Sin(angle) * radius);
                    colors[index] = color;
                }
            }

            int triangleIndex = 0;
            for (int ring = 0; ring < Rings; ring++)
            {
                for (int side = 0; side < Sides; side++)
                {
                    int next = (side + 1) % Sides;
                    int a = ring * Sides + side;
                    int b = ring * Sides + next;
                    int c = (ring + 1) * Sides + side;
                    int d = (ring + 1) * Sides + next;
                    triangles[triangleIndex++] = a;
                    triangles[triangleIndex++] = c;
                    triangles[triangleIndex++] = b;
                    triangles[triangleIndex++] = b;
                    triangles[triangleIndex++] = c;
                    triangles[triangleIndex++] = d;
                }
            }

            Mesh mesh = new Mesh();
            mesh.name = "ExhaustPlumeMesh";
            mesh.vertices = vertices;
            mesh.colors = colors;
            mesh.triangles = triangles;
            mesh.RecalculateBounds();
            return mesh;
        }
    }
}
