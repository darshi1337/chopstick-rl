// Version 1 of the per-episode reset options. Mirrors
// python/chopstick_rl/environment/reset_options.py; both are tested against
// contracts/reset_options.json.

using System;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace Chopstick.Environment
{
    public class ResetOptions
    {
        public const int Version = 1;

        public Vector3? position;
        public Vector3? velocity;
        public float? tiltDegrees;
        public float? fuelFraction;
        public float? windMaxSpeed;
        public float? windGustRate;
        public int? seed;

        /// <summary>
        /// Validate the request's options and expand the preset. Throws
        /// ArgumentException whose message starts with the path of the bad field.
        /// </summary>
        public static ResetOptions Parse(JToken token)
        {
            JObject options = AsObject("options", token,
                "version", "preset", "seed", "initial_state", "wind");
            ResetOptions result = new ResetOptions();
            if (options.Count == 0)
            {
                return result;
            }
            if (options["version"] == null)
            {
                Fail("options.version", "required");
            }
            Integer("options.version", options["version"], Version, Version);
            if (options["seed"] != null)
            {
                result.seed = Integer("options.seed", options["seed"], 0, int.MaxValue);
            }
            if (options["preset"] != null)
            {
                result.ApplyPreset(options["preset"]);
            }

            if (options["initial_state"] != null)
            {
                JObject initial = AsObject("options.initial_state", options["initial_state"],
                    "position", "velocity", "tilt_degrees", "fuel_fraction");
                foreach (JProperty field in initial.Properties())
                {
                    string path = "options.initial_state." + field.Name;
                    switch (field.Name)
                    {
                        case "position":
                            result.position = Vector(path, field.Value,
                                new Vector3(-500f, 10f, -500f), new Vector3(500f, 2000f, 500f));
                            break;
                        case "velocity":
                            result.velocity = Vector(path, field.Value,
                                Vector3.one * -150f, Vector3.one * 150f);
                            break;
                        case "tilt_degrees":
                            result.tiltDegrees = Number(path, field.Value, 0f, 45f);
                            break;
                        default:
                            result.fuelFraction = Number(path, field.Value, 0f, 1f);
                            break;
                    }
                }
            }

            if (options["wind"] != null)
            {
                JObject wind = AsObject("options.wind", options["wind"],
                    "max_speed", "gust_rate");
                if (wind["max_speed"] != null)
                {
                    result.windMaxSpeed = Number(
                        "options.wind.max_speed", wind["max_speed"], 0f, 50f);
                }
                if (wind["gust_rate"] != null)
                {
                    result.windGustRate = Number(
                        "options.wind.gust_rate", wind["gust_rate"], 0f, 1f);
                }
            }
            return result;
        }

        // "nominal" keeps the configured defaults.
        private void ApplyPreset(JToken token)
        {
            string name = token.Type == JTokenType.String ? (string)token : null;
            switch (name)
            {
                case "easy":
                    position = new Vector3(18f, 300f, 0f);
                    tiltDegrees = 0f;
                    windMaxSpeed = 0f;
                    break;
                case "nominal":
                    break;
                case "hard":
                    position = new Vector3(30f, 600f, 10f);
                    tiltDegrees = 8f;
                    windMaxSpeed = 18f;
                    break;
                default:
                    Fail("options.preset", "expected one of easy, nominal, hard");
                    break;
            }
        }

        private static void Fail(string path, string message)
        {
            throw new ArgumentException(path + ": " + message);
        }

        private static JObject AsObject(string path, JToken token, params string[] keys)
        {
            JObject value = token as JObject;
            if (value == null)
            {
                Fail(path, "expected an object");
            }
            foreach (JProperty property in value.Properties())
            {
                if (Array.IndexOf(keys, property.Name) < 0)
                {
                    Fail(path + "." + property.Name, "unknown key");
                }
            }
            return value;
        }

        private static float Number(string path, JToken token, float low, float high)
        {
            bool numeric = token.Type == JTokenType.Integer || token.Type == JTokenType.Float;
            double value = numeric ? token.ToObject<double>() : double.NaN;
            // Written so that NaN fails too.
            if (!(value >= low && value <= high))
            {
                Fail(path, "expected a number in [" + low + ", " + high + "]");
            }
            return (float)value;
        }

        private static int Integer(string path, JToken token, int low, int high)
        {
            double value = token.Type == JTokenType.Integer
                ? token.ToObject<double>() : double.NaN;
            if (!(value >= low && value <= high))
            {
                Fail(path, "expected an integer in [" + low + ", " + high + "]");
            }
            return (int)value;
        }

        private static Vector3 Vector(string path, JToken token, Vector3 low, Vector3 high)
        {
            JArray items = token as JArray;
            if (items == null || items.Count != 3)
            {
                Fail(path, "expected an array of 3 numbers");
            }
            return new Vector3(
                Number(path + "[0]", items[0], low.x, high.x),
                Number(path + "[1]", items[1], low.y, high.y),
                Number(path + "[2]", items[2], low.z, high.z));
        }
    }
}
