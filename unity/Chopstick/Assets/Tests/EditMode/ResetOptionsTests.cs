using System;
using System.IO;
using Newtonsoft.Json.Linq;
using NUnit.Framework;
using UnityEngine;
using Chopstick.Environment;
using Chopstick.Physics;

namespace Chopstick.Tests.EditMode
{
    public class ResetOptionsTests
    {
        private static JObject Fixtures()
        {
            return JObject.Parse(File.ReadAllText(Path.Combine(
                Application.dataPath, "../../../contracts/reset_options.json")));
        }

        [Test]
        public void Parse_MatchesSharedValidCases()
        {
            foreach (JToken item in Fixtures()["valid"])
            {
                ResetOptions result = ResetOptions.Parse(item["options"]);
                JToken initial = item["resolved"]["initial_state"];
                JToken wind = item["resolved"]["wind"];
                string name = (string)item["name"];
                AssertVector(initial["position"], result.position, name);
                AssertVector(initial["velocity"], result.velocity, name);
                Assert.AreEqual((float?)initial["tilt_degrees"], result.tiltDegrees, name);
                Assert.AreEqual((float?)initial["fuel_fraction"], result.fuelFraction, name);
                Assert.AreEqual((float?)wind["max_speed"], result.windMaxSpeed, name);
                Assert.AreEqual((float?)wind["gust_rate"], result.windGustRate, name);
            }
        }

        [Test]
        public void Parse_NamesTheBadFieldForSharedInvalidCases()
        {
            foreach (JToken item in Fixtures()["invalid"])
            {
                ArgumentException error = Assert.Throws<ArgumentException>(
                    () => ResetOptions.Parse(item["options"]), (string)item["name"]);
                StringAssert.StartsWith((string)item["path"] + ":", error.Message);
            }
        }

        [TestCase("NaN")]
        [TestCase("Infinity")]
        public void Parse_RejectsNonFiniteNumbers(string literal)
        {
            JToken options = JToken.Parse(
                "{\"version\":1,\"wind\":{\"max_speed\":" + literal + "}}");
            Assert.Throws<ArgumentException>(() => ResetOptions.Parse(options));
        }

        [Test]
        public void Overrides_ApplyToRocketAndWindWithoutEditingTheConfig()
        {
            GameObject root = new GameObject("ResetTestRoot");
            RocketPhysicsConfig config = ScriptableObject.CreateInstance<RocketPhysicsConfig>();
            try
            {
                root.AddComponent<Rigidbody>();
                RocketPhysics rocket = root.AddComponent<RocketPhysics>();
                WindEnvironment wind = root.AddComponent<WindEnvironment>();
                wind.Configure(config);
                rocket.Configure(config, wind);

                wind.SetOverrides(0f, null);
                rocket.ResetTo(
                    config.initialPosition, Quaternion.identity,
                    new Vector3(0f, -20f, 0f), 0.5f);

                Assert.AreEqual(Vector3.zero, wind.Sample(1f));
                Assert.AreEqual(0.5f, rocket.FuelFraction, 1e-5f);
                Assert.AreEqual(rocket.FuelRemaining, rocket.InitialFuel);
                Assert.AreEqual(-20f, root.GetComponent<Rigidbody>().linearVelocity.y, 1e-4f);
                Assert.Greater(rocket.DynamicPressure, 0f);
                Assert.AreEqual(12f, config.maxWindSpeed);

                rocket.ResetTo(config.initialPosition, Quaternion.identity);
                Assert.AreEqual(1f, rocket.FuelFraction, 1e-5f);
                Assert.AreEqual(0f, rocket.DynamicPressure);
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(root);
                UnityEngine.Object.DestroyImmediate(config);
            }
        }

        private static void AssertVector(JToken expected, Vector3? actual, string name)
        {
            if (expected == null)
            {
                Assert.IsNull(actual, name);
                return;
            }
            Assert.AreEqual(
                new Vector3((float)expected[0], (float)expected[1], (float)expected[2]),
                actual.Value, name);
        }
    }
}
