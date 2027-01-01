// UDP/JSON bridge between Python and the Unity simulation.
// One request -> one physics step -> one response. The listener runs on a
// background thread; all Unity API calls stay on the main thread.

using System;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using Newtonsoft.Json.Linq;
using UnityEngine;
using Chopstick.Catching;
using Chopstick.Environment;
using Chopstick.Physics;

namespace Chopstick.Communication
{
    [DefaultExecutionOrder(0)]
    public class ChopstickBridge : MonoBehaviour
    {
        public int port = 55001;
        public EpisodeConfig episodeConfig;

        private struct Incoming
        {
            public BridgeRequest request;
            // JsonUtility cannot express optional or unknown keys.
            public JToken resetOptions;
            public IPEndPoint endpoint;
        }

        private ChopstickSimulation simulation;
        private RocketPhysics rocket;
        private CatchValidator validator;
        private WindEnvironment wind;
        private RewardCalculator rewards;
        private ObservationBuilder observations;
        private ActionControlSource actions;

        private UdpClient listener;
        private UdpClient sender;
        private Thread listenerThread;
        private ConcurrentQueue<Incoming> queue;
        private int episodeSteps;
        private int episodeId;
        private bool terminalApplied;
        private volatile bool running;

        public int CurrentEpisode { get { return episodeId; } }
        public int CurrentStep { get { return episodeSteps; } }

        private void Awake()
        {
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = 240;
            simulation = FindFirstObjectByType<ChopstickSimulation>();
            if (simulation == null)
            {
                Debug.LogError("[Chopstick] bridge requires a ChopstickSimulation in the scene");
                enabled = false;
                return;
            }

            if (episodeConfig == null)
            {
                episodeConfig = ScriptableObject.CreateInstance<EpisodeConfig>();
            }

            simulation.EnableManualStepping();
            rocket = simulation.Rocket;
            validator = simulation.Validator;
            wind = simulation.Wind;

            rewards = gameObject.AddComponent<RewardCalculator>();
            rewards.Configure(episodeConfig, rocket, simulation.catchConfig.targetCenter);
            observations = gameObject.AddComponent<ObservationBuilder>();
            observations.Configure(
                episodeConfig, rocket, wind, validator,
                simulation.catchConfig.targetCenter, simulation.config.maxWindSpeed);

            actions = new ActionControlSource();
            simulation.SetControlSource(actions);

            queue = new ConcurrentQueue<Incoming>();
            listener = new UdpClient(port);
            sender = new UdpClient();
            running = true;
            listenerThread = new Thread(ListenLoop) { IsBackground = true };
            listenerThread.Start();
            Debug.Log("[Chopstick] bridge listening on UDP " + port);
        }

        private void Update()
        {
            if (queue == null)
            {
                return;
            }
            Incoming incoming;
            while (queue.TryDequeue(out incoming))
            {
                ProcessIncoming(incoming);
            }
        }

        private void ProcessIncoming(Incoming incoming)
        {
            if (!incoming.request.reset &&
                (incoming.request.episode_id != episodeId ||
                 incoming.request.step_index != episodeSteps))
            {
                Debug.LogWarning(
                    "[Chopstick] dropped stale action for episode " +
                    incoming.request.episode_id + " step " + incoming.request.step_index +
                    " (expected episode " + episodeId + " step " + episodeSteps + ")");
                return;
            }

            if (incoming.request.reset)
            {
                ResetOptions options = null;
                if (incoming.resetOptions != null)
                {
                    try
                    {
                        options = ResetOptions.Parse(incoming.resetOptions);
                        if (options.seed.HasValue && options.seed != incoming.request.seed)
                        {
                            throw new ArgumentException(
                                "options.seed: conflicts with the request seed");
                        }
                    }
                    catch (ArgumentException exception)
                    {
                        SendJson(
                            JsonUtility.ToJson(new BridgeError { error = exception.Message }),
                            incoming.endpoint);
                        return;
                    }
                }
                DoReset(incoming.request.episode_id, incoming.request.seed, options);
                SendResponse(new BridgeResponse
                {
                    episode_id = incoming.request.episode_id,
                    step_index = 0,
                    observation = observations.Build(),
                    reward = 0f,
                    terminated = false,
                    truncated = false,
                    info = BuildInfo(string.Empty),
                    reset_options_version = options != null ? ResetOptions.Version : 0,
                }, incoming.endpoint);
                return;
            }

            if (validator != null)
            {
                validator.SetArmClosed(
                    incoming.request.has_arm_command ? incoming.request.arm_closed : (bool?)null);
            }
            actions.SetAction(incoming.request.action);
            simulation.Step(Time.fixedDeltaTime);
            rewards.ComputeStep();
            episodeSteps++;

            bool caught = validator != null && validator.Success;
            bool unsafeContact = validator != null && validator.UnsafeContact;
            bool crashed = validator != null && validator.LastFailureReason == "crash";
            bool terminated = caught || unsafeContact || crashed;
            // Terminal events win at the time limit; Gymnasium requires the
            // terminated and truncated flags to be mutually exclusive.
            bool truncated = episodeSteps >= episodeConfig.maxEpisodeSteps && !terminated;
            string reason = caught ? "catch_validated"
                : unsafeContact ? "unsafe_tower_contact"
                : crashed ? "crash"
                : truncated ? "timeout" : string.Empty;

            if (reason.Length > 0 && !terminalApplied)
            {
                rewards.ApplyTerminal(reason);
                terminalApplied = true;
            }

            BridgeResponse response = new BridgeResponse
            {
                episode_id = incoming.request.episode_id,
                step_index = episodeSteps,
                observation = observations.Build(),
                reward = rewards.StepReward + (terminalApplied ? rewards.TerminalReward : 0f),
                terminated = terminated,
                truncated = truncated,
                info = BuildInfo(reason)
            };
            SendResponse(response, incoming.endpoint);
        }

        private void SendResponse(BridgeResponse response, IPEndPoint endpoint)
        {
            SendJson(JsonUtility.ToJson(response), endpoint);
        }

        private void SendJson(string json, IPEndPoint endpoint)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(json);
            sender.Send(bytes, bytes.Length, endpoint);
        }

        private BridgeInfo BuildInfo(string reason)
        {
            CatchResult result = validator != null ? validator.LastResult : new CatchResult();
            bool caught = validator != null && validator.Success;
            Rigidbody rocketBody = rocket != null ? rocket.GetComponent<Rigidbody>() : null;
            float liveSpeed = rocketBody != null ? rocketBody.linearVelocity.magnitude : 0f;
            float liveTilt = rocket != null
                ? Vector3.Angle(rocket.transform.up, Vector3.up) : 0f;
            return new BridgeInfo
            {
                catch_success = caught,
                position_error = caught ? result.positionError : rewards.LastDistance,
                relative_velocity = caught ? result.relativeVelocity : liveSpeed,
                orientation_error = caught ? result.orientationErrorDegrees : liveTilt,
                fuel_used = rocket.InitialFuel - rocket.FuelRemaining,
                observation_version = 2,
                termination_reason = reason,
                reward_progress = rewards.ProgressReward * rewards.Scale,
                reward_alignment = rewards.HorizontalReward * rewards.Scale,
                reward_orientation = rewards.OrientationReward * rewards.Scale,
                reward_velocity = rewards.VelocityReward * rewards.Scale,
                reward_angular = rewards.AngularReward * rewards.Scale,
                reward_fuel = rewards.FuelReward * rewards.Scale,
                reward_time = rewards.TimeReward * rewards.Scale,
                reward_descent = rewards.DescentReward * rewards.Scale,
                reward_lateral_velocity = rewards.LateralVelocityReward * rewards.Scale,
                reward_action = 0f,
                reward_terminal = rewards.TerminalReward,
                episode_reward = rewards.EpisodeReward
            };
        }

        private void DoReset(int requestEpisodeId, int seed, ResetOptions options)
        {
            episodeSteps = 0;
            terminalApplied = false;
            episodeId = requestEpisodeId;
            UnityEngine.Random.InitState(seed);
            if (wind != null)
            {
                wind.SetSeed(seed);
            }
            simulation.ResetEpisode(options);
            rewards.Reset();
            actions.Reset();
        }

        private void ListenLoop()
        {
            IPEndPoint remote = new IPEndPoint(IPAddress.Any, 0);
            while (running)
            {
                try
                {
                    byte[] data = listener.Receive(ref remote);
                    string json = Encoding.UTF8.GetString(data);
                    BridgeRequest request = JsonUtility.FromJson<BridgeRequest>(json);
                    if (request == null || request.action == null || request.action.Length < 8)
                    {
                        continue;
                    }
                    queue.Enqueue(new Incoming
                    {
                        request = request,
                        resetOptions = request.reset ? JObject.Parse(json)["reset_options"] : null,
                        endpoint = new IPEndPoint(remote.Address, remote.Port)
                    });
                }
                catch (SocketException)
                {
                    if (!running)
                    {
                        break;
                    }
                }
                catch (Exception exception)
                {
                    Debug.LogWarning("[Chopstick] malformed bridge packet: " + exception.Message);
                }
            }
        }

        private void OnDestroy()
        {
            running = false;
            if (listener != null)
            {
                listener.Close();
            }
            if (sender != null)
            {
                sender.Close();
            }
            if (listenerThread != null && listenerThread.IsAlive)
            {
                listenerThread.Join(200);
            }
        }
    }
}
