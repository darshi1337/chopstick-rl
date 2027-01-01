// Serializable message schema for the UDP JSON bridge. Field names match
// python/chopstick_rl/environment/unity_bridge.py exactly.

namespace Chopstick.Communication
{
    [System.Serializable]
    public class BridgeError
    {
        public string error;
    }

    [System.Serializable]
    public class BridgeRequest
    {
        public int episode_id;
        public int step_index;
        public float[] action;
        public bool reset;
        public int seed;
        public bool has_arm_command;
        public bool arm_closed;
    }

    [System.Serializable]
    public class BridgeInfo
    {
        public bool catch_success;
        public float position_error;
        public float relative_velocity;
        public float orientation_error;
        public float fuel_used;
        public int observation_version;
        public string termination_reason;
        public float reward_progress;
        public float reward_alignment;
        public float reward_orientation;
        public float reward_velocity;
        public float reward_angular;
        public float reward_fuel;
        public float reward_time;
        public float reward_descent;
        public float reward_lateral_velocity;
        public float reward_action;
        public float reward_terminal;
        public float episode_reward;
    }

    [System.Serializable]
    public class BridgeResponse
    {
        public int episode_id;
        public int step_index;
        public float[] observation;
        public float reward;
        public bool terminated;
        public bool truncated;
        public BridgeInfo info;
        public int reset_options_version;
    }
}
