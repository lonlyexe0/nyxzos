// NYXZOS Unity bridge wire schema. JSON field identifiers intentionally match protocol.py.
using System;

namespace NyxzosBridge
{
    [Serializable] public sealed class WireVector3 { public float x; public float y; public float z; }
    [Serializable] public sealed class WireQuaternion { public float x; public float y; public float z; public float w; }
    [Serializable] public sealed class WireRoom { public float[] size; }

    [Serializable] public sealed class WireObject
    {
        public string id;
        public string kind;
        public float mass;
        public float[] position;
        public float[] velocity;
        public float[] rotation;
        public float friction;
        public float[] size;
        public bool @static;
        public float restitution;
    }

    [Serializable] public sealed class WireScene
    {
        public WireRoom room;
        public float gravity;
        public WireObject[] objects;
    }

    [Serializable] public sealed class CameraMessage
    {
        public float[] position;
        public float[] rotation;
        public float fov_deg;
    }

    [Serializable] public sealed class ResetMessage
    {
        public string schema_version;
        public string type;
        public string experiment_id;
        public double timestamp;
        public WireScene scene;
        public int seed;
        public double physics_timestep;
    }

    [Serializable] public sealed class ObservationMessage
    {
        public string schema_version;
        public string type;
        public string experiment_id;
        public double timestamp;
        public string episode_id;
        public int step;
        public double physics_timestep;
        public WireObject[] objects;
    }

    [Serializable] public sealed class ActionMessage
    {
        public string schema_version;
        public string type;
        public string experiment_id;
        public double timestamp;
        public string episode_id;
        public int step;
        public string verb;
        public string target;
        public float[] force;
        public double duration;
    }

    [Serializable] public sealed class RewardMessage
    {
        public string schema_version;
        public string type;
        public string experiment_id;
        public double timestamp;
        public string episode_id;
        public int step;
        public double value;
        public bool done;
    }

    [Serializable] public sealed class EpisodeStep
    {
        public ObservationMessage observation;
        public ActionMessage action;
        public RewardMessage reward;
    }

    [Serializable] public sealed class EpisodeMessage
    {
        public string schema_version;
        public string type;
        public string experiment_id;
        public double timestamp;
        public string episode_id;
        public EpisodeStep[] steps;
    }
}
