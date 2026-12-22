// Small SI scene: one Unity unit is one metre; masses are kg and gravity is m/s^2.
using System;
using UnityEngine;

namespace NyxzosBridge
{
    public sealed class RoomSceneBuilder : MonoBehaviour
    {
        public GameObject cube;
        public GameObject sphere;
        public GameObject ramp;
        public GameObject table;
        public GameObject floor;

        public ResetMessage Build(string experimentId, int seed, double timestep)
        {
            Physics.gravity = new Vector3(0f, -9.81f, 0f);
            cube = Primitive(PrimitiveType.Cube, "cube-1", new Vector3(-0.45f, 1.2f, 0f), new Vector3(.25f, .25f, .25f), 1f);
            sphere = Primitive(PrimitiveType.Sphere, "sphere-1", new Vector3(.45f, 1.2f, 0f), new Vector3(.25f, .25f, .25f), .8f);
            ramp = Primitive(PrimitiveType.Cube, "ramp-1", new Vector3(0f, .55f, 0f), new Vector3(1.3f, .12f, .6f), 0f);
            ramp.transform.rotation = Quaternion.Euler(0f, 0f, 18f);
            table = Primitive(PrimitiveType.Cube, "table-1", new Vector3(0f, .18f, .8f), new Vector3(1.4f, .36f, .8f), 0f);
            floor = Primitive(PrimitiveType.Cube, "floor-1", new Vector3(0f, -.08f, 0f), new Vector3(4f, .16f, 4f), 0f);

            return new ResetMessage {
                schema_version = "nyx-world/1", type = "reset", experiment_id = experimentId,
                timestamp = Time.timeAsDouble, seed = seed, physics_timestep = timestep,
                scene = new WireScene {
                    room = new WireRoom { size = new[] { 4f, 3f, 4f } }, gravity = 9.81f,
                    objects = new[] {
                        Snapshot(cube, "cube", 1f), Snapshot(sphere, "sphere", .8f),
                        Snapshot(ramp, "ramp", 0f), Snapshot(table, "table", 0f), Snapshot(floor, "floor", 0f)
                    }
                }
            };
        }

        private GameObject Primitive(PrimitiveType type, string id, Vector3 pos, Vector3 size, float mass)
        {
            var obj = GameObject.CreatePrimitive(type);
            obj.name = id;
            obj.transform.position = pos;
            obj.transform.localScale = size;
            var body = obj.AddComponent<Rigidbody>();
            body.mass = mass > 0f ? mass : 1f;
            body.useGravity = mass > 0f;
            body.isKinematic = mass <= 0f;
            return obj;
        }

        private static WireObject Snapshot(GameObject obj, string kind, float mass)
        {
            var p = obj.transform.position;
            var q = obj.transform.rotation;
            var s = obj.transform.localScale;
            var body = obj.GetComponent<Rigidbody>();
            return new WireObject {
                id = obj.name, kind = kind, mass = mass,
                position = new[] { p.x, p.y, p.z },
                velocity = body == null ? new[] { 0f, 0f, 0f } : new[] { body.velocity.x, body.velocity.y, body.velocity.z },
                rotation = new[] { q.x, q.y, q.z, q.w },
                friction = .5f, size = new[] { s.x, s.y, s.z }, @static = mass <= 0f, restitution = .2f
            };
        }
    }
}
