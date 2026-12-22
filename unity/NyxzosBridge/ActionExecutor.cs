// Applies protocol verbs using SI forces (N) and durations (s).
using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

namespace NyxzosBridge
{
    public sealed class ActionExecutor : MonoBehaviour
    {
        private readonly Dictionary<string, GameObject> objects = new Dictionary<string, GameObject>();
        public void Register(GameObject value)
        {
            if (value == null) throw new ArgumentNullException(nameof(value));
            objects[value.name] = value;
        }

        public void Apply(ActionMessage action)
        {
            if (action == null) throw new ArgumentNullException(nameof(action));
            if (!objects.TryGetValue(action.target, out var target))
                throw new InvalidOperationException("Unknown action target: " + action.target);
            var body = target.GetComponent<Rigidbody>();
            if (body == null) throw new InvalidOperationException("Action target must have a Rigidbody.");
            switch (action.verb)
            {
                case "hold":
                    body.velocity = Vector3.zero;
                    body.angularVelocity = Vector3.zero;
                    body.isKinematic = true;
                    return;
                case "drop":
                    body.isKinematic = false;
                    body.useGravity = true;
                    return;
                case "push":
                case "pull":
                case "lift":
                    if (body.isKinematic)
                        throw new InvalidOperationException("push, pull and lift require a dynamic Rigidbody.");
                    var sign = action.verb == "pull" ? -1f : 1f;
                    StartCoroutine(ApplyForce(body, Vector(action.force) * sign, (float)action.duration));
                    return;
                default:
                    throw new ArgumentException("Unsupported protocol verb: " + action.verb);
            }
        }

        private static Vector3 Vector(float[] values)
        {
            if (values == null || values.Length != 3) throw new ArgumentException("force needs three SI components");
            return new Vector3(values[0], values[1], values[2]);
        }

        private static IEnumerator ApplyForce(Rigidbody body, Vector3 force, float duration)
        {
            var end = Time.fixedTime + duration;
            while (Time.fixedTime < end)
            {
                body.AddForce(force, ForceMode.Force);
                yield return new WaitForFixedUpdate();
            }
        }
    }
}
