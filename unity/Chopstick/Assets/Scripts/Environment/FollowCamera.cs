// Keeps the training camera framed on the booster during its descent.
using UnityEngine;

namespace Chopstick.Environment
{
    [DefaultExecutionOrder(500)]
    public class FollowCamera : MonoBehaviour
    {
        public string targetName = "SuperHeavy";
        public Vector3 offset = new Vector3(85f, 60f, 165f);
        public Vector3 lookOffset = new Vector3(0f, 32f, 0f);
        public float fieldOfView = 60f;

        private Transform target;

        private void Awake()
        {
            Camera view = GetComponent<Camera>();
            if (view != null)
            {
                view.fieldOfView = fieldOfView;
            }
        }

        private void LateUpdate()
        {
            Snap();
        }

        public void Snap()
        {
            if (target == null)
            {
                GameObject found = GameObject.Find(targetName);
                if (found == null)
                {
                    return;
                }
                target = found.transform;
            }

            transform.position = target.position + offset;
            Vector3 direction = (target.position + lookOffset) - transform.position;
            if (direction.sqrMagnitude > 0.0001f)
            {
                transform.rotation = Quaternion.LookRotation(direction, Vector3.up);
            }
        }
    }
}
