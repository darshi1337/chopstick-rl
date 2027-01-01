
## Semantic checks

The Python suite validates environment.json against environment.schema.json, checks
the Unity source assignments and exercises reset and step on the mock bridge.
The mock uses fixed reference scales, zero wind and an exponential atmosphere.
Unity reads scales from the physics config and samples wind at runtime. Both
currently report an identity target orientation and repeat linear velocity in
slots 20 through 22. Source checks do not replace running the Unity scene.
