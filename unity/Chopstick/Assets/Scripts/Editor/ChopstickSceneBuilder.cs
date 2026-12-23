// Builds the Training and Visualization scenes from the exported FBX models.
// Run via menu: Chopstick > 2. Build Training Scene / Build Visualization Scene
// Requires Unity 6. Not compiled in the Phase 2 environment (no Editor installed).
// Physics components and camera rigs are added in Phase 3; this script only
// assembles verified visual geometry, lighting, materials and colliders.

using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using Chopstick.Catching;
using Chopstick.Communication;
using Chopstick.Environment;
using Chopstick.Physics;

namespace Chopstick.Editor
{
    public static class ChopstickSceneBuilder
    {
        private const string RocketModel = "Assets/Models/Rocket/SuperHeavy.fbx";
        private const string TowerModel = "Assets/Models/Mechazilla/Mechazilla.fbx";
        private const string SiteModel = "Assets/Models/Environment/LaunchSite.fbx";

        // Metres. Matches blender/tower/build_tower.py and python/configs/base.yaml.
        private const float CatchHeight = 74.0f;
        private const float RocketStartX = 18.0f;
        private const float RocketStartAltitude = 500.0f;

        [MenuItem("Chopstick/2. Build Training Scene")]
        public static void BuildTrainingScene()
        {
            BuildScene(false);
        }

        [MenuItem("Chopstick/2. Build Visualization Scene")]
        public static void BuildVisualizationScene()
        {
            BuildScene(true);
        }

        private static void BuildScene(bool visualization)
        {
            ChopstickAssetSetup.SetupMaterials();

            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            GameObject site = InstantiateModel(SiteModel, Vector3.zero);
            GameObject tower = InstantiateModel(TowerModel, Vector3.zero);
            GameObject rocket = InstantiateModel(
                RocketModel,
                new Vector3(RocketStartX, RocketStartAltitude, 0f));

            ApplyMaterials(site);
            ApplyMaterials(tower);
            ApplyMaterials(rocket);
            AddStaticColliders(site);
            AddTowerColliders(tower);

            SetupLighting(visualization);
            SetupCameras(visualization, tower);

            ChopstickPhysicsSetup.CreateConfig();
            ChopstickPhysicsSetup.CreateCatchConfig();
            ChopstickPhysicsSetup.CreateEpisodeConfig();
            GameObject simulationObject = new GameObject("Chopstick Simulation");
            ChopstickSimulation simulation = simulationObject.AddComponent<ChopstickSimulation>();
            simulation.config = AssetDatabase.LoadAssetAtPath<RocketPhysicsConfig>(
                ChopstickPhysicsSetup.ConfigPath);
            simulation.catchConfig = AssetDatabase.LoadAssetAtPath<CatchConfig>(
                ChopstickPhysicsSetup.CatchConfigPath);

            ChopstickBridge bridge = simulationObject.AddComponent<ChopstickBridge>();
            bridge.episodeConfig = AssetDatabase.LoadAssetAtPath<EpisodeConfig>(
                ChopstickPhysicsSetup.EpisodeConfigPath);

            string path = visualization
                ? "Assets/Scenes/Visualization.unity"
                : "Assets/Scenes/Training.unity";

            EditorSceneManager.SaveScene(scene, path);
            RegisterScenesInBuildSettings();
            Debug.Log(
                "[Chopstick] built " + path +
                " | rocket start altitude=" + RocketStartAltitude +
                "m | catch height=" + CatchHeight + "m");
        }

        private static void RegisterScenesInBuildSettings()
        {
            var scenes = new System.Collections.Generic.List<EditorBuildSettingsScene>();
            foreach (string scenePath in new[]
            {
                "Assets/Scenes/Training.unity",
                "Assets/Scenes/Visualization.unity",
            })
            {
                if (System.IO.File.Exists(scenePath))
                {
                    scenes.Add(new EditorBuildSettingsScene(scenePath, true));
                }
            }

            EditorBuildSettings.scenes = scenes.ToArray();
        }

        private static GameObject InstantiateModel(string assetPath, Vector3 position)
        {
            GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(assetPath);
            if (prefab == null)
            {
                throw new System.InvalidOperationException("[Chopstick] missing model: " + assetPath);
            }

            GameObject instance = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            instance.transform.position = position;
            return instance;
        }

        private static void ApplyMaterials(GameObject root)
        {
            Material steel = AssetDatabase.LoadAssetAtPath<Material>("Assets/Materials/M_SteelStainless.mat");
            Material engine = AssetDatabase.LoadAssetAtPath<Material>("Assets/Materials/M_EngineMetal.mat");
            Material concrete = AssetDatabase.LoadAssetAtPath<Material>("Assets/Materials/M_Concrete.mat");
            Material pad = AssetDatabase.LoadAssetAtPath<Material>("Assets/Materials/M_ContactPad.mat");
            Material panel = AssetDatabase.LoadAssetAtPath<Material>("Assets/Materials/M_FacilityPanel.mat");
            Material tank = AssetDatabase.LoadAssetAtPath<Material>("Assets/Materials/M_TankWhite.mat");
            Material trunk = AssetDatabase.LoadAssetAtPath<Material>("Assets/Materials/M_TreeTrunk.mat");
            Material foliage = AssetDatabase.LoadAssetAtPath<Material>("Assets/Materials/M_CoastalFoliage.mat");

            foreach (Renderer renderer in root.GetComponentsInChildren<Renderer>(true))
            {
                string name = renderer.gameObject.name;
                Material chosen = steel;

                if (name.Contains("BackgroundTree") && name.Contains("Canopy"))
                {
                    chosen = foliage;
                }
                else if (name.Contains("BackgroundTree") && name.Contains("Trunk"))
                {
                    chosen = trunk;
                }
                else if (name.Contains("BackgroundTank"))
                {
                    chosen = tank;
                }
                else if (name.Contains("BackgroundBuilding") && name.Contains("Panel"))
                {
                    chosen = panel;
                }
                else if (name.Contains("BackgroundBuilding") && !name.Contains("Roof"))
                {
                    chosen = concrete;
                }
                else if (name.Contains("Engine") || name.Contains("Gimbal"))
                {
                    chosen = engine;
                }
                else if (name.Contains("ContactPad"))
                {
                    chosen = pad;
                }
                else if (name.Contains("Ground") || name.Contains("Pad") ||
                         name.Contains("Concrete") || name.Contains("WaterTank") ||
                         name.Contains("WinchBuilding"))
                {
                    chosen = concrete;
                }

                Material[] assigned = renderer.sharedMaterials;
                for (int i = 0; i < assigned.Length; i++)
                {
                    assigned[i] = chosen;
                }

                renderer.sharedMaterials = assigned;
            }
        }

        private static void AddStaticColliders(GameObject site)
        {
            foreach (MeshFilter filter in site.GetComponentsInChildren<MeshFilter>(true))
            {
                string name = filter.gameObject.name;
                if (name.Contains("Env_Ground") || name.Contains("Env_LaunchPad"))
                {
                    MeshCollider collider = filter.gameObject.AddComponent<MeshCollider>();
                    collider.sharedMesh = filter.sharedMesh;
                }
            }
        }

        private static void AddTowerColliders(GameObject tower)
        {
            foreach (MeshFilter filter in tower.GetComponentsInChildren<MeshFilter>(true))
            {
                if (IsArmPart(filter.transform) || filter.sharedMesh == null ||
                    filter.gameObject.GetComponent<Collider>() != null)
                {
                    continue;
                }
                MeshCollider collider = filter.gameObject.AddComponent<MeshCollider>();
                collider.sharedMesh = filter.sharedMesh;
            }
        }

        private static bool IsArmPart(Transform transform)
        {
            for (Transform current = transform; current != null; current = current.parent)
            {
                if (current.name.StartsWith("ChopstickArm_"))
                {
                    return true;
                }
            }
            return false;
        }

        private static void SetupLighting(bool visualization)
        {
            GameObject sunObject = new GameObject("Directional Sun");
            Light sun = sunObject.AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.intensity = visualization ? 1.35f : 1.0f;
            sun.color = new Color(1.0f, 0.96f, 0.90f);
            sun.shadows = visualization ? LightShadows.Soft : LightShadows.None;
            sunObject.transform.rotation = Quaternion.Euler(48f, -35f, 0f);

            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.42f, 0.55f, 0.72f);
            RenderSettings.ambientEquatorColor = new Color(0.35f, 0.38f, 0.42f);
            RenderSettings.ambientGroundColor = new Color(0.18f, 0.17f, 0.15f);
            RenderSettings.fog = false;

            Material sky = ChopstickAssetSetup.GetSkyboxMaterial();
            if (sky != null)
            {
                RenderSettings.skybox = sky;
            }
        }

        private static void SetupCameras(bool visualization, GameObject tower)
        {
            GameObject cameraObject = new GameObject("Main Camera");
            cameraObject.tag = "MainCamera";
            Camera camera = cameraObject.AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.Skybox;
            camera.fieldOfView = 55f;
            camera.nearClipPlane = 0.3f;
            camera.farClipPlane = 2000f;
            cameraObject.transform.position = new Vector3(90f, 95f, 110f);
            cameraObject.transform.LookAt(new Vector3(10f, CatchHeight, 0f));
            cameraObject.AddComponent<AudioListener>();

            if (!visualization)
            {
                FollowCamera follow = cameraObject.AddComponent<FollowCamera>();
                camera.fieldOfView = follow.fieldOfView;
                cameraObject.transform.position = new Vector3(
                    RocketStartX, RocketStartAltitude, 0f) + follow.offset;
                cameraObject.transform.LookAt(
                    new Vector3(RocketStartX, RocketStartAltitude, 0f) + follow.lookOffset);
                return;
            }

            AddCamera("Camera_TowerClose", new Vector3(35f, CatchHeight + 12f, 35f),
                new Vector3(RocketStartX, CatchHeight, 0f), false);
            AddCamera("Camera_PadOverview", new Vector3(-70f, 30f, 90f),
                new Vector3(9f, 30f, 0f), false);
            AddCamera("Camera_RocketChase", new Vector3(RocketStartX + 18f, RocketStartAltitude + 4f, 18f),
                new Vector3(RocketStartX, RocketStartAltitude, 0f), false);
            Debug.Log("[Chopstick] visualization cameras added; tower object: " + tower.name);
        }

        private static void AddCamera(string name, Vector3 position, Vector3 target, bool enabled)
        {
            GameObject cameraObject = new GameObject(name);
            Camera camera = cameraObject.AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.Skybox;
            camera.fieldOfView = 50f;
            camera.farClipPlane = 2000f;
            cameraObject.transform.position = position;
            cameraObject.transform.LookAt(target);
            camera.enabled = enabled;
        }
    }
}
