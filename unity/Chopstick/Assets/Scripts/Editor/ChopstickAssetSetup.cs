// Creates Unity materials from the procedurally generated textures.
// Run via menu: Chopstick > 1. Setup Materials
// Requires Unity 6. Not compiled in the Phase 2 environment (no Editor installed).

using System.IO;
using UnityEditor;
using UnityEngine;

namespace Chopstick.Editor
{
    public static class ChopstickAssetSetup
    {
        private const string MaterialsFolder = "Assets/Materials";
        private const string TexturesFolder = "Assets/Textures";

        [MenuItem("Chopstick/1. Setup Materials")]
        public static void SetupMaterials()
        {
            if (!Directory.Exists(MaterialsFolder))
            {
                Directory.CreateDirectory(MaterialsFolder);
            }

            ConfigureTexture("steel_albedo.png", true, TextureImporterType.Default);
            ConfigureTexture("steel_normal.png", false, TextureImporterType.NormalMap);
            ConfigureTexture("steel_roughness.png", false, TextureImporterType.Default);
            ConfigureTexture("engine_metal_albedo.png", true, TextureImporterType.Default);
            ConfigureTexture("concrete_albedo.png", true, TextureImporterType.Default);
            ConfigureTexture("concrete_normal.png", false, TextureImporterType.NormalMap);
            ConfigureTexture("concrete_roughness.png", false, TextureImporterType.Default);
            ConfigureTexture("sky_equirect.png", true, TextureImporterType.Default);
            AssetDatabase.Refresh();

            CreateLitMaterial(
                "M_SteelStainless",
                "steel_albedo.png",
                "steel_normal.png",
                0.92f,
                0.58f);
            CreateLitMaterial(
                "M_EngineMetal",
                "engine_metal_albedo.png",
                null,
                0.85f,
                0.32f);
            CreateLitMaterial(
                "M_Concrete",
                "concrete_albedo.png",
                "concrete_normal.png",
                0.0f,
                0.22f);
            CreateUnlitColor("M_ContactPad", new Color(0.06f, 0.06f, 0.07f));
            CreateUnlitColor("M_FacilityPanel", new Color(0.10f, 0.12f, 0.14f));
            CreateUnlitColor("M_TankWhite", new Color(0.72f, 0.74f, 0.72f));
            CreateUnlitColor("M_TreeTrunk", new Color(0.20f, 0.14f, 0.08f));
            CreateUnlitColor("M_CoastalFoliage", new Color(0.12f, 0.22f, 0.10f));
            CreateSkybox();

            AssetDatabase.SaveAssets();
            Debug.Log("[Chopstick] materials created in " + MaterialsFolder);
        }

        public static Material GetSkyboxMaterial()
        {
            return AssetDatabase.LoadAssetAtPath<Material>(MaterialsFolder + "/M_Sky.mat");
        }

        private static void ConfigureTexture(string fileName, bool srgb, TextureImporterType type)
        {
            string path = TexturesFolder + "/" + fileName;
            TextureImporter importer = AssetImporter.GetAtPath(path) as TextureImporter;
            if (importer == null)
            {
                Debug.LogWarning("[Chopstick] missing texture: " + path);
                return;
            }

            importer.textureType = type;
            importer.sRGBTexture = srgb;
            importer.mipmapEnabled = true;
            importer.anisoLevel = 4;
            importer.SaveAndReimport();
        }

        private static Material CreateLitMaterial(
            string name,
            string albedoFile,
            string normalFile,
            float metallic,
            float smoothness)
        {
            string path = MaterialsFolder + "/" + name + ".mat";
            Material material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {
                Shader shader = Shader.Find("Universal Render Pipeline/Lit");
                if (shader == null)
                {
                    shader = Shader.Find("Standard");
                }

                material = new Material(shader);
                AssetDatabase.CreateAsset(material, path);
            }

            Texture2D albedo = AssetDatabase.LoadAssetAtPath<Texture2D>(TexturesFolder + "/" + albedoFile);
            material.SetTexture("_BaseMap", albedo);
            material.SetTexture("_MainTex", albedo);
            material.SetColor("_BaseColor", Color.white);
            material.SetColor("_Color", Color.white);
            material.SetFloat("_Metallic", metallic);
            material.SetFloat("_Smoothness", smoothness);
            material.SetFloat("_Glossiness", smoothness);

            if (normalFile != null)
            {
                Texture2D normal = AssetDatabase.LoadAssetAtPath<Texture2D>(TexturesFolder + "/" + normalFile);
                material.SetTexture("_BumpMap", normal);
                material.SetFloat("_BumpScale", 0.7f);
                material.EnableKeyword("_NORMALMAP");
            }

            EditorUtility.SetDirty(material);
            return material;
        }

        private static void CreateUnlitColor(string name, Color color)
        {
            string path = MaterialsFolder + "/" + name + ".mat";
            Material material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {
                Shader shader = Shader.Find("Universal Render Pipeline/Lit");
                if (shader == null)
                {
                    shader = Shader.Find("Standard");
                }

                material = new Material(shader);
                AssetDatabase.CreateAsset(material, path);
            }

            material.SetColor("_BaseColor", color);
            material.SetColor("_Color", color);
            material.SetFloat("_Metallic", 0.0f);
            material.SetFloat("_Smoothness", 0.15f);
            EditorUtility.SetDirty(material);
        }

        private static void CreateSkybox()
        {
            string path = MaterialsFolder + "/M_Sky.mat";
            Material material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {
                Shader shader = Shader.Find("Skybox/Panoramic");
                if (shader == null)
                {
                    Debug.LogWarning("[Chopstick] Skybox/Panoramic shader not available");
                    return;
                }

                material = new Material(shader);
                AssetDatabase.CreateAsset(material, path);
            }

            Texture2D sky = AssetDatabase.LoadAssetAtPath<Texture2D>(TexturesFolder + "/sky_equirect.png");
            material.SetTexture("_MainTex", sky);
            material.SetFloat("_Mapping", 0f); // 0 = latitude/longitude (equirectangular)
            material.SetFloat("_Exposure", 1.0f);
            material.SetFloat("_Rotation", 0f);
            EditorUtility.SetDirty(material);
        }
    }
}
