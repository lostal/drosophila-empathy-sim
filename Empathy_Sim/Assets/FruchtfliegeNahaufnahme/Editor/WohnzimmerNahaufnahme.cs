using System;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.Rendering;
using UnityEditor;
using UnityEditor.SceneManagement;
using Fruchtfliege.Handaktionen;
using Object = UnityEngine.Object;

namespace Fruchtfliege.Nahaufnahme
{
    internal static class WohnzimmerNahaufnahme
    {
        const string Basis = "Assets/FruchtfliegeNahaufnahme";
        const string Titel = "Fruchtfliege – Nahaufnahme";
        const string HintergrundName = "Wohnzimmer – Fenster und Blumen";
        #pragma warning disable CS0649 // Assigned by JsonUtility.
        [Serializable] sealed class Paket { public int version; public Kamera view; public Stueck[] pieces; }
        [Serializable] sealed class Kamera { public float[] pos, forward, up; public float focal, shiftX, shiftY; }
        [Serializable] sealed class Stueck { public string group, name; public float[] rgba, vertices, normals; public int[] triangles; public float emission; }
        #pragma warning restore CS0649

        [MenuItem("Tools/Fruchtfliege/Nahaufnahme mit Fenster und Blumen als Kopie anlegen")]
        static void Anwenden()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode)
            {
                Info("Beende zuerst den Play Mode.");
                return;
            }
            Scene src = SceneManager.GetActiveScene();
            if (!src.IsValid() || string.IsNullOrEmpty(src.path) || src.isDirty || SceneManager.sceneCount != 1)
            {
                Info("Öffne genau eine gespeicherte Demoszene. Speichere gewünschte offene Änderungen selbst, bevor du die Kopie anlegst.");
                return;
            }
            HandaktionenSteuerung existing = Steuerung(src);
            if (!existing || !existing.zielKamera || !existing.zuschlagen || !existing.retten || !existing.krabbeln)
            {
                Info("Öffne die funktionierende Handaktionen-Demo aus dem ersten Unity-Paket. Die Szene muss genau eine HandaktionenSteuerung mit Kamera und drei Clips enthalten.");
                return;
            }
            if (existing.transform.Find(HintergrundName))
            {
                Info("Diese Szene hat die Nahaufnahme bereits. Für eine weitere Kopie öffne das Original.");
                return;
            }

            var dataAsset = AssetDatabase.LoadAssetAtPath<TextAsset>(Basis + "/Daten/Wohnzimmer-Nahaufnahme.json");
            if (!dataAsset) throw new FileNotFoundException("Wohnzimmer-Nahaufnahme.json fehlt im Datenordner des Add-ons.");
            Paket paket = JsonUtility.FromJson<Paket>(dataAsset.text);
            if (paket == null || paket.version != 1 || paket.pieces == null || paket.pieces.Length != 11 || paket.view == null)
                throw new InvalidDataException("Unvollständige Daten für die Nahaufnahme.");
            Shader shader = Shader.Find(GraphicsSettings.currentRenderPipeline == null ? "Standard" : "Universal Render Pipeline/Lit");
            if (!shader) throw new InvalidOperationException("Das Add-on unterstützt Built-in und URP.");

            var fliegenQuelle = FruchtfliegeV3Installieren.Vorbereiten();
            string dir = Path.GetDirectoryName(src.path).Replace('\\', '/');
            string dest = AssetDatabase.GenerateUniqueAssetPath(dir + "/Handaktionen-Nahaufnahme-v3.unity");
            string srcPath = src.path;
            if (!EditorSceneManager.SaveScene(src, dest, true)) throw new IOException("Die Szenenkopie konnte nicht gespeichert werden.");
            var copy = EditorSceneManager.OpenScene(dest, OpenSceneMode.Single);
            var ctrl = Steuerung(copy);
            if (!ctrl) throw new InvalidOperationException("Die kopierte Steuerung wurde nicht gefunden.");

            // Modify only the copied scene and the add-on's new assets; the original hands and action tracks are not edited.
            PlaneCamera(ctrl.transform, ctrl.zielKamera, paket.view);
            var parent = new GameObject(HintergrundName);
            parent.transform.SetParent(ctrl.transform, false);
            var assetFolder = AssetDatabase.GenerateUniqueAssetPath(Basis + "/Erzeugt");
            AssetDatabase.CreateFolder(Basis, Path.GetFileName(assetFolder));
            var geometry = new Mesh { name = "Wohnzimmerhintergrund" };
            AssetDatabase.CreateAsset(geometry, assetFolder + "/Wohnzimmer-Geometrie.asset");
            foreach (var item in paket.pieces) InstalliereTeil(parent.transform,item,shader,geometry);
            FruchtfliegeV3Installieren.Anwenden(copy,ctrl,fliegenQuelle,shader,assetFolder);
            AssetDatabase.SaveAssets();
            EditorSceneManager.MarkSceneDirty(copy);
            if (!EditorSceneManager.SaveScene(copy)) throw new IOException("Die Nahaufnahme konnte nicht in der Szenenkopie gespeichert werden.");
            Selection.activeGameObject = ctrl.gameObject;
            Debug.Log("Nahaufnahme fertig: " + dest + ". Original und Clips unverändert: " + srcPath, ctrl);
        }

        static void Info(string msg) => EditorUtility.DisplayDialog(Titel, msg, "OK");
        static HandaktionenSteuerung Steuerung(Scene s)
        {
            var all = s.GetRootGameObjects().SelectMany(r => r.GetComponentsInChildren<HandaktionenSteuerung>(true)).ToArray();
            return all.Length == 1 ? all[0] : null;
        }
        static Vector3 V(float[] a,int i=0) => new Vector3(a[i],a[i+1],a[i+2]);
        static void PlaneCamera(Transform root, Camera c, Kamera view)
        {
            var p = root.TransformPoint(V(view.pos));
            var q = Quaternion.LookRotation(root.TransformDirection(V(view.forward)),root.TransformDirection(V(view.up)));
            c.transform.SetPositionAndRotation(p,q);
            c.orthographic = false;
            c.usePhysicalProperties = true;
            c.sensorSize = new Vector2(36f,20.25f);
            c.gateFit = Camera.GateFitMode.Horizontal;
            c.focalLength = view.focal;
            c.lensShift = new Vector2(view.shiftX,view.shiftY);
            PrefabUtility.RecordPrefabInstancePropertyModifications(c.transform);
            PrefabUtility.RecordPrefabInstancePropertyModifications(c);
        }
        static void InstalliereTeil(Transform overlay, Stueck item, Shader shader, Mesh geometry)
        {
            if (string.IsNullOrEmpty(item.group) || string.IsNullOrEmpty(item.name) || item.vertices == null || item.normals == null || item.triangles == null || item.vertices.Length % 3 != 0 || item.vertices.Length != item.normals.Length || item.triangles.Length % 3 != 0)
                throw new InvalidDataException("Ungültiges Wohnzimmerteil: " + item.name);
            Transform g = overlay.Find(item.group);
            if (!g) { g = new GameObject(item.group).transform; g.SetParent(overlay,false); }
            var obj = new GameObject(item.name); obj.transform.SetParent(g,false);
            var vv = new Vector3[item.vertices.Length/3]; var nn = new Vector3[vv.Length];
            for(int i=0;i<vv.Length;i++) { vv[i]=V(item.vertices,3*i); nn[i]=V(item.normals,3*i); }
            var mesh = new Mesh {name=item.name,indexFormat=vv.Length>65535?IndexFormat.UInt32:IndexFormat.UInt16};
            mesh.vertices=vv; mesh.normals=nn; mesh.SetIndices(item.triangles,MeshTopology.Triangles,0,true);
            var mat = new Material(shader) {name=item.name};
            var col = new Color(item.rgba[0],item.rgba[1],item.rgba[2],item.rgba[3]);
            if (mat.HasProperty("_Color")) mat.SetColor("_Color",col);
            if (mat.HasProperty("_BaseColor")) mat.SetColor("_BaseColor",col);
            if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness",.17f);
            if (mat.HasProperty("_Glossiness")) mat.SetFloat("_Glossiness",.17f);
            var renderer = obj.AddComponent<MeshRenderer>();
            if (item.emission>0 && mat.HasProperty("_EmissionColor"))
            {
                mat.EnableKeyword("_EMISSION"); mat.SetColor("_EmissionColor",col*item.emission);
                renderer.shadowCastingMode=ShadowCastingMode.Off;
            }
            AssetDatabase.AddObjectToAsset(mesh,geometry);
            AssetDatabase.AddObjectToAsset(mat,geometry);
            obj.AddComponent<MeshFilter>().sharedMesh=mesh;
            renderer.sharedMaterial=mat;
        }
    }
}
