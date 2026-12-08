using System;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using Object = UnityEngine.Object;

namespace Fruchtfliege.Handaktionen
{
    public static class HandaktionenEinrichten
    {
        const string Basis="Assets/FruchtfliegeHandaktionen";
        const string Daten=Basis+"/Daten/";
        const string Szene="Handaktionen-Demo.unity";
        #pragma warning disable CS0649 // JsonUtility fills these transfer fields.
        [Serializable] class Obj { public string path; public float[] pose, rgba; }
        [Serializable] class Spur { public string path; public float[] samples; }
        [Serializable] class Clip { public string name; public float rate; public Spur[] tracks; }
        [Serializable] class Paket { public Obj[] objects; public Clip[] clips; public float[] camPos, camForward, camUp; public float lens, shift; }
        #pragma warning restore CS0649

        [MenuItem("Tools/Fruchtfliege/Demo und drei Animationsclips anlegen")]
        public static void Einrichten() {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            string folder=AssetDatabase.GenerateUniqueAssetPath(Basis+"/Erzeugt");
            var p=Packung();
            if (p.objects.Length==0 || p.clips.Length!=3) throw new InvalidDataException("Die Handaktionsdaten sind unvollständig.");
            Shader shader=Shader.Find(GraphicsSettings.currentRenderPipeline==null ? "Standard" : "Universal Render Pipeline/Lit");
            if (!shader) throw new InvalidOperationException("Bitte ein Built-in- oder URP-Projekt verwenden (HDRP wird nicht unterstützt).");
            AssetDatabase.CreateFolder(Basis,Path.GetFileName(folder));
            AssetDatabase.CreateFolder(folder,"Clips");
            AssetDatabase.CreateFolder(folder,"Objekte");
            TexturenVorbereiten();
            var scene=EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
            var root=new GameObject("Handaktionen");
            var ctrl=root.AddComponent<HandaktionenSteuerung>();
            Mesh sammler=null; int meshCount=0;
            try {
                sammler=new Mesh { name="Geometrien der Testszene" };
                AssetDatabase.CreateAsset(sammler,folder+"/Objekte/Geometrien.asset");
                var bytes=AssetDatabase.LoadAssetAtPath<TextAsset>(Daten+"Geometrie.bytes");
                if (!bytes) throw new FileNotFoundException(Daten+"Geometrie.bytes");
                using var reader=new BinaryReader(new MemoryStream(bytes.bytes,false));
                if (Encoding.ASCII.GetString(reader.ReadBytes(4))!="FHA1" || reader.ReadInt32()!=p.objects.Length) throw new InvalidDataException("Geometrietabellen stimmen nicht überein.");
                foreach (Obj def in p.objects) {
                    Transform t=FindeOderErzeuge(root.transform,def.path);
                    PoseSetzen(t,def.pose);
                    int vn=reader.ReadInt32(), ni=reader.ReadInt32();
                    if (vn==0 && ni==0) continue;
                    Mesh mesh=LiesMesh(reader,t.name,vn,ni);
                    var m=MaterialErstellen(shader,def);
                    var mf=t.gameObject.AddComponent<MeshFilter>(); mf.sharedMesh=mesh;
                    var mr=t.gameObject.AddComponent<MeshRenderer>(); mr.sharedMaterial=m;
                    if (m.renderQueue>=3000) mr.shadowCastingMode=ShadowCastingMode.Off;
                    if (def.path=="Fliege/Original" && m.GetTexture("_BumpMap")) mesh.RecalculateTangents();
                    AssetDatabase.AddObjectToAsset(mesh,sammler);
                    AssetDatabase.AddObjectToAsset(m,sammler);
                    mesh.UploadMeshData(false);
                    meshCount++;
                }
                if (reader.BaseStream.Position!=reader.BaseStream.Length) throw new InvalidDataException("Unerwartete Daten nach der letzten Geometrie.");
                ctrl.rechteHand=root.transform.Find("Rechts");
                ctrl.handflaeche=ctrl.rechteHand.Find("Handfläche");
                ctrl.unterarm=ctrl.rechteHand.Find("Unterarm");
                ctrl.fliege=root.transform.Find("Fliege");
                var refs=root.transform.Find("Szenenreferenzen");
                ctrl.blasen=refs.Cast<Transform>().Where(t=>t.name.StartsWith("Blase_",StringComparison.Ordinal)).ToArray();
                foreach (Clip a in p.clips) {
                    var clip=ErzeugeClip(root.transform,a);
                    AssetDatabase.CreateAsset(clip,folder+"/Clips/"+a.name+".anim");
                    switch(a.name) { case "Zuschlagen": ctrl.zuschlagen=clip; break; case "Retten": ctrl.retten=clip; break; case "Krabbeln": ctrl.krabbeln=clip; break; }
                }
                ctrl.zielKamera=Kamera(root.transform,p);
                ctrl.markierung=Markierung(root.transform,sammler,shader);
                var beleuchtung=new GameObject("Demo-Licht").transform; beleuchtung.SetParent(root.transform,false);
                Licht(beleuchtung,"Hauptlicht",new Vector3(48,-37,0),new Color(1f,.91f,.79f),1f,true);
                Licht(beleuchtung,"Aufhellung",new Vector3(32,142,0),new Color(.74f,.86f,1f),.53f,false);
                RenderSettings.ambientMode=AmbientMode.Flat; RenderSettings.ambientLight=new Color(.49f,.51f,.55f);
                PruefeClips(ctrl);
                PoseSetzen(ctrl.fliege,p.objects.First(o=>o.path=="Fliege").pose);
                AssetDatabase.SaveAssets();
                var prefab=PrefabUtility.SaveAsPrefabAsset(root,folder+"/Handaktionen.prefab");
                if(!prefab) throw new InvalidOperationException("Das Handaktionen-Prefab konnte nicht erzeugt werden.");
                Object.DestroyImmediate(root);
                var instanz=(GameObject)PrefabUtility.InstantiatePrefab(prefab,scene);
                if (!EditorSceneManager.SaveScene(scene,folder+"/"+Szene)) throw new IOException("Die Demoszene konnte nicht gespeichert werden.");
                Selection.activeGameObject=instanz;
                Debug.Log($"Handaktionen bereit: {meshCount} Meshes, drei Clips. Play: Maus + Linksklick, R = Retten, K = Krabbeln. {folder}",instanz);
            }
            finally { EditorUtility.ClearProgressBar(); }
        }
        static Paket Packung() {
            var asset=AssetDatabase.LoadAssetAtPath<TextAsset>(Daten+"Bewegungsdaten.json");
            if(!asset) throw new FileNotFoundException(Daten+"Bewegungsdaten.json");
            return JsonUtility.FromJson<Paket>(asset.text);
        }
        static Transform FindeOderErzeuge(Transform root,string path) {
            foreach(string name in path.Split('/')) {
                var next=root.Find(name);
                if(!next) { next=new GameObject(name).transform; next.SetParent(root,false); }
                root=next;
            }
            return root;
        }
        static Vector3 V(float[] a,int i=0) => new Vector3(a[i],a[i+1],a[i+2]);
        static void PoseSetzen(Transform t,float[] a) {
            t.SetLocalPositionAndRotation(V(a),new Quaternion(a[3],a[4],a[5],a[6])); t.localScale=V(a,7);
        }
        static Mesh LiesMesh(BinaryReader b,string name,int nv,int ni) {
            if(nv<=0 || nv>5000000 || ni<3 || ni%3!=0 || ni>18000000) throw new InvalidDataException("Ungültige Geometriegröße: "+name);
            if(nv>100000) EditorUtility.DisplayProgressBar("Handaktionen","Originalgeometrie der Fruchtfliege importieren",.55f);
            var v=new Vector3[nv]; var n=new Vector3[nv]; var uv=new Vector2[nv]; var ids=new int[ni];
            for(int i=0;i<nv;i++) v[i]=new Vector3(b.ReadSingle(),b.ReadSingle(),b.ReadSingle());
            for(int i=0;i<nv;i++) n[i]=new Vector3(b.ReadSingle(),b.ReadSingle(),b.ReadSingle());
            for(int i=0;i<nv;i++) uv[i]=new Vector2(b.ReadSingle(),b.ReadSingle());
            for(int i=0;i<ni;i++) ids[i]=b.ReadInt32();
            var mesh=new Mesh {name=name,indexFormat=nv>65535?IndexFormat.UInt32:IndexFormat.UInt16};
            mesh.vertices=v; mesh.normals=n; mesh.uv=uv; mesh.SetIndices(ids,MeshTopology.Triangles,0,true); return mesh;
        }
        static AnimationClip ErzeugeClip(Transform root,Clip a) {
            var clip=new AnimationClip {name=a.name,frameRate=a.rate,wrapMode=WrapMode.Once};
            clip.legacy=true;
            string[] props={"m_LocalPosition.x","m_LocalPosition.y","m_LocalPosition.z","m_LocalRotation.x","m_LocalRotation.y","m_LocalRotation.z","m_LocalRotation.w","m_LocalScale.x","m_LocalScale.y","m_LocalScale.z"};
            foreach(Spur track in a.tracks) {
                if(!root.Find(track.path) || track.samples.Length%10!=0) throw new InvalidDataException(a.name+" / "+track.path);
                int count=track.samples.Length/10;
                for(int c=0;c<10;c++) {
                    var keys=new Keyframe[count];
                    for(int t=0;t<count;t++) {
                        float val=track.samples[10*t+c];
                        float inT=t==0?0:(val-track.samples[10*(t-1)+c])*a.rate;
                        float outT=t+1==count?0:(track.samples[10*(t+1)+c]-val)*a.rate;
                        keys[t]=new Keyframe(t/a.rate,val,inT,outT);
                    }
                    AnimationUtility.SetEditorCurve(clip,EditorCurveBinding.FloatCurve(track.path,typeof(Transform),props[c]),new AnimationCurve(keys));
                }
            }
            clip.EnsureQuaternionContinuity(); return clip;
        }
        static void TexturenVorbereiten() {
            TextureImport("Fliege-Farbe",TextureImporterType.Default,true);
            TextureImport("Fliege-Normal",TextureImporterType.NormalMap,false);
            TextureImport("Fliege-Metall-Glanz",TextureImporterType.Default,false);
        }
        static void TextureImport(string name,TextureImporterType typ,bool srgb) {
            var p=Daten+name+".png";
            if(AssetImporter.GetAtPath(p) is TextureImporter imp) {
                imp.textureType=typ; imp.sRGBTexture=srgb; imp.maxTextureSize=2048; imp.mipmapEnabled=true;
                imp.alphaSource=TextureImporterAlphaSource.FromInput; imp.SaveAndReimport();
            }
        }
        static Material MaterialErstellen(Shader shader,Obj def) {
            var m=new Material(shader) {name=def.path.Replace('/','_')};
            var color=new Color(def.rgba[0],def.rgba[1],def.rgba[2],def.rgba[3]);
            SetColor(m,"_Color",color); SetColor(m,"_BaseColor",color);
            SetFloat(m,"_Glossiness",.28f); SetFloat(m,"_Smoothness",.28f);
            if (def.path=="Fliege/Original") {
                var colorMap=AssetDatabase.LoadAssetAtPath<Texture2D>(Daten+"Fliege-Farbe.png");
                var normalMap=AssetDatabase.LoadAssetAtPath<Texture2D>(Daten+"Fliege-Normal.png");
                var metalMap=AssetDatabase.LoadAssetAtPath<Texture2D>(Daten+"Fliege-Metall-Glanz.png");
                if(colorMap) { SetTexture(m,"_MainTex",colorMap); SetTexture(m,"_BaseMap",colorMap); }
                if(normalMap) { SetTexture(m,"_BumpMap",normalMap); m.EnableKeyword("_NORMALMAP"); }
                if(metalMap) {
                    SetTexture(m,"_MetallicGlossMap",metalMap); m.EnableKeyword("_METALLICGLOSSMAP"); m.EnableKeyword("_METALLICSPECGLOSSMAP");
                    SetFloat(m,"_GlossMapScale",1f); SetFloat(m,"_Smoothness",1f);
                }
            }
            if(def.path.Contains("Glas_")) {
                SetFloat(m,"_Smoothness",.75f); SetFloat(m,"_Glossiness",.75f); m.SetOverrideTag("RenderType","Transparent");
                SetFloat(m,"_Surface",1); SetFloat(m,"_Mode",2); SetFloat(m,"_Blend",0);
                SetFloat(m,"_SrcBlend",(float)BlendMode.SrcAlpha); SetFloat(m,"_DstBlend",(float)BlendMode.OneMinusSrcAlpha); SetFloat(m,"_ZWrite",0);
                m.EnableKeyword("_ALPHABLEND_ON"); m.EnableKeyword("_SURFACE_TYPE_TRANSPARENT"); m.SetShaderPassEnabled("ShadowCaster",false); m.renderQueue=(int)RenderQueue.Transparent;
            }
            if(def.path.Contains("Blase_")) { m.EnableKeyword("_EMISSION"); SetColor(m,"_EmissionColor",new Color(.7f,.4f,.08f)); }
            return m;
        }
        static void SetFloat(Material m,string k,float v) { if(m.HasProperty(k)) m.SetFloat(k,v); }
        static void SetColor(Material m,string k,Color v) { if(m.HasProperty(k)) m.SetColor(k,v); }
        static void SetTexture(Material m,string k,Texture v) { if(m.HasProperty(k)) m.SetTexture(k,v); }
        static void Licht(Transform parent,string name,Vector3 e,Color c,float i,bool shadow) {
            var t=FindeOderErzeuge(parent,name); t.localRotation=Quaternion.Euler(e);
            var l=t.gameObject.AddComponent<Light>(); l.type=LightType.Directional; l.color=c; l.intensity=i; l.shadows=shadow?LightShadows.Soft:LightShadows.None;
        }
        static Camera Kamera(Transform r,Paket p) {
            var t=FindeOderErzeuge(r,"Feste Kamera"); t.localPosition=V(p.camPos); t.localRotation=Quaternion.LookRotation(V(p.camForward),V(p.camUp));
            var c=t.gameObject.AddComponent<Camera>(); t.gameObject.tag="MainCamera";
            c.usePhysicalProperties=true; c.sensorSize=new Vector2(36,20.25f); c.gateFit=Camera.GateFitMode.Horizontal;
            c.focalLength=p.lens; c.lensShift=new Vector2(0,p.shift*36f/20.25f); c.nearClipPlane=.035f; c.farClipPlane=35;
            c.clearFlags=CameraClearFlags.SolidColor; c.backgroundColor=new Color(.085f,.14f,.17f); return c;
        }
        static Transform Markierung(Transform r,Mesh sammler,Shader shader) {
            var t=FindeOderErzeuge(r,"Mausziel"); var m=new Mesh {name="Mauszielring"};
            const int count=48; var v=new Vector3[2*count]; var id=new int[6*count];
            for(int i=0;i<count;i++) {
                float a=i*Mathf.PI*2/count;
                Vector3 d=new Vector3(Mathf.Cos(a),0,Mathf.Sin(a)); v[i*2]=d*.060f; v[i*2+1]=d*.064f;
                int j=(i+1)%count, k=i*6; id[k]=i*2; id[k+1]=j*2+1; id[k+2]=i*2+1;
                id[k+3]=i*2; id[k+4]=j*2; id[k+5]=j*2+1;
            }
            m.vertices=v; m.triangles=id; m.RecalculateNormals();
            var mat=MaterialErstellen(shader,new Obj{path="Mausziel",rgba=new[]{.32f,.94f,.64f,1f}});
            mat.EnableKeyword("_EMISSION"); SetColor(mat,"_EmissionColor",new Color(.19f,.56f,.36f));
            t.gameObject.AddComponent<MeshFilter>().sharedMesh=m;
            var mr=t.gameObject.AddComponent<MeshRenderer>(); mr.sharedMaterial=mat; mr.shadowCastingMode=ShadowCastingMode.Off;
            AssetDatabase.AddObjectToAsset(m,sammler); AssetDatabase.AddObjectToAsset(mat,sammler);
            t.gameObject.SetActive(false); return t;
        }
        static void PruefeClips(HandaktionenSteuerung c) {
            if(!c.zuschlagen || !c.retten || !c.krabbeln || !c.handflaeche || !c.unterarm || !c.fliege) throw new InvalidOperationException("Rig ist unvollständig.");
            var links=c.transform.Find("Links/Handfläche"); Vector3 p=links.localPosition;
            c.zuschlagen.SampleAnimation(c.gameObject,.3f);
            if (Vector3.Distance(c.handflaeche.localPosition,new Vector3(.170f,.015f,-.021f))>.001f || Vector3.Distance(p,links.localPosition)>.00001f)
                throw new InvalidOperationException("Der Schlagclip bindet nicht korrekt an die Testhand.");
            if(!c.DarfSchlagen(new Vector2(.170f,-.021f)) || !c.DarfSchlagen(new Vector2(.275f,.058f)) || c.DarfSchlagen(c.glasMitte))
                throw new InvalidOperationException("Zielbereich oder Glasschutz stimmen nicht.");
            c.retten.SampleAnimation(c.gameObject,c.retten.length); Vector3 rettung=c.fliege.localPosition;
            c.krabbeln.SampleAnimation(c.gameObject,c.krabbeln.length);
            if(Vector3.Distance(c.fliege.localPosition,rettung)<.04f) throw new InvalidOperationException("Rettung und Krabbeln binden nicht korrekt an die Fliege.");
            c.zuschlagen.SampleAnimation(c.gameObject,0);
        }
    }
}
