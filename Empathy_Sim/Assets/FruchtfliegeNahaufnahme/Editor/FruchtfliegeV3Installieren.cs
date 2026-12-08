using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.SceneManagement;
using Fruchtfliege.Handaktionen;
using Object = UnityEngine.Object;

namespace Fruchtfliege.Nahaufnahme
{
    internal static class FruchtfliegeV3Installieren
    {
        const string Daten="Assets/FruchtfliegeNahaufnahme/Daten/";
        const string Modell=Daten+"Fruchtfliege-v3.fbx";
        internal sealed class Quelle
        {
            public GameObject prefab;
            public AnimationClip fly, crawl, idle;
            public Texture2D farbe, normal, glanz;
        }
        internal static Quelle Vorbereiten()
        {
            if (!(AssetImporter.GetAtPath(Modell) is ModelImporter imp)) throw new FileNotFoundException("Fruchtfliege-v3.fbx wurde nicht importiert.");
            bool neu = imp.animationType != ModelImporterAnimationType.Legacy || imp.avatarSetup != ModelImporterAvatarSetup.NoAvatar || !imp.importAnimation || imp.optimizeGameObjects || imp.materialImportMode != ModelImporterMaterialImportMode.None || imp.animationCompression != ModelImporterAnimationCompression.Off || imp.importCameras || imp.importLights;
            if (neu)
            {
                imp.animationType=ModelImporterAnimationType.Legacy;
                imp.avatarSetup=ModelImporterAvatarSetup.NoAvatar;
                imp.importAnimation=true;
                imp.optimizeGameObjects=false;
                imp.materialImportMode=ModelImporterMaterialImportMode.None;
                imp.animationCompression=ModelImporterAnimationCompression.Off;
                imp.importCameras=false;
                imp.importLights=false;
                imp.SaveAndReimport();
            }
            var all=AssetDatabase.LoadAllAssetsAtPath(Modell).OfType<AnimationClip>().Where(c=>!c.name.StartsWith("__preview__",StringComparison.Ordinal)).ToArray();
            var s=new Quelle {
                prefab=AssetDatabase.LoadAssetAtPath<GameObject>(Modell),
                fly=Clip(all,"Fly"), crawl=Clip(all,"Crawl"), idle=Clip(all,"Idle"),
                farbe=Textur("Fliege-v3-Farbe",TextureImporterType.Default,true),
                normal=Textur("Fliege-v3-Normal",TextureImporterType.NormalMap,false),
                glanz=Textur("Fliege-v3-Metall-Glanz",TextureImporterType.Default,false),
            };
            if (!s.prefab || !s.fly || !s.crawl || !s.idle || all.Length!=7 || !s.farbe || !s.normal || !s.glanz)
                throw new InvalidOperationException("Die FBX sollte sieben Clips und drei Texturen liefern. Gefundene Clips: "+string.Join(", ",all.Select(c=>c.name)));
            return s;
        }
        static AnimationClip Clip(AnimationClip[] c,string n) => c.FirstOrDefault(a=>string.Equals(a.name.Split('|').Last(),n,StringComparison.OrdinalIgnoreCase));
        static Texture2D Textur(string n,TextureImporterType typ,bool srgb)
        {
            var p=Daten+n+".png";
            if(AssetImporter.GetAtPath(p) is TextureImporter imp && (imp.textureType!=typ || imp.sRGBTexture!=srgb || imp.maxTextureSize!=2048))
            {
                imp.textureType=typ; imp.sRGBTexture=srgb; imp.maxTextureSize=2048; imp.mipmapEnabled=true;
                imp.alphaSource=TextureImporterAlphaSource.FromInput; imp.SaveAndReimport();
            }
            return AssetDatabase.LoadAssetAtPath<Texture2D>(p);
        }
        internal static void Anwenden(Scene scene,HandaktionenSteuerung ctrl,Quelle quelle,Shader shader,string assets)
        {
            if(!ctrl.fliege) throw new InvalidOperationException("Die bestehende Fliegenwurzel fehlt.");
            var original=ctrl.fliege.GetComponentsInChildren<Renderer>(true);
            if(original.Length!=1) throw new InvalidOperationException("In der Demo wurde genau ein ursprüngliches Fliegen-Mesh erwartet.");
            var wrapper=new GameObject("Fruchtfliege-v3 Ausrichtung").transform;
            wrapper.SetParent(ctrl.fliege,false);
            var rig=(GameObject)PrefabUtility.InstantiatePrefab(quelle.prefab,scene);
            if(!rig) throw new InvalidOperationException("Das FBX-Modell konnte nicht eingesetzt werden.");
            rig.transform.SetParent(wrapper,false);
            foreach(var a in rig.GetComponentsInChildren<Animator>(true)) { a.enabled=false; PrefabUtility.RecordPrefabInstancePropertyModifications(a); }
            foreach(var a in rig.GetComponentsInChildren<Animation>(true)) { a.enabled=false; PrefabUtility.RecordPrefabInstancePropertyModifications(a); }
            PasseAusrichtungAn(wrapper,rig.transform);
            var skins=rig.GetComponentsInChildren<SkinnedMeshRenderer>(true);
            if(skins.Length!=1 || !skins[0].sharedMesh || skins[0].bones.Length<18)
                throw new InvalidOperationException("Das importierte v3-Modell enthält nicht das erwartete Skelett mit einem Skinned Mesh.");
            var mat=new Material(shader){name="Fruchtfliege v3"};
            SetTexture(mat,"_MainTex",quelle.farbe); SetTexture(mat,"_BaseMap",quelle.farbe);
            SetTexture(mat,"_BumpMap",quelle.normal); SetTexture(mat,"_MetallicGlossMap",quelle.glanz);
            if(mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness",1);
            if(mat.HasProperty("_GlossMapScale")) mat.SetFloat("_GlossMapScale",1);
            if(mat.HasProperty("_Cull")) mat.SetFloat("_Cull",0);
            mat.EnableKeyword("_NORMALMAP"); mat.EnableKeyword("_METALLICGLOSSMAP"); mat.EnableKeyword("_METALLICSPECGLOSSMAP");
            AssetDatabase.CreateAsset(mat,assets+"/Fruchtfliege-v3.mat");
            skins[0].sharedMaterials=Enumerable.Repeat(mat,skins[0].sharedMaterials.Length).ToArray();
            skins[0].updateWhenOffscreen=true;
            PrefabUtility.RecordPrefabInstancePropertyModifications(skins[0]);

            var sync=ctrl.gameObject.AddComponent<FliegenAnimationenV3>();
            sync.rig=rig; sync.fly=quelle.fly; sync.crawl=quelle.crawl; sync.idle=quelle.idle;
            var fp=ctrl.fliege.localPosition; var fq=ctrl.fliege.localRotation; var fs=ctrl.fliege.localScale;
            var sz=ctrl.zuschlagen; var sr=ctrl.retten; var sk=ctrl.krabbeln;
            var z=Ueberlagere(sz,0,assets);
            var r=Ueberlagere(sr,1,assets);
            var k=Ueberlagere(sk,2,assets);
            AnimationClip[] aClips={z,r,k};
            for (int i=0;i<aClips.Length;i++) {
                aClips[i].SampleAnimation(ctrl.gameObject,.2f);
                if(Mathf.Abs(sync.aktionsmodus-i)>.001f || Mathf.Abs(sync.aktionszeit-.2f)>.015f)
                    throw new InvalidOperationException("Der Ablaufstatus konnte nicht an das v3-Rig gebunden werden: "+aClips[i].name);
            }
            // Reset preview transforms after testing, including the original fly root pose in this scene.
            sz.SampleAnimation(ctrl.gameObject,0);
            ctrl.fliege.SetLocalPositionAndRotation(fp,fq); ctrl.fliege.localScale=fs;
            PrefabUtility.RecordPrefabInstancePropertyModifications(ctrl.fliege);
            sync.aktionsmodus=0; sync.aktionszeit=0;
            ctrl.zuschlagen=z; ctrl.retten=r; ctrl.krabbeln=k;
            foreach(var o in original) { o.enabled=false; PrefabUtility.RecordPrefabInstancePropertyModifications(o); }
            PrefabUtility.RecordPrefabInstancePropertyModifications(ctrl);
        }
        static void SetTexture(Material m,string n,Texture2D t) { if(m.HasProperty(n)) m.SetTexture(n,t); }
        static AnimationClip Ueberlagere(AnimationClip basis,int modus,string dir)
        {
            var neu=Object.Instantiate(basis); neu.name=basis.name+"-mit-v3";
            float ende=neu.length;
            var akt=EditorCurveBinding.FloatCurve("",typeof(FliegenAnimationenV3),"aktionsmodus");
            var zeit=EditorCurveBinding.FloatCurve("",typeof(FliegenAnimationenV3),"aktionszeit");
            AnimationUtility.SetEditorCurve(neu,akt,AnimationCurve.Constant(0,ende,modus));
            AnimationUtility.SetEditorCurve(neu,zeit,AnimationCurve.Linear(0,0,ende,ende));
            AssetDatabase.CreateAsset(neu,AssetDatabase.GenerateUniqueAssetPath(dir+"/"+neu.name+".anim"));
            return neu;
        }
        static Transform Knochen(Transform rig,string name) {
            var match=rig.GetComponentsInChildren<Transform>(true).FirstOrDefault(t=>t.name==name);
            if(!match) throw new InvalidOperationException("FBX-Knochen fehlt: "+name);
            return match;
        }
        static Quaternion Rahmen(Vector3 links,Vector3 rechts,Vector3 abd)
        {
            Vector3 x=(rechts-links).normalized, d=abd-(links+rechts)*.5f;
            Vector3 z=(d-x*Vector3.Dot(x,d)).normalized;
            return Quaternion.LookRotation(z,Vector3.Cross(z,x));
        }
        static void PasseAusrichtungAn(Transform o,Transform rig)
        {
            var l=Knochen(rig,"Wing_Xneg"); var r=Knochen(rig,"Wing_Xpos"); var a=Knochen(rig,"Abdomen"); var root=Knochen(rig,"Root");
            var u=o.InverseTransformPoint(l.position); var v=o.InverseTransformPoint(r.position); var w=o.InverseTransformPoint(a.position); var h=o.InverseTransformPoint(root.position);
            // Reference anchors measured in v3's GLB, converted to the same coordinates as v2's original Unity mesh.
            var U=new Vector3(-.28515095f,.28264723f,-.10000001f);
            var V=new Vector3(.29678017f,.28296322f,-.10000001f);
            var W=new Vector3(0,0,.1f);
            var H=new Vector3(0,.1f,-.2f);
            float spannweite=Vector3.Distance(u,v);
            if(spannweite<.0001f) throw new InvalidOperationException("Die Flügelgelenke liegen im FBX übereinander.");
            float scale=Vector3.Distance(U,V)/spannweite;
            var q=Rahmen(U,V,W)*Quaternion.Inverse(Rahmen(u,v,w));
            Vector3 t=(U+V)*.5f-q*((u+v)*(.5f*scale));
            if(Vector3.Distance(t+q*(w*scale),W)>.025f || Vector3.Distance(t+q*(h*scale),H)>.025f)
            {
                // Handle importers that expose the opposite handness as a mirrored top-level model.
                var mirror=new Vector3(1,1,-1);
                u=Vector3.Scale(u,mirror); v=Vector3.Scale(v,mirror); w=Vector3.Scale(w,mirror); h=Vector3.Scale(h,mirror);
                q=Rahmen(U,V,W)*Quaternion.Inverse(Rahmen(u,v,w));
                t=(U+V)*.5f-q*((u+v)*(.5f*scale));
                if(Vector3.Distance(t+q*(w*scale),W)>.025f || Vector3.Distance(t+q*(h*scale),H)>.025f)
                    throw new InvalidOperationException("Die FBX-Größe oder Achsen stimmen nicht mit den geprüften v3-Ankern überein.");
                o.localScale=scale*mirror;
            }
            else o.localScale=Vector3.one*scale;
            o.SetLocalPositionAndRotation(t,q);
        }
    }
}
