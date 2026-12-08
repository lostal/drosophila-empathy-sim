using UnityEngine;
using UnityEngine.EventSystems;
using System;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace Fruchtfliege.Handaktionen
{
    public sealed class HandaktionenSteuerung : MonoBehaviour
    {
        public Camera zielKamera;
        public Transform rechteHand, handflaeche, unterarm, fliege, markierung;
        public Transform[] blasen;
        public AnimationClip zuschlagen, retten, krabbeln;
        public bool demoTasten = true, demoFlug = true;
        public Vector2 tischMin = new Vector2(-.52f, -.575f), tischMax = new Vector2(.52f, .435f);
        public Vector2 schlagMin = new Vector2(.045f,-.245f), schlagMax = new Vector2(.365f,.180f);
        public Vector2 glasMitte = new Vector2(-.18f,.102f);
        public float glasSchutzabstand = .205f, tischHoehe = 0f;
        public Vector2 reichweiteMitte = new Vector2(.204f,-.05f), reichweiteRadien = new Vector2(.176f,.234f);
        public float zielTempo = 1.35f;
        static readonly Vector2 ReferenzSchlag = new Vector2(.170f,-.021f);
        static readonly Vector3 ArmAnsatz = new Vector3(.347f,.041f,-.602f);
        const float KontaktZeit = .30f, Uebergang = .18f;
        public event Action<Vector3> SchlagKontakt;
        public event Action RettungGestartet;
        public event Action KrabbelnGestartet;
        public bool AktionAktiv => aktiv || rueckkehr;

        AnimationClip aktiv;
        float uhr, flugZeit;
        bool istSchlag, meldung, rueckkehr;
        Vector2 ziel = ReferenzSchlag, fixZiel = ReferenzSchlag;
        Transform[] fingerUndHand;
        PoseDaten[] uebergangVon;
        Vector3 rueckkehrOffset;
        struct PoseDaten {
            public Vector3 p, s; public Quaternion q;
            public static PoseDaten Lesen(Transform t) => new PoseDaten { p=t.localPosition,q=t.localRotation,s=t.localScale };
            public void Blenden(Transform t,float k) {
                t.localPosition=Vector3.Lerp(p,t.localPosition,k);
                t.localRotation=Quaternion.Slerp(q,t.localRotation,k);
                t.localScale=Vector3.Lerp(s,t.localScale,k);
            }
        }

        void Awake() {
            if (!zielKamera || !rechteHand || !handflaeche || !unterarm || !zuschlagen || !retten || !krabbeln) { enabled=false; return; }
            fingerUndHand=new Transform[rechteHand.childCount];
            for(int i=0;i<fingerUndHand.Length;i++) fingerUndHand[i]=rechteHand.GetChild(i);
            uebergangVon=new PoseDaten[fingerUndHand.Length];
            zuschlagen.SampleAnimation(gameObject,0);
            ZieheUnterarmNach();
            if(markierung) markierung.gameObject.SetActive(false);
        }

        public bool DarfSchlagen(Vector2 punkt) {
            if (punkt.x<schlagMin.x || punkt.x>schlagMax.x || punkt.y<schlagMin.y || punkt.y>schlagMax.y) return false;
            if (punkt.x<tischMin.x+.10f || punkt.x>tischMax.x-.10f || punkt.y<tischMin.y+.10f || punkt.y>tischMax.y-.14f) return false;
            if ((punkt-glasMitte).sqrMagnitude<glasSchutzabstand*glasSchutzabstand) return false;
            Vector2 rel=punkt-reichweiteMitte;
            rel=new Vector2(rel.x/Mathf.Max(.01f,reichweiteRadien.x),rel.y/Mathf.Max(.01f,reichweiteRadien.y));
            return rel.sqrMagnitude<=1f;
        }
        public bool VersucheMausziel(Vector2 pixel,out Vector2 punkt) {
            Ray ray=zielKamera.ScreenPointToRay(pixel);
            Plane plane=new Plane(transform.up,transform.TransformPoint(new Vector3(0,tischHoehe,0)));
            punkt=default;
            if (!plane.Raycast(ray,out float abstand)) return false;
            Vector3 p=transform.InverseTransformPoint(ray.GetPoint(abstand));
            punkt=new Vector2(p.x,p.z);
            return DarfSchlagen(punkt);
        }
        public bool SpieleSchlag(Vector2 punkt) {
            if(aktiv || rueckkehr || !DarfSchlagen(punkt)) return false;
            fixZiel=punkt;
            StartAktion(zuschlagen,true);
            return true;
        }
        public bool SpieleRettung() {
            if(aktiv || rueckkehr) return false;
            StartAktion(retten,false); RettungGestartet?.Invoke(); return true;
        }
        public bool SpieleKrabbeln() {
            if(aktiv || rueckkehr) return false;
            StartAktion(krabbeln,false); KrabbelnGestartet?.Invoke(); return true;
        }
        void SpeichereHandpose() {
            // Store in the animation root frame so we can change strike offsets without a jump.
            Vector3 offset=rechteHand.localPosition;
            for(int i=0;i<fingerUndHand.Length;i++) {
                uebergangVon[i]=PoseDaten.Lesen(fingerUndHand[i]);
                uebergangVon[i].p+=offset;
            }
        }
        void BlendeHand(float gewicht) {
            Vector3 offset=rechteHand.localPosition;
            for(int i=0;i<fingerUndHand.Length;i++) {
                PoseDaten p=uebergangVon[i]; p.p-=offset; p.Blenden(fingerUndHand[i],gewicht);
            }
        }
        void StartAktion(AnimationClip clip,bool schlag) {
            SpeichereHandpose(); aktiv=clip; istSchlag=schlag; uhr=-Uebergang; meldung=false;
        }
        void SetzeSchlagOffset(Vector2 punkt) {
            Vector2 a=punkt-ReferenzSchlag;
            rechteHand.localPosition=new Vector3(a.x,tischHoehe,a.y);
        }
        void ZieheUnterarmNach() {
            Vector3 gelenk=handflaeche.localPosition+handflaeche.localRotation*new Vector3(0,-.001f,-.043f);
            Vector3 armBasis=ArmAnsatz-rechteHand.localPosition;
            Vector3 richtung=gelenk-armBasis;
            unterarm.localPosition=(gelenk+armBasis)*.5f;
            unterarm.localRotation=Quaternion.FromToRotation(Vector3.up,richtung.normalized);
            unterarm.localScale=new Vector3(.030f,richtung.magnitude*.5f+.026f,.030f);
        }
        void ZeigeMarkierung(bool an,Vector2 p) {
            if(!markierung) return;
            markierung.gameObject.SetActive(an);
            if(an) markierung.localPosition=new Vector3(p.x,tischHoehe+.003f,p.y);
        }
        void BlasenBewegen(float zeit) {
            if (blasen==null) return;
            for (int i=0;i<blasen.Length;i++) {
                if(!blasen[i]) continue;
                float phase=Mathf.Repeat(zeit*.67f+.61803f*i,1);
                Vector3 p=blasen[i].localPosition; p.y=.103f+.047f*phase; blasen[i].localPosition=p;
            }
        }
        void FliegeSchweben(float t) {
            if(!demoFlug || !fliege) return;
            fliege.localPosition=new Vector3(.12f+.05f*Mathf.Sin(t*1.7f),.030f+.006f*Mathf.Sin(t*4.8f),-.12f+.035f*Mathf.Sin(t*1.3f+.8f));
            fliege.localRotation=Quaternion.Euler(0,-10f+25f*Mathf.Sin(t*1.7f),0);
        }
        static void Eingabe(out Vector2 p,out bool maus,out bool klick,out bool r,out bool k) {
            p=default; maus=klick=r=k=false;
#if ENABLE_INPUT_SYSTEM
            if(Mouse.current!=null){p=Mouse.current.position.ReadValue();maus=true;klick=Mouse.current.leftButton.wasPressedThisFrame;}
            if(Keyboard.current!=null){r=Keyboard.current.rKey.wasPressedThisFrame;k=Keyboard.current.kKey.wasPressedThisFrame;}
#elif ENABLE_LEGACY_INPUT_MANAGER
            p=Input.mousePosition; maus=true; klick=Input.GetMouseButtonDown(0); r=Input.GetKeyDown(KeyCode.R); k=Input.GetKeyDown(KeyCode.K);
#endif
        }
        void Update() {
            float dt=Time.deltaTime; flugZeit+=dt; BlasenBewegen(flugZeit);
            if (aktiv) {
                Vector3 vorherPos=fliege?fliege.localPosition:Vector3.zero;
                Quaternion vorherRot=fliege?fliege.localRotation:Quaternion.identity;
                uhr+=dt;
                if(istSchlag) SetzeSchlagOffset(fixZiel); else rechteHand.localPosition=Vector3.zero;
                aktiv.SampleAnimation(gameObject,Mathf.Clamp(uhr,0,aktiv.length));
                if(uhr<0) {
                    float t=Mathf.SmoothStep(0,1,1+uhr/Uebergang);
                    BlendeHand(t);
                    if(!istSchlag && fliege) {
                        fliege.localPosition=Vector3.Lerp(vorherPos,fliege.localPosition,t);
                        fliege.localRotation=Quaternion.Slerp(vorherRot,fliege.localRotation,t);
                    }
                }
                if(istSchlag) {
                    ZieheUnterarmNach(); FliegeSchweben(flugZeit);
                    if(!meldung && uhr>=KontaktZeit) {
                        meldung=true;
                        SchlagKontakt?.Invoke(transform.TransformPoint(new Vector3(fixZiel.x,tischHoehe,fixZiel.y)));
                    }
                }
                ZeigeMarkierung(istSchlag,fixZiel);
                if(uhr>=aktiv.length) {
                    SpeichereHandpose(); rueckkehrOffset=rechteHand.localPosition;
                    aktiv=null; rueckkehr=true; uhr=0;
                }
                return;
            }
            if (EventSystem.current != null && EventSystem.current.IsPointerOverGameObject()) {
                SetzeSchlagOffset(ziel);
                zuschlagen.SampleAnimation(gameObject,0);
                ZieheUnterarmNach();
                ZeigeMarkierung(false,ziel);
                FliegeSchweben(flugZeit);
                return;
            }
            Eingabe(out Vector2 pixel,out bool maus,out bool klick,out bool r,out bool k);
            Vector2 punkt=default;
            bool gueltig=maus && VersucheMausziel(pixel,out punkt);
            if(gueltig) ziel=Vector2.MoveTowards(ziel,punkt,zielTempo*dt);
            if(rueckkehr) {
                uhr+=dt; float t=Mathf.SmoothStep(0,1,uhr/Uebergang);
                SetzeSchlagOffset(ziel);
                rechteHand.localPosition=Vector3.Lerp(rueckkehrOffset,rechteHand.localPosition,t);
                zuschlagen.SampleAnimation(gameObject,0); BlendeHand(t); ZieheUnterarmNach();
                ZeigeMarkierung(false,ziel);
                if(uhr>=Uebergang) rueckkehr=false;
                return;
            }
            if(demoTasten && ((r && SpieleRettung()) || (k && SpieleKrabbeln()))) return;
            if(klick && gueltig && SpieleSchlag(punkt)) return;
            SetzeSchlagOffset(ziel); zuschlagen.SampleAnimation(gameObject,0); ZieheUnterarmNach();
            ZeigeMarkierung(gueltig,punkt); FliegeSchweben(flugZeit);
        }
    }
}
