/* Runs on this device only: photos are never sent anywhere. Models: CLIP ViT-B/32 (MIT), ORMBG (Apache-2.0); runtime: onnxruntime-web (MIT). */
importScripts('ort.wasm.min.js');
const M={clip:['https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_int8.onnx',88648877,'0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93'],
 cutout:['https://huggingface.co/onnx-community/ormbg-ONNX/resolve/034e2d884afbab897e10e78fc5bb566b29533fd6/onnx/model_int8.onnx',44315136,'905f6c0d4e10d64e9ee54216ab2ae0f6ee01f5ee017dadedaba120c4eb854714']};
const phone=/iPhone|iPad|Android/.test(navigator.userAgent)||(/Mac/.test(navigator.userAgent)&&navigator.maxTouchPoints>1);
ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;ort.env.wasm.numThreads=self.crossOriginIsolated&&!phone?Math.min(4,navigator.hardwareConcurrency||1):1;
let S={};
async function model(k){
 const[u,size,sha]=M[k],c=await caches.open('models-1').catch(()=>null),hit=await c?.match(u);if(hit)return new Uint8Array(await hit.arrayBuffer());
 const r=await fetch(u,{mode:'cors',credentials:'omit',referrerPolicy:'no-referrer'});if(!r.ok)throw new Error('download');
 const b=new Uint8Array(size),rd=r.body.getReader();let n=0,t=0;
 for(;;){const{done,value}=await rd.read();if(done)break;if(n+value.length>size)throw new Error('size');b.set(value,n);n+=value.length;if(Date.now()-t>300){t=Date.now();postMessage({k,got:n,size})}}
 const h=[...new Uint8Array(await crypto.subtle.digest('SHA-256',b))].map(x=>x.toString(16).padStart(2,'0')).join('');if(n!==size||h!==sha)throw new Error('check');
 await c?.put(u,new Response(b)).catch(()=>{});return b}
const session=async k=>S[k]||=await ort.InferenceSession.create(await model(k),{executionProviders:['wasm'],enableCpuMemArena:false,enableMemPattern:false});
const cv=(w,h)=>{const c=new OffscreenCanvas(w,h),x=c.getContext('2d',{willReadFrequently:true});x.imageSmoothingQuality='high';return[c,x]};
function chw(d,z,mu,sd){const o=new Float32Array(3*z*z);for(let i=0;i<z*z;i++)for(let j=0;j<3;j++)o[j*z*z+i]=(d[i*4+j]/255-mu[j])/sd[j];return new ort.Tensor('float32',o,[1,3,z,z])}
/* the photo on a grey square, turned r quarter turns to the left */
function square(im,r,z){const[c,x]=cv(z,z),k=z/Math.max(im.width,im.height);x.fillStyle='rgb(190,190,190)';x.fillRect(0,0,z,z);x.translate(z/2,z/2);x.rotate(-r*Math.PI/2);x.drawImage(im,-im.width*k/2,-im.height*k/2,im.width*k,im.height*k);return x.getImageData(0,0,z,z).data}
async function look(im){const s=await session('clip'),out=[];for(let r=0;r<4;r++){const e=(await s.run({pixel_values:chw(square(im,r,224),224,[.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])})).image_embeds.data,n=Math.hypot(...e);out.push(Array.from(e,v=>v/n))}return out}
const lin=v=>(v/=255)<=.04045?v/12.92:((v+.055)/1.055)**2.4,ff=t=>t>.008856?Math.cbrt(t):7.787*t+16/116;
function lab(r,g,b){r=lin(r);g=lin(g);b=lin(b);const x=ff((.412453*r+.35758*g+.180423*b)/.95047),y=ff(.212671*r+.71516*g+.072169*b),z=ff((.019334*r+.119193*g+.950227*b)/1.08883);return[116*y-16,500*(x-y),200*(y-z)]}
const pc=(a,p)=>{a.sort((x,y)=>x-y);const i=(a.length-1)*p,f=Math.floor(i);return a[f]+(a[Math.min(f+1,a.length-1)]-a[f])*(i-f)};
function tint(im,alpha){const[c,x]=cv(64,64);x.drawImage(im,0,0,64,64);const d=x.getImageData(0,0,64,64).data;let A=null;if(alpha){const[c2,x2]=cv(64,64);x2.drawImage(alpha,0,0,64,64);A=x2.getImageData(0,0,64,64).data}
 let q=[];if(A)for(let j=8;j<56;j++)for(let i=8;i<56;i++){const k=(j*64+i)*4;if(A[k+3]>150)q.push(lab(d[k],d[k+1],d[k+2]))}
 if(q.length<40){ /* no clean cut-out: leave out colors that also fill the edges of the photo (the floor, the bed) */
  const at=(i,j)=>{const k=(j*64+i)*4;return lab(d[k],d[k+1],d[k+2])},edge=[];let e=0;q=[];for(let j=0;j<64;j++)for(let i=0;i<64;i++)if((i<4||i>59||j<4||j>59)&&e++%4===0)edge.push(at(i,j));
  for(let j=12;j<52;j++)for(let i=12;i<52;i++){const v=at(i,j);if(edge.filter(g=>Math.hypot((v[0]-g[0])*.5,v[1]-g[1],v[2]-g[2])<7).length/edge.length<.08)q.push(v)}
  if(q.length<160){q=[];for(let j=16;j<48;j++)for(let i=16;i<48;i++)q.push(at(i,j))}}
 const ch=j=>q.map(v=>v[j]);return[.15,.5,.85].map(p=>pc(ch(0),p)/50).concat([.4,.5,.6].map(p=>pc(ch(1),p)/12),[.4,.5,.6].map(p=>pc(ch(2),p)/12))}
async function cutout(im){
 const z=1024,[c,x]=cv(z,z);x.drawImage(im,0,0,z,z);const s=await session('cutout'),a=(await s.run({pixel_values:chw(x.getImageData(0,0,z,z).data,z,[0,0,0],[1,1,1])})).alphas.data;
 let lo=1,hi=0;for(const v of a){if(v<lo)lo=v;if(v>hi)hi=v}const n=z*z,id=new Int32Array(n),sz=[0],st=new Int32Array(n);let some=0,mid=0;
 for(let i=0;i<n;i++){a[i]=(a[i]-lo)/(hi-lo+1e-6);if(a[i]>.12){some++;if(a[i]<.88)mid++}}
 for(let i=0;i<n;i++)if(a[i]>.5&&!id[i]){let p=0,m=0;const l=sz.length;st[p++]=i;id[i]=l;while(p){const j=st[--p];m++;const X=j%z;for(const q of[X?j-1:-1,X<z-1?j+1:-1,j-z,j+z])if(q>=0&&q<n&&!id[q]&&a[q]>.5){id[q]=l;st[p++]=q}}sz.push(m)}
 const big=Math.max(...sz);let on=0;const keep=new Uint8Array(n);for(let i=0;i<n;i++)if(id[i]&&sz[id[i]]>=.12*big){on++;const X=i%z,Y=i/z|0;for(let dy=-3;dy<=3;dy++)for(let dx=-3;dx<=3;dx++){const u=X+dx,v=Y+dy;if(u>=0&&v>=0&&u<z&&v<z&&Math.abs(dx)+Math.abs(dy)<4)keep[v*z+u]=1}}
 const raw=x.createImageData(z,z),fin=x.createImageData(z,z);let x0=z,y0=z,x1=0,y1=0;
 for(let i=0;i<n;i++){raw.data[i*4+3]=a[i]*255;const v=keep[i]*Math.min(1,Math.max(0,(a[i]-.35)/.3))*255;fin.data[i*4+3]=v;if(v>60){const X=i%z,Y=i/z|0;x0=Math.min(x0,X);x1=Math.max(x1,X);y0=Math.min(y0,Y);y1=Math.max(y1,Y)}}
 const[r1,q1]=cv(z,z);q1.putImageData(raw,0,0);const share=on/n,ok=mid/Math.max(1,some)<.3&&share>=.02&&share<=.93,color=tint(im,ok&&r1);if(!ok)return{ok,color};
 const[f1,q2]=cv(z,z);q2.putImageData(fin,0,0);const w=im.width,h=im.height,[o,y]=cv(w,h);y.drawImage(im,0,0);y.globalCompositeOperation='destination-in';y.drawImage(f1,0,0,w,h);
 const p=4,L=Math.max(0,x0/z*w-p|0),T=Math.max(0,y0/z*h-p|0),W=Math.min(w,Math.ceil((x1+1)/z*w)+p)-L,H=Math.min(h,Math.ceil((y1+1)/z*h)+p)-T,[e,g]=cv(W,H);g.drawImage(o,L,T,W,H,0,0,W,H);return{ok:true,color,image:e.transferToImageBitmap()}}
onmessage=async({data:{id,job,image}})=>{try{const r=job==='look'?{e:await look(image),color:tint(image)}:await cutout(image);postMessage({id,r},r.image?[r.image]:[])}catch(e){postMessage({id,error:String(e?.message||e)})}};
