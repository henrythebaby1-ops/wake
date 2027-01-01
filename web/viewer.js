import * as T from 'three'
import { guide, save } from './guide.js'
import { modeler } from './model.js'
import { guesser } from './guess.js'
import { polisher } from './polish.js'
import { player, soundOf } from './replay.js'
T.ColorManagement.enabled = false
const $ = id => document.getElementById(id), replay = document.documentElement.dataset.replay     // set on the website
let got = false                                            // the website is still downloading a model
let mode = ''                                              // on the website: computer or test
const V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z), clamp = T.MathUtils.clamp
const calm = matchMedia('(prefers-reduced-motion:reduce)').matches

// ---------------------------------------------------------------- renderer
const canvas = $('view')
const gl = new T.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' })
gl.outputColorSpace = T.LinearSRGBColorSpace; gl.autoClear = false; gl.info.autoReset = false
const cam = new T.PerspectiveCamera(58, 1, .02, 400), world = new T.Scene(), over = new T.Scene()
const rt = new T.WebGLRenderTarget(4, 4, { depthBuffer: true, minFilter: T.NearestFilter, magFilter: T.NearestFilter })
rt.depthTexture = new T.DepthTexture(4, 4, T.UnsignedIntType)

const U = { open: { value: 1 }, cut: { value: 1e6 }, soft: { value: 1 }, eye: { value: V() }, ego: { value: V() }, tube: { value: 0 }, px: { value: 1 }, size: { value: 1.1 }, now: { value: 0 }, done: { value: 0 }, net: { value: 0 }, cell: { value: .1 } }
// Scan grid: squares of a fixed size in the world, with a dot where the lines meet. g: place, n: surface normal, px: size of a pixel there
const GRID = `uniform float net,cell;vec3 grid(vec3 c,vec3 g,vec3 n,float px){
  float s=cell*exp2(max(0.,ceil(log2(px*16./cell))));vec3 q=abs(fract(g/s+.5)-.5)*s,k=sqrt(max(vec3(0.),1.-n*n)),w=smoothstep(.4,.7,k);q=q/max(k,.3)/px;
  vec3 on=(1.-smoothstep(.45,1.25,q))*w;float D=99.;if(min(w.x,w.y)>.5)D=min(D,length(q.xy));if(min(w.y,w.z)>.5)D=min(D,length(q.yz));if(min(w.x,w.z)>.5)D=min(D,length(q.xz));
  vec3 b=mix(mix(c,vec3(dot(c,vec3(.3,.6,.1))),.35),vec3(.16,.36,.98),max(on.x,max(on.y,on.z))*.85);b=mix(b,vec3(.06,.12,.42),1.-smoothstep(2.4,3.2,D));return mix(c,mix(b,vec3(1.),1.-smoothstep(1.1,1.8,D)),net);}`
// Each point is a small disc lying on its surface. Seen from behind it vanishes, so walls and ceilings never block the view inside.
// It carries the piece of the keyframe's photo that was seen there, projected back along the camera's rays.
const cloudVS = `precision highp float;in vec4 position,color,normal;uniform float done;uniform mat4 modelViewMatrix,projectionMatrix,modelMatrix;uniform vec3 eye,ego;
uniform float px,size,now,open,cut,soft,tube;uniform vec3 lo,ext;uniform float rad,grow,born,reach,ms,photo;uniform vec2 lens,tex;out vec3 c;out vec3 f;out vec2 r;out vec2 uv0;out vec4 du;out float mixed;out float lod;flat out vec3 wg,wa,wb,wn;flat out float wp;
void main(){
  vec3 p=lo+position.xyz*ext;vec4 v=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*v;
  vec3 n=normalize(mat3(modelViewMatrix)*normal.xyz),e=-normalize(v.xyz);float face=dot(n,e);
  float t=clamp((now-born)*4.-length(p)/reach*.8,0.,1.);t=1.-(1.-t)*(1.-t);     // new surface sweeps outwards
  float s=t*mix(1.,smoothstep(-.03,.07,face),open);
  // and nothing above the phone, or between it and the viewer, is in the way
  vec3 g=(modelMatrix*vec4(p,1.)).xyz,l=ego-eye;float k=dot(g-eye,l)/dot(l,l);s*=1.-step(cut+soft*.5,g.y);
  if(tube>0.&&k<.9)s*=step(tube*.75,length(g-eye-l*clamp(k,0.,1.))/(.4+.6*max(k,0.)));      // cut clean, never faded into dots
  r=v.xy/v.z;
  gl_PointSize=min(max(2.*position.w*rad*ms*size*grow*s*px/-v.z*sqrt(1.+dot(r,r)),1.3),px*.12);
  if(position.w==0.||done*normal.w>.004||s<.04||v.z>-.02)gl_Position=vec4(2.,2.,2.,1.);
  float w=n.z+dot(n.xy,r);if(w<0.){n=-n;w=-w;}f=vec3(n.xy,max(w,.12));        // tilt as seen along this ray
  vec3 a=mix(vec3(.18,.38,.9),color.rgb,t);c=a;
  float R=gl_PointSize*-v.z/(2.*px*sqrt(1.+dot(r,r)));uv0=p.xy/p.z*lens+.5;mat3 back=transpose(mat3(modelViewMatrix))/(ms*ms);
  vec2 g1=-f.xy/f.z;vec3 A=back*vec3(vec2(1.,0.)+r*g1.x,g1.x)*R,B=back*vec3(vec2(0.,1.)+r*g1.y,g1.y)*R;
  du=vec4((A.xy-p.xy*A.z/p.z)/p.z*lens,(B.xy-p.xy*B.z/p.z)/p.z*lens);
  mat3 W=mat3(modelMatrix);wg=g;wa=W*A;wb=W*B;wn=normalize(W*normal.xyz);wp=-v.z/px;
  lod=log2(max(max(length(du.xy*tex),length(du.zw*tex))*2./gl_PointSize,.01));mixed=photo*t;
  // a patch the camera only saw from the side, or from far away, turns into a smear up close: a small gap looks better
  float graze=abs(dot(normalize(normal.xyz),normalize(p))),wide=gl_PointSize/px;
  if(wide>mix(.025,.16,smoothstep(.1,.45,graze))&&lod<-1.6)gl_Position=vec4(2.,2.,2.,1.);}`
const cloudFS = `precision highp float;flat in vec3 wg,wa,wb,wn;flat in float wp;${GRID}uniform sampler2D shot;uniform vec3 gain;in vec3 c;in vec3 f;in vec2 r;in vec2 uv0;in vec4 du;in float mixed;in float lod;out vec4 o;void main(){vec2 q=(gl_PointCoord*2.-1.)*sqrt(1.+dot(r,r));q.y=-q.y;float d=-dot(f.xy,q)/f.z;vec2 k=uv0+du.xy*q.x+du.zw*q.y;vec3 G=wg+wa*q.x+wb*q.y;q+=r*d;if(dot(q,q)+d*d>1.)discard;
  o=vec4(mixed>0.?mix(c,textureLod(shot,clamp(k,.002,.998),lod-.35).rgb*gain,mixed):c,1.);if(net>0.)o.rgb=grid(o.rgb,G,wn,wp);}`

// Neighbouring points of one photo joined into real surface; the discs above are only left along its rim
const joinVS = `precision highp float;in vec4 position,color,normal;uniform mat4 modelViewMatrix,projectionMatrix,modelMatrix;uniform vec3 lo,ext;uniform float done,now,born,reach;out vec3 p;out vec3 g;out vec3 c;out float live,t;
void main(){p=lo+position.xyz*ext;c=color.rgb;live=position.w==0.||done*normal.w>.004?0.:1.;t=clamp((now-born)*4.-length(p)/reach*.8,0.,1.);t=1.-(1.-t)*(1.-t);g=(modelMatrix*vec4(p,1.)).xyz;gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);}`
const joinFS = `precision highp float;${GRID}uniform float px;uniform sampler2D shot;uniform vec3 gain,eye,ego;uniform vec2 lens;uniform float cut,soft,tube,photo;in vec3 p;in vec3 g;in vec3 c;in float live,t;out vec4 o;
void main(){if(live<.5)discard;vec3 l=ego-eye;float k=dot(g-eye,l)/dot(l,l),s=t*(1.-smoothstep(cut,cut+soft,g.y));if(tube>0.&&k<.9)s*=smoothstep(tube*.5,tube,length(g-eye-l*clamp(k,0.,1.))/(.4+.6*max(k,0.)));
  if(s<.5)discard;
  vec3 a=mix(vec3(.18,.38,.9),c,t);o=vec4(clamp(mix(a,texture(shot,p.xy/p.z*lens+.5).rgb*gain,photo*t),0.,1.),1.);if(net>0.)o.rgb=grid(o.rgb,g,normalize(cross(dFdx(g),dFdy(g))),length(g-eye)/px);}`

// The finished world: one continuous surface, in patches that each carry one photo
const skinVS = `precision highp float;in vec4 position,color;uniform mat4 modelViewMatrix,projectionMatrix,modelMatrix;uniform vec3 lo,ext;out vec3 p;out vec3 g;out vec4 d;
void main(){p=lo+position.xyz*ext;d=color;g=(modelMatrix*vec4(p,1.)).xyz;gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);}`
const skinFS = `precision highp float;${GRID}uniform float px;uniform sampler2D shot;uniform vec3 gain,eye,ego;uniform vec2 lens;uniform float cut,soft,tube,photo,done;in vec3 p;in vec3 g;in vec4 d;out vec4 o;
void main(){if(d.a<-.012)discard;vec3 l=ego-eye;float k=dot(g-eye,l)/dot(l,l),s=1.-smoothstep(cut,cut+soft,g.y);if(tube>0.&&k<.9)s*=smoothstep(tube*.5,tube,length(g-eye-l*clamp(k,0.,1.))/(.4+.6*max(k,0.)));
  if(s<.5)discard;if(done<1.){vec2 q=floor(gl_FragCoord.xy);if(done<=fract(52.9829189*fract(dot(q,vec2(.06711056,.00583715))))+.001)discard;}
  o=vec4(clamp(texture(shot,p.xy/p.z*lens+.5).rgb*gain+d.rgb*127./255.,0.,1.),1.);if(net>0.)o.rgb=grid(o.rgb,g,normalize(cross(dFdx(g),dFdy(g))),length(g-eye)/px);}`

// Places no picture reached: the texture around them carried on, or at least its colours
const fillVS = skinVS.replace('in vec4 position,color;', 'in vec4 position,color;in vec2 uv;out vec2 w;').replace('d=color;', 'd=color;w=uv;')
const fillFS = skinFS.replace('texture(shot,p.xy/p.z*lens+.5).rgb*gain+d.rgb*127./255.', 'mix(d.rgb,texture(shot,w).rgb,step(.5,d.a)*photo)').replace('if(d.a<-.012)discard;', '').replace('in vec4 d;', 'in vec4 d;in vec2 w;')

// Shading from depth alone: darkens creases, closes hairline gaps, fades into the sky
const post = new T.ShaderMaterial({
  depthTest: false, depthWrite: false,
  uniforms: { tc: { value: rt.texture }, td: { value: rt.depthTexture }, res: { value: new T.Vector2() }, nf: { value: new T.Vector2() }, r: { value: 1 }, far: { value: 60 }, sky: { value: new T.Color() }, low: { value: new T.Color() }, tilt: { value: new T.Vector2() } },
  vertexShader: `varying vec2 u;void main(){u=uv;gl_Position=vec4(position.xy,0.,1.);}`,
  fragmentShader: `varying vec2 u;uniform sampler2D tc,td;uniform vec2 res,nf,tilt;uniform float r,far;uniform vec3 sky,low;
  float z(vec2 q){float d=texture2D(td,q).x;return nf.x*nf.y/(nf.y-d*(nf.y-nf.x));}
  void main(){
    vec3 bg=mix(low,sky,smoothstep(-.35,.25,(u.y-.5)*tilt.x+tilt.y));
    float d=z(u),s=0.,n=0.;vec3 a=vec3(0.);float dn=0.;bool e=d>nf.y*.98;float l=log2(d);
    for(int i=0;i<8;i++){float k=float(i)*.7854;vec2 q=u+vec2(cos(k),sin(k))*r*(i%2==0?1.:1.7)/res;float m=z(q);
      if(m<nf.y*.98){n+=1.;if(e)a+=texture2D(tc,q).rgb;dn+=m;s+=max(0.,l-log2(m)-.012);}}
    if(e&&n<5.){gl_FragColor=vec4(bg,1.);return;}
    vec3 c=e?a/n:texture2D(tc,u).rgb;if(e){d=dn/n;s=0.;}
    c*=exp(-min(s,1.2)*.2);
    gl_FragColor=vec4(mix(c,bg,smoothstep(far*.55,far,d)),1.);}` })
const quad = new T.Mesh(new T.PlaneGeometry(2, 2), post); quad.frustumCulled = false
const postScene = new T.Scene().add(quad), postCam = new T.Camera()
const dark = matchMedia('(prefers-color-scheme:dark)')
const paint = () => { post.uniforms.sky.value.set(dark.matches ? '#1b1e21' : '#eceeef'); post.uniforms.low.value.set(dark.matches ? '#0f1112' : '#cfd3d5') }
dark.addEventListener('change', paint); paint()

// ---------------------------------------------------------------- the phone and its trail
const blue = new T.Color('#2f62e6')
const trailMat = new T.ShaderMaterial({
  transparent: true, depthTest: false, side: T.DoubleSide, uniforms: { col: { value: blue } }, vertexShader: `attribute vec2 e;varying vec2 k;void main(){k=e;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
  fragmentShader: `uniform vec3 col;varying vec2 k;void main(){float w=1.-smoothstep(.72,1.,abs(k.x));gl_FragColor=vec4(col,w*mix(.14,.8,k.y));}` })
const trail = new T.Mesh(new T.BufferGeometry(), trailMat); trail.frustumCulled = false; over.add(trail)
const ego = new T.Group(); ego.visible = false; over.add(ego)
const lens = new T.Mesh(new T.BufferGeometry(), new T.MeshBasicMaterial({ transparent: true, depthTest: false, side: T.DoubleSide }))
const videoTex = new T.CanvasTexture($('video')); videoTex.generateMipmaps = false; videoTex.minFilter = T.LinearFilter; lens.material.map = videoTex
const edges = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({ color: blue, depthTest: false }))
const dot = new T.Mesh(new T.SphereGeometry(1, 24, 16), new T.MeshBasicMaterial({ color: blue, depthTest: false }))
ego.add(lens, edges, dot); lens.renderOrder = 1; edges.renderOrder = 2; dot.renderOrder = 3; trail.renderOrder = 0
const foot = new T.Mesh(new T.RingGeometry(.6, 1, 40).rotateX(-Math.PI / 2), new T.MeshBasicMaterial({ color: blue, transparent: true, opacity: .8, depthTest: false })); foot.visible = false; over.add(foot)
function shapeLens(f, w, h) {
  const d = .42 * unit, x = d * w / 2 / f, y = d * h / 2 / f, c = [[-x, y], [x, y], [x, -y], [-x, -y]]
  lens.geometry.dispose(); lens.geometry = new T.PlaneGeometry(2 * x, 2 * y); lens.position.z = -d
  const p = []; c.forEach((a, i) => { const b = c[(i + 1) % 4]; p.push(0, 0, 0, a[0], a[1], -d, a[0], a[1], -d, b[0], b[1], -d) })
  edges.geometry.dispose(); edges.geometry = new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute(p, 3)); dot.scale.setScalar(.035 * unit)
  lens.key = [f, w, h, unit].join()
}

// ---------------------------------------------------------------- world state
let unit = 1, path = [], floors = [], floor = -1.4, chunks = new Map(), poses = [], pose = null, hasEgo = false, total = 0
const egoP = V(), egoQ = new T.Quaternion(), fwd = V()
const flip = new T.Matrix4().makeScale(1, -1, -1)     // camera axes: y down, z forward -> three's y up, z back
function clear() {
  stroll.forget(); way.clear(); deck.clear(); newest = null; strip(); hunch.clear(); veils = null; $('finish').hidden = true; shine.show(false)
  chunks.forEach(drop)
  chunks.clear(); path = []; floors = []; poses = []; pose = null; hasEgo = false; ego.visible = foot.visible = false; total = 0; floor = -1.4; drawTrail()
}
function addChunk(h, buf, at) {
  const old = chunks.get(h.id); if (old) { drop(old); total -= old.n }
  const q = new Uint16Array(buf, at, h.n * 4), g = new T.BufferGeometry()
  g.setAttribute('position', new T.BufferAttribute(q, 4, true)); g.setAttribute('color', new T.BufferAttribute(new Uint8Array(buf, at + h.n * 8, h.n * 4), 4, true)); g.setAttribute('normal', new T.BufferAttribute(new Int8Array(buf, at + h.n * 12, h.n * 4), 4, true))
  const lo = V(...h.lo), ext = V(...h.size); g.boundingSphere = new T.Sphere(lo.clone().addScaledVector(ext, .5), ext.length() / 2)
  if (!chunks.size && h.n) unit = clamp(h.r50 * 200 / 3, .05, 50)
  if (!old) newest = h.id
  const mesh = new T.Points(g, new T.RawShaderMaterial({ glslVersion: T.GLSL3, vertexShader: cloudVS, fragmentShader: cloudFS, uniforms: { ...U, lo: { value: lo }, ext: { value: ext }, rad: { value: h.rad }, grow: { value: 1 }, born: { value: calm ? -99 : U.now.value }, reach: { value: Math.max(ext.z, .01) }, ms: { value: 1 }, photo: { value: 0 }, lens: { value: new T.Vector2(...h.lens || [1, 1]) }, tex: { value: new T.Vector2(1, 1) }, shot: { value: blank }, gain: { value: V(...h.gain || [1, 1, 1]) } } }))
  mesh.matrixAutoUpdate = false; mesh.matrix.fromArray(h.m); mesh.frustumCulled = false
  const c = { h, mesh, at: old ? old.at : deck.tick(), n: h.n, r50: h.r50, ball: new T.Sphere() }; place(c); join(c); chunks.set(h.id, c); world.add(mesh); total += h.n
  if (chunks.size === 2) { $('empty').hidden = true; greet() } hunch.tell(); $('finish').hidden = chunks.size < 6; if (h.photo) develop(c, c.shot = new Blob([new Uint8Array(buf, at + h.n * 16, h.photo)], { type: 'image/jpeg' }))
  // floor height near the camera, for the trail
  if (h.n > 500) {
    const p = V(), o = V().setFromMatrixPosition(mesh.matrix), ys = []
    for (let i = 0; i < h.n; i += Math.ceil(h.n / 700)) { p.set(q[i * 4], q[i * 4 + 1], q[i * 4 + 2]).divideScalar(65535).multiply(ext).add(lo).applyMatrix4(mesh.matrix); if (Math.hypot(p.x - o.x, p.z - o.z) < 3.5 * unit) ys.push(p.y - o.y) }
    if (ys.length > 40) { const y = ys.sort((a, b) => a - b)[ys.length * .06 | 0]; if (y < -.25 * unit) floor += (y - floor) * (floors.length ? .25 : 1) }
  }
}
// Photos are kept smaller in very large worlds, so graphics memory stays bounded
const blank = new T.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1); blank.needsUpdate = true
async function develop(c, blob) {
  let b = await createImageBitmap(blob).catch(() => null); if (!b) return
  const skin = skins.has(c.h.id), most = c.res = (c.n < 4000 && !skin) || chunks.size > 320 ? 400 : chunks.size > 130 ? 640 : 960, k = most / Math.max(b.width, b.height)
  if (k < 1) { const s = await createImageBitmap(b, { resizeWidth: Math.round(b.width * k), resizeHeight: Math.round(b.height * k), resizeQuality: 'medium' }); b.close(); b = s }
  if (!world.children.includes(c.mesh)) return b.close(); c.photo?.dispose()
  const t = new T.Texture(b); t.flipY = false; t.generateMipmaps = true; t.minFilter = T.LinearMipmapLinearFilter; t.magFilter = T.LinearFilter; t.anisotropy = 8; t.needsUpdate = true; t.onUpdate = () => { t.onUpdate = null; b.close() }
  const u = c.mesh.material.uniforms; u.tex.value.set(b.width, b.height); u.shot.value = c.photo = t; c.fade = U.now.value; gl.initTexture(t)
}
/** Which pixel of its photo each point came from; undefined when that is unclear. */
function lattice(h, q) {
  const all = h.grid ? [h.grid] : [280, 336, 448, 512].map(l => h.lens[1] > h.lens[0] ? [l, l * 3 / 4] : [l * 3 / 4, l]), step = Math.max(1, h.n / 400 | 0); let best, off = .12
  const at = (i, k) => (h.lo[k] + q[i * 4 + k] / 65535 * h.size[k])
  for (const [w, g] of all) { let s = 0, n = 0; for (let i = 0; i < h.n; i += step, n++) { const z = at(i, 2), x = (at(i, 0) / z * h.lens[0] + .5) * w - .5, y = (at(i, 1) / z * h.lens[1] + .5) * g - .5; s += Math.abs(x - Math.round(x)) + Math.abs(y - Math.round(y)) } if (s / n / 2 < off) { off = s / n / 2; best = [w, g] } }
  return best
}
/** Join neighbouring points into triangles. Leaves the discs only along the edge, where they round off the steps. */
function join(c) {
  const { h, mesh } = c, g = mesh.geometry.attributes, q = g.position.array, size = h.n > 200 && h.lens && lattice(h, q); if (!size) return
  let [W, H] = size, at = new Int32Array(W * H).fill(-1); const z = new Float32Array(h.n)
  for (let i = 0; i < h.n; i++) { z[i] = h.lo[2] + q[i * 4 + 2] / 65535 * h.size[2]; const x = Math.round(((h.lo[0] + q[i * 4] / 65535 * h.size[0]) / z[i] * h.lens[0] + .5) * W - .5), y = Math.round(((h.lo[1] + q[i * 4 + 1] / 65535 * h.size[1]) / z[i] * h.lens[1] + .5) * H - .5); if (x >= 0 && y >= 0 && x < W && y < H) at[y * W + x] = i }
  let next = 0, thin = false; for (let i = 0; i < at.length - 1; i++) if (at[i] >= 0 && at[i + 1] >= 0) next++
  if (next < h.n * .7) {                                                  // a thinned-out copy: one point in every two by two pixels
    const w = W >> 1, g = H >> 1, t = new Int32Array(w * g).fill(-1); for (let y = 0; y < g * 2; y++) for (let x = 0; x < w * 2; x++) { const i = at[y * W + x]; if (i >= 0) t[(y >> 1) * w + (x >> 1)] = i } at = t; W = w; H = g; thin = true
  }
  const owner = new Uint8Array(h.n); if (thin) for (let i = 0; i < h.n; i++) owner[i] = 1; for (const i of at) if (i >= 0) owner[i] = 0      // points left out because another stands for them
  const was = at.slice(); for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const k = y * W + x; if (was[k] >= 0) continue; const s = [was[k - 1], was[k + 1], was[k - W], was[k + W]].filter(i => i >= 0); if (s.length > 2) at[k] = s[0] }      // a lone missing point: let its neighbour reach across
  const ix = new Uint32Array(W * H * 6), around = new Uint8Array(h.n); let n = 0
  const tri = (a, b, d) => { if (a === b || b === d || a === d) return; const lo = Math.min(z[a], z[b], z[d]); if (Math.max(z[a], z[b], z[d]) - lo > .07 * lo) return; ix[n++] = a; ix[n++] = b; ix[n++] = d; around[a]++; around[b]++; around[d]++ }
  for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
    const k = y * W + x, a = at[k], b = at[k + 1], d = at[k + W], e = at[k + W + 1], m = (a >= 0) + (b >= 0) + (d >= 0) + (e >= 0); if (m < 3) continue
    if (m === 4) { tri(a, d, b); tri(b, d, e) } else if (a < 0) tri(b, d, e); else if (e < 0) tri(a, d, b); else if (b < 0) tri(a, d, e); else tri(a, e, b)
  }
  if (n < 300) return; const rim = []; for (let i = 0; i < h.n; i++) if (around[i] < (thin ? 6 : 5) && (around[i] || !thin || !owner[i])) rim.push(i)
  const share = index => { const s = new T.BufferGeometry(); for (const k in g) s.setAttribute(k, g[k]); s.setIndex(index); s.boundingSphere = mesh.geometry.boundingSphere; return s }, u = mesh.material.uniforms
  const skin = new T.Mesh(share(new T.BufferAttribute(ix.slice(0, n), 1)), new T.RawShaderMaterial({ glslVersion: T.GLSL3, vertexShader: joinVS, fragmentShader: joinFS, uniforms: u }))
  const edge = new T.Points(share(new T.BufferAttribute(new Uint32Array(rim), 1)), new T.RawShaderMaterial({ glslVersion: T.GLSL3, vertexShader: cloudVS, fragmentShader: cloudFS, uniforms: { ...u, size: { value: thin ? .75 : .9 }, grow: { value: 1 } } }))
  c.solid = [skin, edge]; c.tris = n / 3; for (const o of c.solid) { o.frustumCulled = false; o.visible = false; mesh.add(o) }
}
function drop(c) { c.solid?.forEach(o => { o.geometry.dispose(); o.material.dispose() }); world.remove(c.mesh); c.mesh.geometry.dispose(); c.mesh.material.dispose(); c.photo?.dispose() }
function place(c) { c.mesh.matrixWorldNeedsUpdate = true; const s = Math.hypot(...c.mesh.matrix.elements.slice(0, 3)); c.ms = c.mesh.material.uniforms.ms.value = s; c.ball.copy(c.mesh.geometry.boundingSphere).applyMatrix4(c.mesh.matrix) }
function hide(id, idx) {
  const c = chunks.get(id); if (!c) return; const a = c.mesh.geometry.attributes.position
  let lo = 1e9, hi = 0; for (const i of idx) if (i < c.n) { a.array[i * 4 + 3] = 0; lo = Math.min(lo, i); hi = Math.max(hi, i) }
  if (hi >= lo) { a.addUpdateRange(lo * 4, (hi - lo + 1) * 4); a.needsUpdate = true }
}
// ---- the finished surface
let fill = null, filling = null
const skins = new Map(); let looks = true, parts = null
const dress = () => { finished = skins.size > 0 && looks; $('finish').setAttribute('aria-pressed', finished) }
let finished = false
function strip() { skins.forEach(m => { m.parent?.remove(m); m.geometry.dispose(); m.material.dispose() }); skins.clear(); parts = null; if (fill) { world.remove(fill); fill.geometry.dispose(); fill.material.dispose(); fill = null } chunks.forEach(c => { const a = c.mesh.geometry.attributes.normal; if (c.veiled) { for (let i = 3; i < a.array.length; i += 4) a.array[i] = 0; a.needsUpdate = true; c.veiled = null } }); dress() }
function addSkin(h, buf, at) {
  const c = chunks.get(h.id); if (!c) return
  const g = new T.BufferGeometry(), nv = h.nv, nt = h.nt; let k = at
  g.setAttribute('position', new T.BufferAttribute(new Uint16Array(buf.slice(k, k += nv * 8)), 4, true)); g.setAttribute('color', new T.BufferAttribute(new Int8Array(buf.slice(k, k += nv * 4)), 4, true))
  g.setIndex(new T.BufferAttribute(h.wide ? new Uint32Array(buf.slice(k, k + nt * 12)) : new Uint16Array(buf.slice(k, k + nt * 6)), 1))
  const lo = V(...h.lo), ext = V(...h.size); g.boundingSphere = new T.Sphere(lo.clone().addScaledVector(ext, .5), ext.length() / 2)
  const u = c.mesh.material.uniforms, m = new T.Mesh(g, new T.RawShaderMaterial({ glslVersion: T.GLSL3, vertexShader: skinVS, fragmentShader: skinFS, uniforms: { ...U, lo: { value: lo }, ext: { value: ext }, lens: u.lens, gain: u.gain, shot: u.shot, photo: u.photo } }))
  m.matrixAutoUpdate = false; m.matrix = c.mesh.matrix; m.matrixWorldNeedsUpdate = true; m.frustumCulled = false; m.userData = { raw: packed(h, buf.slice(at)), id: h.id, ball: new T.Sphere() }; parts.push(m)
}
function addFill(h, buf, at) {
  const g = new T.BufferGeometry(); let k = at; g.setAttribute('position', new T.BufferAttribute(new Uint16Array(buf.slice(k, k += h.nv * 8)), 4, true)); g.setAttribute('color', new T.BufferAttribute(new Uint8Array(buf.slice(k, k += h.nv * 4)), 4, true)); g.setIndex(new T.BufferAttribute(new Uint32Array(buf.slice(k, k += h.nt * 12)), 1)); const U2 = { shot: { value: blank }, photo: { value: 0 } }
  g.setAttribute('uv', h.jpg ? new T.BufferAttribute(new Uint16Array(buf.slice(k, k += h.nv * 4)), 2, true) : new T.BufferAttribute(new Uint8Array(h.nv * 2), 2, true))
  if (h.jpg) createImageBitmap(new Blob([new Uint8Array(buf, k, h.jpg)], { type: 'image/jpeg' })).then(b => { const x = new T.Texture(b); x.flipY = false; x.minFilter = T.LinearFilter; x.generateMipmaps = false; x.needsUpdate = true; U2.shot.value = x; U2.photo.value = 1; g.addEventListener('dispose', () => x.dispose()) }).catch(() => {})
  filling = new T.Mesh(g, new T.RawShaderMaterial({ glslVersion: T.GLSL3, side: h.closed ? T.FrontSide : T.DoubleSide, vertexShader: fillVS, fragmentShader: fillFS, uniforms: { ...U, ...U2, lo: { value: V(...h.lo) }, ext: { value: V(...h.size) } } })); filling.frustumCulled = false; filling.visible = false; filling.userData.raw = packed(h, buf.slice(at))
}
function finishEnd(d) {        // everything is here: swap in one go
  const fresh = parts || []; strip(); for (const m of fresh) { skins.set(m.userData.id, m); m.visible = false; world.add(m) } fill = filling; filling = null; if (fill) world.add(fill); dress(); $('finish').hidden = !skins.size; shine.show(skins.size > 0)
  skins.forEach((m, id) => { const c = chunks.get(id); if (c?.shot && c.res === 400 && chunks.size <= 320) develop(c, c.shot) })
}
function veil(id, bits) { (veils ||= new Map()).set(id, bits) }
let veils = null
function drape() { veils?.forEach((bits, id) => { const c = chunks.get(id); if (!c) return; const a = c.mesh.geometry.attributes.normal; for (let i = 0; i < c.n; i++) a.array[i * 4 + 3] = bits[i >> 3] >> (i & 7) & 1 ? 127 : 0; a.needsUpdate = true; c.veiled = bits }); veils = null }
$('best').onchange = e => { looks = true; send({ do: 'best', on: e.target.checked }) }
$('finish').onclick = () => { if (!skins.size) { looks = true; if (!S.finishing) { S.finishing = .01; send({ do: 'finish' }); toast('Making it realistic. This takes a little while.') } return } looks = !looks; dress() }
const moving = []
function correct(d) {
  for (const [id, m] of d.poses) { const c = chunks.get(id), was = moving.findIndex(m => m.c === c); if (c && was >= 0) moving.splice(was, 1); if (c) moving.push({ c, a: c.mesh.matrix.clone(), b: c.to = new T.Matrix4().fromArray(m), t: U.now.value }) }
  path = d.path.map(p => V(...p)); drawTrail(); if (d.loop) toast('Recognised this place. The map has been straightened.')
}
function drawTrail() {
  const n = steps = deck.re.on ? Math.min(path.length, deck.steps(deck.re.T)) : path.length, g = new T.BufferGeometry()
  if (n > 1) {
    const pts = path.slice(0, n).map((p, i) => V(p.x, p.y + (floors[i] ?? floor) + .02 * unit, p.z)), curve = new T.CatmullRomCurve3(pts, false, 'centripetal'), k = Math.min(n * 4, 3000), pos = [], e = [], ix = []
    for (let i = 0; i <= k; i++) {
      const u = i / k, p = curve.getPoint(u), t = curve.getTangent(u), s = V(-t.z, 0, t.x).normalize().multiplyScalar(.09 * unit)
      pos.push(p.x + s.x, p.y, p.z + s.z, p.x - s.x, p.y, p.z - s.z); const a = Math.max(0, 1 - (k - i) / Math.min(k, 160)); e.push(-1, a, 1, a); if (i) { const j = i * 2; ix.push(j - 2, j - 1, j, j - 1, j + 1, j) }
    }
    g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setAttribute('e', new T.Float32BufferAttribute(e, 2)); g.setIndex(ix)
  }
  trail.geometry.dispose(); trail.geometry = g; trail.visible = n > 1
}
const M4 = new T.Matrix4()
function onPose(d) {
  const base = chunks.get(newest); deck.pose(base ? newest : null, (base ? new T.Matrix4().copy(base.to || base.mesh.matrix).invert() : new T.Matrix4()).multiply(M4.fromArray(d.m)).elements)      // relative to the map, so later corrections carry it along
  M4.fromArray(d.m).multiply(flip); const p = V(), q = new T.Quaternion(); M4.decompose(p, q, V())
  poses.push({ t: performance.now(), p, q }); if (poses.length > 60) poses.shift(); pose = d; if (deck.re.on) return
  if (!hasEgo) { hasEgo = true; egoP.copy(p); egoQ.copy(q); rig.target.copy(p); ego.visible = foot.visible = true; rig.head = rig.yawTo = Math.atan2(-fwd.set(0, 0, -1).applyQuaternion(q).x, -fwd.z) }
}
// The phone's pose arrives 15-30 times a second; glide between the samples so motion is as smooth as the display
const LAG = 110
function where(s) { const c = chunks.get(s.id), p = V(), q = new T.Quaternion(); M4.fromArray(s.m); if (c) M4.premultiply(c.mesh.matrix); M4.multiply(flip).decompose(p, q, V()); return [p, q] }
function glide(now, dt) {
  if (deck.re.on) { const [a, b, k] = deck.poseAt(deck.re.T), [p, q] = where(a), [u, v] = where(b); return settle(p.lerp(u, k), q.slerp(v, k), dt) }
  if (!poses.length) return
  const t = now - LAG; let i = poses.length - 1; while (i > 0 && poses[i].t > t) i--
  const a = poses[i], b = poses[Math.min(i + 1, poses.length - 1)], k = b === a ? 1 : clamp((t - a.t) / (b.t - a.t), 0, 1)
  const p = a.p.clone().lerp(b.p, k), q = a.q.clone().slerp(b.q, k); settle(p, q, dt)
}
function settle(p, q, dt) {
  const e = 1 - Math.exp(-dt * 16)
  if (egoP.distanceTo(p) > 4 * unit) egoP.copy(p); egoP.lerp(p, e); egoQ.slerp(q, e)
  ego.position.copy(egoP); ego.quaternion.copy(egoQ); foot.position.set(egoP.x, egoP.y + floor + .03 * unit, egoP.z); foot.scale.setScalar(.13 * unit)
  if (pose && lens.key !== [pose.f, pose.w, pose.h, unit].join()) shapeLens(pose.f, pose.w, pose.h)
}

// ---------------------------------------------------------------- camera rig
const rig = { mode: 'chase', target: V(), goal: V(), head: 0, yaw: 0, yawTo: 0, pitch: .42, pitchTo: .42, dist: 3, distTo: 3, off: 0, eyes: 0, lookY: 0, lookP: 0, behind: false }
// ---------------------------------------------------------------- sound and replay
let newest = null, steps = 0
const deck = player({ $, toast: m => toast(m), show: b => picture1(b), busy: () => reel && !reel.ended, solo: () => mode === 'test' || opened || !!reel, changed(jump) { drawTrail(); if (jump && deck.re.on) { const [a] = deck.poseAt(deck.re.T), [p, q] = where(a); egoP.copy(p); egoQ.copy(q); hasEgo = true } } })
function reveal() {        // while replaying, only what the phone had seen by then exists
  if (!deck.re.on) return; const T1 = deck.re.T; if (Math.min(path.length, deck.steps(T1)) !== steps) drawTrail()
  chunks.forEach(c => { const seen = c.at <= T1; if (seen && !c.seen && deck.re.going && !calm) c.mesh.material.uniforms.born.value = U.now.value; c.seen = seen })
}
const HOME = { chase: [.5, 3.4], top: [1.45, 9], free: [null, null], eyes: [0, null], walk: [null, null] }
// radio buttons: one tab stop per group, arrow keys move the choice
function tick(b, on) { b.setAttribute('aria-checked', on); b.tabIndex = on ? 0 : -1 }
for (const group of [$('modes'), $('models')]) group.addEventListener('keydown', e => {
  const s = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key], all = [...group.children], i = all.indexOf(e.target.closest('button')); if (!s || i < 0) return
  e.preventDefault(); const b = all[(i + s + all.length) % all.length]; b.click(); b.focus()
})
function setMode(m) {
  if (m === 'free' && rig.mode !== 'free') { rig.goal.copy(rig.mode === 'eyes' ? egoP : rig.target); if (rig.mode === 'eyes') rig.pitchTo = .3 }
  if (m === 'walk' && rig.mode !== 'walk') stroll.enter(); if (m !== 'walk') document.exitPointerLock?.(); document.body.classList.toggle('walking', m === 'walk'); $('cross').hidden = m !== 'walk'
  rig.mode = m; rig.off = 0; rig.lookY = rig.lookP = 0
  const [p, d] = HOME[m]; if (p !== null && m !== 'eyes') rig.pitchTo = p; if (d) rig.distTo = d * unit
  for (const b of $('modes').children) tick(b, b.dataset.mode === m); behind(false)
}
function behind(on) { if (on !== rig.behind) { rig.behind = on; if (rig.mode === 'eyes') rig.lookY = on ? Math.PI : 0; else if (rig.mode === 'free') rig.yawTo += Math.PI; else rig.off = on ? Math.PI : 0 } $('behind').setAttribute('aria-pressed', on) }
const near = (a, b) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a))
const eyeP = V(), eyeQ = new T.Quaternion(), up = V(0, 1, 0), rp = V(), rq = new T.Quaternion(), m4 = new T.Matrix4(), E = new T.Euler(0, 0, 0, 'YXZ')
let held = new Set(), dragging = 0
function drive(dt) {
  if (hasEgo) { fwd.set(0, 0, -1).applyQuaternion(egoQ); if (Math.hypot(fwd.x, fwd.z) > .25) rig.head = near(rig.head, rig.head + (near(rig.head, Math.atan2(-fwd.x, -fwd.z)) - rig.head) * (1 - Math.exp(-dt * 2.6))) }
  const mv = V((held.has('d') ? 1 : 0) - (held.has('a') ? 1 : 0), (held.has('e') ? 1 : 0) - (held.has('q') ? 1 : 0), (held.has('s') ? 1 : 0) - (held.has('w') ? 1 : 0))
  if (rig.mode === 'walk') { stroll.step(dt); mv.set(0, 0, 0) }
  if (mv.lengthSq()) { if (rig.mode !== 'free') setMode('free'); rig.goal.add(mv.applyAxisAngle(up, rig.yaw).multiplyScalar(dt * (held.has('shift') ? 3 : 1.1) * Math.max(rig.dist, unit))) }
  const x = (held.has('arrowright') ? 1 : 0) - (held.has('arrowleft') ? 1 : 0), y = (held.has('arrowdown') ? 1 : 0) - (held.has('arrowup') ? 1 : 0), z = (held.has('-') || held.has('_') ? 1 : 0) - (held.has('+') || held.has('=') ? 1 : 0)
  if ((x || y) && rig.mode !== 'walk') look(-x * dt * 420, -y * dt * 300); if (z) zoom(Math.exp(z * dt * 1.4))
  if (rig.mode !== 'free') { rig.goal.copy(egoP); if (rig.mode === 'chase' || rig.mode === 'top') rig.yawTo = rig.head + rig.off }
  const k = 1 - Math.exp(-dt * (dragging ? 30 : 7)), kt = 1 - Math.exp(-dt * 9)
  rig.yaw += (near(rig.yaw, rig.yawTo) - rig.yaw) * k; rig.pitch += (rig.pitchTo - rig.pitch) * k; rig.dist += (rig.distTo - rig.dist) * kt; rig.target.lerp(rig.goal, kt)
  rig.eyes += ((rig.mode === 'eyes' || rig.mode === 'walk' ? 1 : 0) - rig.eyes) * (1 - Math.exp(-dt * 6)); if (Math.abs(rig.eyes - Math.round(rig.eyes)) < .002) rig.eyes = Math.round(rig.eyes)
  const cp = Math.cos(rig.pitch); rp.set(Math.sin(rig.yaw) * cp, Math.sin(rig.pitch), Math.cos(rig.yaw) * cp).multiplyScalar(rig.dist).add(rig.target)
  rq.setFromRotationMatrix(m4.lookAt(rp, rig.target, up))
  rig.ly = (rig.ly || 0) + (rig.lookY - (rig.ly || 0)) * k; rig.lp = (rig.lp || 0) + (rig.lookP - (rig.lp || 0)) * k
  eyeP.copy(egoP); E.setFromQuaternion(egoQ); const lean = Math.exp(-3 * Math.abs(rig.ly)); eyeQ.setFromEuler(E.set(E.x * lean + rig.lp, E.y + rig.ly, E.z * lean))
  if (rig.mode === 'walk') { eyeP.copy(stroll.p); eyeP.y += stroll.bob; eyeQ.setFromEuler(E.set(stroll.pitch, stroll.yaw, 0)) }
  const e = rig.eyes * rig.eyes * (3 - 2 * rig.eyes); cam.position.lerpVectors(rp, eyeP, e); cam.quaternion.slerpQuaternions(rq, eyeQ, e)
  const want = rig.mode === 'walk' ? 70 : pose ? clamp(2 * Math.atan(pose.h / 2 / pose.f) * 57.3, 40, 90) : 58; cam.fov = 58 + (want - 58) * e
  ego.visible = foot.visible = hasEgo && (rig.eyes < .6 || (rig.mode === 'walk' && egoP.distanceTo(stroll.p) > .8 * metre())); trail.visible = steps > 1 && (rig.eyes < .6 || rig.mode === 'walk' || Math.abs(rig.ly) > 1)
  lens.material.opacity = edges.material.opacity = 1 - e
}

const ptr = new Map(); let pinch = 0
canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); ptr.set(e.pointerId, [e.clientX, e.clientY, e.button || e.shiftKey ? 1 : 0]); dragging = ptr.size; pinch = 0; canvas.focus({ preventScroll: true }) })
canvas.addEventListener('pointermove', e => {
  const p = ptr.get(e.pointerId); if (!p) return
  let dx = e.clientX - p[0], dy = e.clientY - p[1]; p[0] = e.clientX; p[1] = e.clientY
  if (ptr.size === 2) { const [a, b] = [...ptr.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) zoom(pinch / d); pinch = d; dx /= 2; dy /= 2 }
  if (p[2] || ptr.size === 2) { if (rig.mode !== 'free') setMode('free'); const s = rig.dist * 1.1 / innerHeight; rig.goal.add(V(-dx * s, dy * s * Math.cos(rig.pitch), -dy * s * Math.sin(rig.pitch)).applyAxisAngle(up, rig.yaw)); return }
  look(dx, dy)
})
function look(dx, dy) {
  const s = .0052; if (rig.mode === 'walk') return stroll.look(dx, dy)
  if (rig.mode === 'eyes') { rig.lookY += dx * s * .7; rig.lookP = clamp(rig.lookP + dy * s * .7, -1.3, 1.3) }
  else { if (rig.mode === 'free') rig.yawTo = near(rig.yaw, rig.yawTo) - dx * s; else rig.off -= dx * s; rig.pitchTo = clamp(rig.pitchTo + dy * s, -1.2, 1.54) }
}
for (const n of ['pointerup', 'pointercancel']) canvas.addEventListener(n, e => { ptr.delete(e.pointerId); dragging = ptr.size; pinch = 0 })
const zoom = f => { if (rig.mode === 'walk') return; if (rig.mode === 'eyes') { setMode('chase'); rig.dist = .3 * unit } rig.distTo = clamp(rig.distTo * f, .15 * unit, 80 * unit) }
canvas.addEventListener('wheel', e => { e.preventDefault(); zoom(Math.exp(clamp(e.deltaY, -80, 80) * (e.ctrlKey ? .012 : .0022))) }, { passive: false })
canvas.addEventListener('contextmenu', e => e.preventDefault())
// Walking through the world as in a game: feet on the scanned floor, and walls stop you
const stroll = {
  p: V(), yaw: 0, pitch: 0, bob: 0, up: 0, fall: 0, walls: new Map(), done: new Set(), far: 0,
  key: (x, z) => Math.round(x / (.12 * metre())) * 100003 + Math.round(z / (.12 * metre())),
  ground(x, z) { let b = 1e9, y = null; path.forEach((q, i) => { const d = (q.x - x) ** 2 + (q.z - z) ** 2; if (d < b) { b = d; y = q.y + (floors[i] ?? floor) } }); this.far = Math.sqrt(b) / metre(); return y ?? floor },
  learn() {                                                               // which spots are filled between knee and shoulder
    let n = 0; const p = V(); chunks.forEach((c, id) => {
      if (this.done.has(id) || n > 3) return; this.done.add(id); n++; const a = c.mesh.geometry.attributes.position.array, u = c.mesh.material.uniforms, step = Math.max(1, Math.floor(c.n / 6000)), y0 = c.mesh.matrix.elements[13] + (floors[id] ?? floor)
      for (let i = 0; i < c.n; i += step) { if (!a[i * 4 + 3]) continue; p.set(a[i * 4], a[i * 4 + 1], a[i * 4 + 2]).divideScalar(65535).multiply(u.ext.value).add(u.lo.value).applyMatrix4(c.mesh.matrix); const h = (p.y - y0) / metre(); if (h > .35 && h < 1.4) { const k = this.key(p.x, p.z); this.walls.set(k, (this.walls.get(k) || 0) + 1) } }
    })
  },
  shut(x, z) { const r = .2 * metre(); let n = 0; for (const [a, b] of [[0, 0], [r, 0], [-r, 0], [0, r], [0, -r]]) if ((this.walls.get(this.key(x + a, z + b)) || 0) > 5) n++; return n },
  forget() { this.walls.clear(); this.done.clear() },
  enter() { const q = hasEgo ? egoP : path.at(-1) || egoP; this.p.copy(q); E.setFromQuaternion(egoQ); this.yaw = E.y; this.pitch = 0; this.up = this.fall = 0; this.forget(); this.p.y = this.ground(q.x, q.z) + 1.6 * metre(); toast('W A S D or arrow keys to walk. Click to look with the mouse, Esc to let go.') },
  look(dx, dy) { this.yaw -= dx * .003; this.pitch = clamp(this.pitch - dy * .003, -1.45, 1.45) },
  jump() { if (!this.up) this.fall = 3.4 },
  step(dt) {
    this.learn(); const on = (...k) => k.some(k => held.has(k)) ? 1 : 0, side = on('d', 'arrowright') - on('a', 'arrowleft'), ahead = on('w', 'arrowup') - on('s', 'arrowdown'), l = Math.hypot(side, ahead)
    const v = (held.has('shift') ? 3.6 : 1.7) * metre() * dt * Math.min(l, 1), goal = V(side, 0, -ahead); this.v = this.v || V(); if (l) goal.normalize().applyAxisAngle(up, this.yaw).multiplyScalar(v); this.v.lerp(goal, 1 - Math.exp(-dt * 12))
    if (this.v.lengthSq() > 1e-12) { const now = this.shut(this.p.x, this.p.z), was = (this.ground(this.p.x, this.p.z), this.far); for (const a of ['x', 'z']) { const q = this.p.clone(); q[a] += this.v[a]; this.ground(q.x, q.z); if (this.shut(q.x, q.z) <= now && (this.far < 6 || this.far < was)) this.p[a] = q[a] } }     // one axis at a time, so you slide along walls
    this.fall -= 9.8 * dt; this.up = Math.max(0, this.up + this.fall * dt); if (!this.up) this.fall = Math.max(this.fall, 0)
    const y = this.ground(this.p.x, this.p.z) + (1.6 + this.up) * metre(); this.p.y += (y - this.p.y) * (1 - Math.exp(-dt * (this.up ? 40 : 10))); this.t = (this.t || 0) + dt * l * (held.has('shift') ? 12 : 8); this.bob = calm || this.up ? 0 : Math.sin(this.t) * .018 * metre() * Math.min(l, 1)
  }
}
canvas.addEventListener('click', () => { if (rig.mode === 'walk' && !document.pointerLockElement && !scanning) try { canvas.requestPointerLock()?.catch?.(() => {}) } catch {} })       // where the browser won't, dragging looks around
addEventListener('mousemove', e => { if (document.pointerLockElement === canvas && !ptr.size) look(e.movementX, e.movementY) })
// Scan: the grid on every surface, and a click turns the thing under it into a model
let scanning = false, press = null
const maker = modeler({ chunks, get unit() { return metre() }, toast: m => toast(m), save })
// Coma: the phone is walked around one object, then that object becomes a model
let coma = false, orb = null
function sleepOn(on) {
  if (on && sleepy) sleepyOn(false); coma = on; orb = null; send({ do: 'coma', on }); $('coma').hidden = !on; $('comaButton').setAttribute('aria-pressed', on); document.body.classList.toggle('coma', on)
  if (on) { rounds(null); if (!S.phone && !chunks.size) $('emptyConnect').click() }
}
function rounds(o, behind = 0) {
  orb = o?.p ? o : null; const n = o?.sides.length || 12, at = (a, r) => `${(Math.cos(a) * r).toFixed(1)} ${(Math.sin(a) * r).toFixed(1)}`
  $('comaRing').innerHTML = Array.from({ length: n }, (_, i) => { const a = (i + .06) * 2 * Math.PI / n, b = (i + .94) * 2 * Math.PI / n; return `<path d="M${at(a, 38)}A38 38 0 0 1 ${at(b, 38)}" class="${o?.sides[i] === '1' ? 'got' : ''}"/>` }).join('') + `<rect x="-11" y="-11" width="22" height="22" rx="4" class="${o?.top ? 'got' : ''}"/>` + (o?.here != null ? `<circle r="6" cx="${Math.cos(o.here * 2 * Math.PI / n) * 38}" cy="${Math.sin(o.here * 2 * Math.PI / n) * 38}"/>` : '')
  const it = o?.name ? 'the ' + o.name : 'the object'; let text = !o?.p ? 'Point your phone at an object and step sideways.' : o.done ? 'Every side is filmed. Make the model.' : o.got >= n - 1 ? `Now film ${it} from above.` : `${o.got} of ${n} sides filmed. Walk around ${it}.`
  if (o?.p && behind > 2) text += ` Still working through the last ${Math.round(behind)} seconds of video.`
  if ($('comaSay').textContent !== text) $('comaSay').textContent = text; $('comaMake').disabled = !orb || o.got < 3
}
// Sleepy: turn around once in the middle of a room, and floor, walls and ceiling become one closed place by themselves
let sleepy = false, whole = false
function sleepyOn(on) {
  if (on && coma) sleepOn(false); sleepy = on; whole = false; send({ do: 'sleepy', on }); $('sleepy').hidden = !on; $('sleepyButton').setAttribute('aria-pressed', on); document.body.classList.toggle('coma', on || coma)
  if (on) { corners(null); if (!S.phone && !chunks.size) $('emptyConnect').click() }
}
function corners(r) {
  const n = 12, at = (a, q) => `${(Math.cos(a) * q).toFixed(1)} ${(Math.sin(a) * q).toFixed(1)}`
  $('sleepyRing').innerHTML = [['ceiling', 43], ['walls', 30], ['floor', 17]].map(([k, q]) => Array.from({ length: n }, (_, i) => { const a = (i + .06) * 2 * Math.PI / n - Math.PI / 2, b = (i + .94) * 2 * Math.PI / n - Math.PI / 2; return `<path d="M${at(a, q)}A${q} ${q} 0 0 1 ${at(b, q)}" class="${r?.[k][i] === '1' ? 'got' : ''}"/>` }).join('')).join('')
  const left = r && [['walls', 'walls'], ['floor', 'floor'], ['ceiling', 'ceiling']].filter(([k]) => r[k].split('0').length > (k === 'walls' ? 2 : 3)).map(x => x[1]), text = S.finishing != null ? 'Putting the room together.' : whole ? 'Your room is ready. Look around.' : !r?.got ? 'Stand in the middle of the room and turn slowly.' : r.done ? 'Everything is filmed. Putting it together.' : `${Math.round(100 * r.got / r.of)}% filmed. Still to do: ${left.join(', ').replace(/, ([^,]*)$/, ' and $1')}.`
  if ($('sleepySay').textContent !== text) $('sleepySay').textContent = text; $('sleepyNow').disabled = !r || r.got < 8 || S.finishing != null
}
$('sleepyButton').onclick = () => { $('tools').hidden = true; if (mode === 'test') return toast('Sleepy needs your phone. Go back to the start and choose computer.'); sleepyOn(!sleepy) }; $('sleepyEnd').onclick = () => sleepyOn(false)
let alone = false, odd = 0                                            // odd: how often the engine has disagreed with the button
$('people').onclick = () => { if (mode === 'test') return toast('There is nobody in the test walk. Try it with your phone or a video.'); alone = !alone; $('people').setAttribute('aria-pressed', alone); send({ do: 'people', on: alone }); toast(alone ? 'Leaving people out of the world.' : 'People stay in from now on.') }
$('sleepyNow').onclick = () => { send({ do: 'finish' }); $('sleepyNow').disabled = true }
$('comaButton').onclick = () => { $('tools').hidden = true; if (mode === 'test') return toast('Coma needs your phone. Go back to the start and choose computer.'); sleepOn(!coma) }; $('comaEnd').onclick = () => sleepOn(false)
$('comaMake').onclick = () => { if (!orb || S.finishing) return; S.finishing = .01; S.what = 'object'; status(); send({ do: 'object' }); toast(S.behind > 2 ? 'Finishing the last pictures, then making the model.' : 'Making the model. This takes a few seconds.') }
function carved(d, buf, at) { if (!d.n) return toast('There isn’t enough of it in the scan yet. Film more sides, then try again.'); if (maker.open(V(...d.p), clamp(d.r * 1.9 / (d.metre || metre()), .1, 1.5), new Float32Array(buf.slice(at, at + d.n * 36)), d.metre, new Float32Array(buf.slice(at + d.n * 36, at + d.n * 36 + d.air * 12)))) toast('') }
$('scan').onclick = () => { scanning = !scanning; $('scan').setAttribute('aria-pressed', scanning); document.body.classList.toggle('scanning', scanning); if (scanning) { document.exitPointerLock?.(); toast(chunks.size ? 'Click an object to turn it into a model you can change.' : 'Connect your phone and film something first.') } }
canvas.addEventListener('pointerdown', e => { press = [e.clientX, e.clientY] })
canvas.addEventListener('click', e => { if (!scanning || !press || Math.hypot(e.clientX - press[0], e.clientY - press[1]) > 5) return; const t = strike(e.clientX, e.clientY); if (!t) return toast('Nothing scanned there. Click on an object.'); if (t.y - stroll.ground(t.x, t.z) < .07 * metre()) return toast('That’s the floor. Click on something standing on it.'); toast('Making the model'); setTimeout(() => { maker.open(t) && toast('') }, 30) })
/** The scanned surface under the pointer. */
function strike(x, y) {
  const m = V(x / innerWidth * 2 - 1, 1 - y / innerHeight * 2, .5).unproject(cam).sub(cam.position).normalize(), p = V(), n = V(), o = cam.position; let best = null, score = 1e9
  chunks.forEach(c => { if (!c.mesh.visible || rp.copy(c.ball.center).sub(o).cross(m).length() > c.ball.radius) return; const g = c.mesh.geometry.attributes, a = g.position.array, b = g.normal.array, u = c.mesh.material.uniforms; for (let i = 0; i < c.n; i += 3) { if (!a[i * 4 + 3]) continue; p.set(a[i * 4], a[i * 4 + 1], a[i * 4 + 2]).divideScalar(65535).multiply(u.ext.value).add(u.lo.value).applyMatrix4(c.mesh.matrix).sub(o); const t = p.dot(m); if (t < .05 * unit || t > score) continue; if (p.addScaledVector(m, -t).length() / t > .012) continue; if (n.set(b[i * 4], b[i * 4 + 1], b[i * 4 + 2]).transformDirection(c.mesh.matrix).dot(m) > -.05) continue; score = t } })
  if (score < 1e9) best = o.clone().addScaledVector(m, score); return best
}
canvas.addEventListener('dblclick', e => {       // orbit the clicked surface
  if (scanning || rig.mode === 'walk') return
  const m = V(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2, .5).unproject(cam).sub(cam.position).normalize(), p = V(), o = cam.position; let best = null, score = .02
  chunks.forEach(c => { if (!c.mesh.visible) return; const a = c.mesh.geometry.attributes.position, u = c.mesh.material.uniforms; for (let i = 0; i < c.n; i += 7) { if (!a.array[i * 4 + 3]) continue; p.set(a.array[i * 4], a.array[i * 4 + 1], a.array[i * 4 + 2]).divideScalar(65535).multiply(u.ext.value).add(u.lo.value).applyMatrix4(c.mesh.matrix).sub(o); const t = p.dot(m); if (t < .05) continue; const s = p.addScaledVector(m, -t).length() / t + t / unit * .0006; if (s < score) { score = s; best = t } } })
  if (best) { setMode('free'); rig.goal.copy(o).addScaledVector(m, best); rig.distTo = Math.max(best * .6, .4 * unit) }
})
const typing = e => e.target.closest?.('input,dialog') || e.metaKey || e.ctrlKey || e.altKey
addEventListener('keydown', e => { if (typing(e)) return; const k = e.key.toLowerCase(); if (k.startsWith('arrow')) { if (e.target.closest?.('[role=radiogroup],#panel')) return; e.preventDefault() } if (k === 'b' && !e.repeat) behind(!rig.behind); if (k === 'm' && !e.repeat) $('sound').click(); if (k === ' ' && deck.re.on && !e.target.closest?.('button')) { e.preventDefault(); deck.go(!deck.re.going) } const i = '12345'.indexOf(k); if (i >= 0) setMode(['chase', 'eyes', 'top', 'free', 'walk'][i]); if (k === 'g' && !e.repeat) $('scan').click(); if (k === ' ' && rig.mode === 'walk' && !e.target.closest?.('button')) { e.preventDefault(); stroll.jump() } held.add(k) })
addEventListener('keyup', e => held.delete(e.key.toLowerCase())); addEventListener('blur', () => held.clear())

// ---------------------------------------------------------------- 60 fps: trade detail for smoothness, never the reverse
const gov = { q: 1, avg: 16.7, slow: 0, wait: 3, calm: 0, goal: 18.6, sum: 0, k: 0, was: 0, vain: 0, fps: 60, n: 0, t: performance.now(), worst: 0, drawn: 0 }
function govern(ms) {
  gov.n++; gov.worst = Math.max(gov.worst, ms); if (ms > 120) return            // hidden tab or window switch
  gov.avg += (ms - gov.avg) * .06; gov.sum += ms; gov.k++
  if (gov.avg > gov.goal && gov.slow + ms > 250) {                              // did the last cut help at all?
    const mean = gov.sum / gov.k; gov.vain = gov.was && mean > gov.was * .93 ? gov.vain + 1 : 0; gov.was = mean; gov.sum = gov.k = 0
    if (gov.vain >= 3) { gov.goal = Math.min(mean * 1.12, 40); setTimeout(() => gov.goal = 18.6, 60000); gov.q = 1; gov.vain = gov.was = gov.slow = 0; gov.avg = mean; return }   // a 30 or 50 Hz display: keep the detail
  }
  if (gov.avg > gov.goal) { gov.slow += ms; gov.calm = 0; if (gov.slow > 250) { gov.q = Math.max(.12, gov.q * .82); gov.slow = 0; gov.wait = Math.min(gov.wait * 1.6, 40); gov.avg = 16.7 } }
  else { gov.slow = 0; gov.calm += ms / 1000; if (gov.calm > gov.wait && gov.q < 1) { gov.q = Math.min(1, gov.q * 1.12); gov.calm = 0 } }
}
let shown = ''
function fit() {
  const w = innerWidth, h = innerHeight, r = Math.min(devicePixelRatio, 2) * clamp(.4 + gov.q * .35, .45, .75), step = Math.round(r * 8) / 8, key = [w, h, step].join(); if (key === shown) return; shown = key
  gl.setPixelRatio(Math.min(devicePixelRatio, 1.5)); gl.setSize(w, h, false); cam.aspect = w / h; rt.setSize(w * step | 0, h * step | 0); post.uniforms.res.value.set(rt.width, rt.height); post.uniforms.r.value = Math.max(1, step * .9)
}
const fr = new T.Frustum()
function detail() {
  U.px.value = rt.height / 2 / Math.tan(cam.fov * Math.PI / 360); fr.setFromProjectionMatrix(m4.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse))
  const list = []; let sum = 0, i = 0
  chunks.forEach(c => {
    if (!(c.mesh.visible = c.n > 0 && (!deck.re.on || c.at <= deck.re.T) && fr.intersectsSphere(c.ball))) return
    const d = Math.max(c.ball.center.distanceTo(cam.position) - c.ball.radius * .75, .4 * unit), px = c.r50 * c.ms * U.px.value * 2.2 / d
    // photos keep the detail, so fewer and larger discs do
    c.f = clamp(px * px * (c.photo ? .02 : .8), .06, 1); c.d = d; sum += c.n * c.f; list.push(c)
  })
  if (fill) fill.visible = U.done.value > 0 && !deck.re.on && !hunch.has
  skins.forEach((m, id) => { const c = chunks.get(id), b = m.userData.ball; m.matrixWorldNeedsUpdate = true; b.copy(m.geometry.boundingSphere).applyMatrix4(m.matrix); m.visible = U.done.value > 0 && !!c && (!deck.re.on || c.at <= deck.re.T) && fr.intersectsSphere(b); m.renderOrder = b.center.distanceTo(cam.position) - b.radius - 1e4 })
  let room = 2.6e6 * Math.max(gov.q, .25)                    // triangles to spend, nearest places first
  const budget = 6.5e5 * Math.max(gov.q, .4), k = Math.min(1, budget / Math.max(sum, 1)); gov.drawn = 0
  list.sort((a, b) => a.d - b.d)                             // nearest first: hidden surface is skipped early
  for (const c of list) { c.mesh.renderOrder = i++; if (c.solid) { const on = room > c.tris && !hunch.busy; if (on) room -= c.tris; for (const o of c.solid) { o.visible = on; o.renderOrder = c.mesh.renderOrder } if (on) { c.mesh.geometry.setDrawRange(0, 0); gov.drawn += c.n; if (c.fade) { const u = c.mesh.material.uniforms.photo; u.value = Math.min(1, (U.now.value - c.fade) * 3); if (u.value === 1) c.fade = 0 } continue } } const f = c.f * k, n = Math.ceil(c.n * f); c.mesh.geometry.setDrawRange(0, n); c.mesh.material.uniforms.grow.value = Math.min(4.5, 1 / Math.sqrt(f)); gov.drawn += n; if (c.fade) { const u = c.mesh.material.uniforms.photo; u.value = Math.min(1, (U.now.value - c.fade) * 3); if (u.value === 1) c.fade = 0 } }
}
const metre = () => path.length > 2 ? clamp(-floor / 1.45, .3, 4) : unit
const way = guide({
  over, cam, get chunks() { return chunks }, get path() { return path }, get floors() { return floors }, get floor() { return floor }, get unit() { return metre() },      // one metre, judging by how high a phone is held
  me: () => ({ p: hasEgo ? egoP : path.at(-1) || egoP, q: egoQ }), inside: () => rig.eyes > .5, dark: () => dark.matches, toast: m => toast(m), tell: g => deck.re.on || send({ do: 'guide', guide: g })
})
const hunch = guesser({ gl, world, U, chunks, skins, cam, replay, blank: () => 0, get unit() { return unit }, get path() { return path }, get floor() { return floor }, eyes: () => rig.eyes, playing: () => deck.re.on, toast: m => toast(m) })
const shine = polisher({ gl, cam, replay, get unit() { return unit }, playing: () => deck.re.on, toast: m => toast(m) })
let last = performance.now()
function frame(now) {
  requestAnimationFrame(frame); const catching = (coma || sleepy) && S.behind > 2; if (catching && now - last < 95) return             // Coma is behind: leave the graphics chip to it
  const ms = now - last, dt = Math.min(ms / 1000, .1); last = now; U.now.value = now / 1000; if (!catching) govern(ms); fit()
  for (let i = moving.length; i--;) { const m = moving[i], k = clamp((U.now.value - m.t) / .8, 0, 1), e = k * k * (3 - 2 * k); for (let j = 0; j < 16; j++) m.c.mesh.matrix.elements[j] = m.a.elements[j] + (m.b.elements[j] - m.a.elements[j]) * e; place(m.c); if (k === 1) moving.splice(i, 1) }
  U.done.value = calm ? +finished : clamp(U.done.value + (finished ? dt : -dt) * 1.6, 0, 1); deck.frame(); reveal(); glide(now, dt); drive(dt); rp.copy(egoP).sub(cam.position); { const far = rp.length() / unit; deck.aim(far < .3 ? 0 : clamp(rp.normalize().dot(fwd.set(1, 0, 0).applyQuaternion(cam.quaternion)) * .8, -.8, .8), far) } way.frame(now, dt, calm)
  cam.near = .02 * unit; cam.far = 120 * unit; cam.updateProjectionMatrix(); cam.updateMatrixWorld(); detail()
  const pu = post.uniforms; pu.nf.value.set(cam.near, cam.far); pu.far.value = 90 * unit; pu.tilt.value.set(cam.fov / 57.3, Math.asin(clamp(fwd.set(0, 0, -1).applyQuaternion(cam.quaternion).y, -1, 1)))
  U.net.value = calm ? +scanning : clamp(U.net.value + (scanning ? dt : -dt) * 4, 0, 1); U.cell.value = .1 * metre()
  U.eye.value.copy(cam.position); U.ego.value.copy(rig.mode === 'free' ? rig.target : egoP); U.soft.value = .12 * unit
  const inside = hasEgo && U.open.value && rig.eyes < .5, y = U.ego.value.y + .4 * unit
  rig.lid = (rig.lid ?? 6) + ((inside && cam.position.y > y ? 0 : 6) - (rig.lid ?? 6)) * (1 - Math.exp(-dt * 6)); U.cut.value = rig.lid > 5.9 ? 1e6 : y + rig.lid * unit
  U.tube.value = inside && rig.mode === 'chase' ? .7 * unit : 0
  gl.setRenderTarget(rt); gl.setClearColor(0, 0); gl.clear(); gl.render(world, cam)
  gl.setRenderTarget(null); gl.clear(); gl.render(postScene, postCam); shine.frame(now, () => {}); gl.render(over, cam)
}
requestAnimationFrame(frame)
setInterval(() => { const t = performance.now(); gov.fps = gov.n * 1000 / (t - gov.t); gov.t = t; gov.n = 0; stats(); gov.worst = 0 }, 1000)

// ---------------------------------------------------------------- interface
const WEB = { fast: { label: 'Dozing', made: 'Fine-tuned', note: 'Quickest updates, less detail.' }, small: { label: 'Wake', made: 'Fine-tuned', note: 'Best balance for walking.' }, smallhd: { label: 'Lucid', made: 'Fine-tuned', note: 'Finer detail, about half the speed.' }, basehd: { label: 'Dreaming', made: 'Fine-tuned', note: 'Steadier shapes. Walk slowly.' } }
const BLURB = { fast: 'Quickest updates, less detail.', small: 'Best balance for walking.', smallhd: 'Finer detail, about half the speed.', base: 'Steadier shapes, about half the speed.', basehd: 'Finest shapes. Move slowly.', full: 'Best geometry. Move slowly.' }
let S = {}, hint = null
function toast(m) { $('toast').textContent = m; clearTimeout(hint); hint = setTimeout(() => $('toast').textContent = '', 4500) }
function status() {
  $('empty').hidden = !!replay && !mode || mode === 'test' || chunks.size > 0 || !!S.fail || seen
  if (replay && mode !== 'computer') return
  const el = $('status'), [c, m] = S.fail ? ['bad', S.fail] : S.get ? ['busy', S.get] : S.loading ? ['busy', 'Loading the model'] : S.off ? ['bad', 'Wake has stopped on this Mac. Start it again.'] : !S.model ? ['busy', 'Starting up'] :
    S.finishing != null && S.what === 'object' && S.behind > 1 ? ['busy', `Finishing the video: ${Math.round(S.behind)} s left`] :
    S.finishing != null ? ['busy', `${{ get: 'Getting the VGGT model', best: 'Measuring everything again', object: 'Making the model' }[S.what] || 'Making it realistic'}: ${Math.round(S.finishing * 100)}%`] : S.state === 'lost' ? ['bad', 'Lost the way. Point the phone at something already mapped.'] : S.state === 'paused' ? ['', chunks.size ? 'Phone paused. The world is still here.' : 'Phone paused'] : S.state === 'tracking' ? ['on', 'Mapping live'] : ['', 'Waiting for your phone']
  if (el.className !== c) el.className = c; const s = el.lastElementChild; if (s.textContent !== m) s.textContent = m
}
const num = n => n >= 1e6 ? (n / 1e6).toFixed(2) + ' M' : n >= 1e4 ? Math.round(n / 1e3) + ' k' : String(n)
function stats() {
  if ($('panel').hidden) return; const r = [['View', Math.round(gov.fps) + ' fps'], ['Points drawn', num(gov.drawn) + ' of ' + num(S.points ?? total)]]
  if (S.model_ms) r.push(['World update', S.model_ms + ' ms']); if (S.track_ms) r.push(['Camera tracking', S.track_ms + ' ms']); if (S.fps) r.push(['Phone video', S.fps + ' fps'])
  r.push(['Keyframes', S.keyframes ?? chunks.size]); if (S.loops) r.push(['Places recognised', S.loops]); if (S.gpu_gb) r.push(['Model memory', S.gpu_gb + ' GB'], ['Memory free', S.free_gb + ' GB'])
  $('stats').replaceChildren(...r.flatMap(([a, b]) => { const x = document.createElement('dt'), y = document.createElement('dd'); x.textContent = a; y.textContent = b; return [x, y] }))
}
function models(list, want) {
  $('models').replaceChildren(...Object.entries(list).map(([k, m]) => { const b = document.createElement('button'), s = document.createElement('small'), t = document.createElement('span'), i = document.createElement('i'); b.role = 'radio'; b.dataset.key = k; tick(b, k === want); t.append(Object.assign(document.createElement('b'), { textContent: m.label || m })); if (m.made) { i.textContent = m.made; i.className = m.made === 'Fine-tuned' ? 'tag own' : 'tag'; t.append(' ', i) } b.append(t, s); s.textContent = m.note || BLURB[k] || ''; b.onclick = () => { mark(k); send({ do: 'model', key: k }) }; return b }))
}
for (const b of $('modes').children) tick(b, b.dataset.mode === rig.mode)
const mark = k => { for (const b of $('models').children) tick(b, b.dataset.key === k) }
$('modes').onclick = e => e.target.dataset.mode && setMode(e.target.dataset.mode); $('behind').onclick = () => behind(!rig.behind)
$('more').onclick = () => { const p = $('panel'); p.hidden = !p.hidden; $('toast').textContent = ''; if (!p.hidden) p.scrollTop = 0; $('more').setAttribute('aria-expanded', !p.hidden); stats() }
addEventListener('keydown', e => { if (e.key === 'Escape' && !$('panel').hidden && !$('pair').open) { $('more').click(); $('more').focus() } })
$('cutaway').onchange = e => U.open.value = +e.target.checked
$('size').oninput = e => U.size.value = +e.target.value; $('carve').onchange = e => send({ do: 'carve', on: e.target.checked })
$('save').onclick = () => {
  const parts = [], p = V(); let n = 0
  chunks.forEach(c => {
    const a = c.mesh.geometry.attributes, q = a.position.array, k = a.color.array, u = c.mesh.material.uniforms, out = new DataView(new ArrayBuffer(c.n * 15)); let o = 0
    for (let i = 0; i < c.n * 4; i += 4) { if (!q[i + 3]) continue; p.set(q[i], q[i + 1], q[i + 2]).divideScalar(65535).multiply(u.ext.value).add(u.lo.value).applyMatrix4(c.mesh.matrix); out.setFloat32(o, p.x, true); out.setFloat32(o + 4, p.y, true); out.setFloat32(o + 8, p.z, true); out.setUint8(o + 12, k[i]); out.setUint8(o + 13, k[i + 1]); out.setUint8(o + 14, k[i + 2]); o += 15; n++ }
    parts.push(out.buffer.slice(0, o))
  })
  if (!n) return toast('There is nothing to save yet.')
  save(new Blob([`ply\nformat binary_little_endian 1.0\nelement vertex ${n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`, ...parts]), `wake-${new Date().toISOString().slice(0, 10)}.ply`)
}
// a whole world in one file: the same messages the engine sends, so opening it is replaying it
let opened = false
const packed = (h, ...parts) => { const j = new TextEncoder().encode(JSON.stringify(h)), pad = new Uint8Array(4 + Math.ceil(j.length / 4) * 4).fill(32); new DataView(pad.buffer).setUint32(0, pad.length - 4, true); pad.set(j, 4); const b = new Blob([pad, ...parts]), n = new Uint32Array([0, b.size]); return [n, b] }
$('keep').onclick = () => {
  if (!chunks.size) return toast('There is nothing to save yet.'); const out = []
  chunks.forEach(c => { const a = c.mesh.geometry.attributes; out.push(...packed({ ...c.h, m: [...c.mesh.matrix.elements], photo: c.shot?.size || 0 }, a.position.array, a.color.array, a.normal.array, ...(c.shot ? [c.shot] : []))) })
  out.push(...packed({ type: 'path', all: path.map(p => [p.x, p.y, p.z]), floors: path.map((_, i) => floors[i] ?? floor) })); if (pose) out.push(...packed(pose))
  if (skins.size) { chunks.forEach((c, id) => c.veiled && out.push(...packed({ type: 'veil', id, n: c.veiled.length }, c.veiled))); skins.forEach(m => out.push(...m.userData.raw)); if (fill) out.push(...fill.userData.raw); out.push(...packed({ type: 'finished' })) }
  const [head, ...rest] = deck.save([...chunks.values()].map(c => [c.h.id, Math.round(c.at)])); if (head.poses.length) out.push(...packed(head, ...rest))
  save(new Blob(['WAKE0001', ...out]), `world-${new Date().toISOString().slice(0, 10)}.wake`)
}
$('unpack').onclick = () => $('pack').click(); $('pack').onchange = () => { const f = $('pack').files[0]; $('pack').value = ''; if (f) unpack(f) }
async function unpack(f) {
  const b = await f.arrayBuffer(), v = new DataView(b); if (text.decode(new Uint8Array(b, 0, Math.min(8, b.byteLength))) !== 'WAKE0001') return toast('That isn’t a saved Wake world.')
  if (chunks.size && !opened && !confirm('Opening a saved world replaces the one on screen. Save this one first if you want to keep it.')) return
  tape++; reel?.pause(); reel = null; deck.film(null); if (mode !== 'test') send({ do: 'reset' }); await new Promise(r => setTimeout(r, 400)); clear(); opened = false; dismissed = true; $('pair').close()
  try { for (let at = 8; at + 8 <= b.byteLength;) { const n = v.getUint32(at + 4, true); binary(b.slice(at + 8, at + 8 + n)); at += 8 + n } } catch (e) { console.error(e); return toast('Part of that file is damaged. What could be read is shown.') } finally { opened = true }
  toast('Opened ' + f.name)
}
// a video from this computer, played into the engine as if a phone were filming
let reel = null
$('film').onclick = $('emptyFilm').onclick = () => $('file').click(); $('emptyConnect').onclick = () => $('connect').click()
const tools = on => { $('tools').hidden = !on; $('toolsButton').setAttribute('aria-expanded', on) }
$('toolsButton').onclick = () => { tools($('tools').hidden); $('toast').textContent = ''; if (!$('tools').hidden) { if (!$('panel').hidden) $('more').click(); $('tools').querySelector('button:not([hidden])').focus({ focusVisible: false }) } }
$('tools').addEventListener('click', e => { if (e.target.closest('button')) tools(false) })
addEventListener('pointerdown', e => { if (!e.target.closest?.('#tools,#toolsButton')) tools(false) }, true)
addEventListener('keydown', e => { if (e.key === 'Escape' && !$('tools').hidden) { tools(false); $('toolsButton').focus() } })
let greeted = false; try { greeted = localStorage.greeted === '1' } catch {}
const greet = () => { if (greeted) return; greeted = true; try { localStorage.greeted = '1' } catch {} toast(`Drag to look around. ${matchMedia('(pointer:coarse)').matches ? 'Pinch' : 'Scroll'} to zoom.`) }
$('file').onchange = () => { const f = $('file').files[0]; $('file').value = ''; if (f && (!chunks.size || confirm('Opening a video starts a new world. Save this one first if you want to keep it.'))) film(f) }
addEventListener('dragover', e => e.preventDefault()); addEventListener('drop', e => { e.preventDefault(); const w = [...e.dataTransfer.files].find(f => f.name.endsWith('.wake')); if (w) return unpack(w); const f = [...e.dataTransfer.files].find(f => f.type.startsWith('video/')); if (!f || (replay && mode !== 'computer')) return; if (!chunks.size || confirm('Opening a video starts a new world. Save this one first if you want to keep it.')) film(f) })
async function film(file) {
  reel?.pause(); const v = reel = document.createElement('video'), c = document.createElement('canvas'), x = c.getContext('2d', { alpha: false }); v.muted = true; v.playsInline = true; v.src = URL.createObjectURL(file)
  dismissed = true; $('pair').close(); let n = 0, busy = false, ended = false
  try { await new Promise((ok, no) => { v.onloadeddata = ok; v.onerror = no }) } catch { return toast('This browser can’t play that video. Try an MP4.') }
  if (chunks.size) send({ do: 'reset' }); deck.film(null); clear(); deck.film(v); soundOf(file).then(u => deck.filmSound(v, u)); toast('Building from ' + file.name); v.onended = () => { ended = true; toast('End of the video. Look around.') }
  const k = Math.min(1, 960 / Math.max(v.videoWidth, v.videoHeight)); c.width = Math.round(v.videoWidth * k); c.height = Math.round(v.videoHeight * k); let was = -1
  while (reel === v && !ended) {
    const live = S.model && !S.loading && !S.get && !S.fail; if (S.fail) break
    if (live && v.paused && !v.ended) await v.play().catch(() => {}); if (!live && !v.paused) v.pause()
    v.muted = !deck.sounding; v.playbackRate = clamp(450 / (S.model_ms || 450), .4, 1)                       // slower computers get more time per metre
    if (live && !busy && v.currentTime !== was) { was = v.currentTime; busy = true; x.drawImage(v, 0, 0, c.width, c.height); c.toBlob(async b => { if (reel === v) picture(await b.arrayBuffer(), { t: ++n, device: 'video' }); busy = false }, 'image/jpeg', .85) }
    await new Promise(r => setTimeout(r, 45))
  }
  URL.revokeObjectURL(v.src); if (reel === v) { reel = null; deck.film(null) }
}
const picture = (jpg, meta) => engine ? engine.picture(jpg, meta) : ws?.readyState === 1 && ws.send(jpg)
// keep the screen on while mapping
let lamp = null
async function awake() { const on = S.state === 'tracking' || S.phone; if (on && !lamp && document.visibilityState === 'visible') { lamp = await navigator.wakeLock?.request('screen').catch(() => null) ?? null; lamp?.addEventListener('release', () => lamp = null) } else if (!on && lamp) lamp.release() }
setInterval(awake, 5000)
let sure = 0; $('reset').onclick = e => { if (sure) { send({ do: 'reset' }); done() } else { e.target.textContent = 'Erase world?'; sure = setTimeout(done, 3000) } function done() { clearTimeout(sure); sure = 0; e.target.textContent = 'Start over' } }
let dismissed = false; $('connect').onclick = () => { $('pair').showModal(); $('later').focus() }; $('later').onclick = () => { dismissed = true; $('pair').close() }; $('pair').addEventListener('cancel', () => dismissed = true)
let seen = false
async function video(buf, at) {
  const b = await createImageBitmap(new Blob([new Uint8Array(buf, at)], { type: 'image/jpeg' })).catch(() => null); if (!b) return; deck.picture(b, new Uint8Array(buf, at)); if (deck.re.on) return b.close(); picture1(b)
}
function picture1(b) {
  const c = $('video')
  if (c.width !== b.width || c.height !== b.height) { c.width = b.width; c.height = b.height; videoTex.dispose(); $('live').className = b.height > b.width ? 'tall' : '' }
  c.getContext('2d').drawImage(b, 0, 0); b.close(); videoTex.needsUpdate = true; $('live').hidden = false
}

// ---------------------------------------------------------------- messages
const text = new TextDecoder()
function binary(buf, off = 0) { const n = new DataView(buf).getUint32(off, true); handle(JSON.parse(text.decode(new Uint8Array(buf, off + 4, n))), buf, off + 4 + n) }
function handle(d, buf, at) {
  switch (d.type) {
    case 'chunk': if (opened) { opened = false; clear(); toast('A new world has started. The one you opened is still in its file.') } addChunk(d, buf, at); break
    case 'hide': hide(d.id, new Uint32Array(buf, at, d.n)); break
    case 'video': video(buf, at); break
    case 'finishing': S.finishing = d.f; S.what = d.what; status(); if (d.f == null && !d.ok) toast('That did not work. The world is unchanged.'); break
    case 'skin': (parts ||= []); addSkin(d, buf, at); break
    case 'veil': veil(d.id, new Uint8Array(buf.slice(at, at + d.n))); break
    case 'object': carved(d, buf, at); break
    case 'fill': addFill(d, buf, at); break
    case 'finished': finishEnd(d); drape(); S.finishing = null; status(); if (sleepy) { whole = true; if (S.room) corners(S.room); toast('Your room is ready. Look around, or press Walk to stand in it.') } break
    case 'sound': deck.sound(new Uint8Array(buf, at)); break
    case 'tape': deck.load(d, buf, at); for (const [id, t] of d.at) { const c = chunks.get(id); if (c) c.at = t } break
    case 'pose': onPose(d); break
    case 'path': if (d.all) { path = d.all.map(p => V(...p)); floors = d.floors || []; if (d.floors?.length) floor = d.floors.at(-1); while (deck.tape.path.length < path.length) deck.step() } else { path.push(V(...d.add)); floors.push(floor); deck.step() } drawTrail(); break
    case 'poses': correct(d); break
    case 'reset': if (opened) break; clear(); whole = false; S.finishing = null; status(); break
    case 'loading': S.loading = true; status(); break
    case 'loaded': S.loading = false; S.get = null; got = false; mark(d.model); status(); break
    case 'error': S.loading = false; S.get = null; got = false; toast(d.message); break
    case 'hello': models(d.models, d.want); $('carve').checked = d.carve; $('qr').src = 'qr.svg'; if (!opened) clear(); S = {}; break
    case 'stats': if (S.fail) break; S = { loading: S.loading && d.model !== d.want, get: got ? S.get : null, finishing: S.finishing, what: S.what, ...d }; status(); if (coma) { if (d.coma) rounds(d.coma, d.behind); else send({ do: 'coma', on: true }) } if (d.people != null && (odd = d.people === alone ? 0 : odd + 1) > 4) { odd = 0; alone = d.people; $('people').setAttribute('aria-pressed', alone) } if (sleepy) { if (d.room) corners(d.room); else send({ do: 'sleepy', on: true }) } if (d.best) { $('bestrow').hidden = false; $('best').checked = d.best.on; if (!d.best.ready) $('bestnote').textContent = 'VGGT measures everything again when you stop. Takes minutes. First use downloads 3.8 GB.' } if (d.phone && !seen) { seen = true; $('pair').close() } if (!d.phone && !seen && !dismissed && d.model && !d.keyframes && !$('pair').open) $('pair').showModal()
  }
}
let ws, engine; const send = d => engine ? engine.send(d) : ws?.readyState === 1 && ws.send(JSON.stringify(d))
function dial() {
  ws = new WebSocket(`ws://${location.host}/ws`); ws.binaryType = 'arraybuffer'
  ws.onmessage = e => typeof e.data === 'string' ? handle(JSON.parse(e.data)) : binary(e.data)
  ws.onclose = () => { S = { off: true }; status(); setTimeout(dial, 1500) }
}
let tape = 0
async function play(url) {
  const me = ++tape
  const root = document.documentElement, repo = root.dataset.repo
  $('models').closest('section').hidden = true; $('reset').hidden = true; $('carve').closest('label').hidden = true
  $('connect').textContent = 'Use my phone'; $('connect').onclick = () => location.href = /Android|iPhone|iPad|Mobi/.test(navigator.userAgent) ? 'phone.html' : 'app.html?as=computer'
  const note = t => { $('status').className = 'on'; $('status').lastElementChild.textContent = t }
  S = { model: 'demo', state: 'tracking' }; $('status').className = 'busy'; $('status').lastElementChild.textContent = 'Loading a recorded walk'
  const r = await fetch(url); if (!r.ok) { $('status').className = 'bad'; $('status').lastElementChild.textContent = 'The recorded walk didn’t load. Reload the page to try again.'; return }
  // play while it downloads; a slow connection only stretches the walk
  const reader = r.body.getReader(), parts = []; let have = 0, clock = null
  const take = async n => {
    while (have < n) { const { done, value } = await reader.read(); if (done) return null; parts.push(value); have += value.length }
    const out = new Uint8Array(n); let k = 0
    while (k < n) { const p = parts[0], m = Math.min(p.length, n - k); out.set(p.subarray(0, m), k); k += m; if (m === p.length) parts.shift(); else parts[0] = p.subarray(m) }
    have -= n; return out.buffer
  }
  for (let head; (head = await take(8));) {
    const dv = new DataView(head), t = dv.getUint32(0, true), body = await take(dv.getUint32(4, true)); if (!body) break
    if (clock === null) { clock = performance.now() - t; note('Recorded test walk') }
    const wait = t - (performance.now() - clock); if (wait > 4) await new Promise(r => setTimeout(r, wait)); else if (wait < -250) clock -= wait
    if (tape !== me) return
    binary(body)
  }
  note('End of the walk. Look around.')
}
window.wake = { shine, hunch, metre, stroll, maker, strike, deck, skins, unpack, cam, way, film, get S() { return S }, path: () => path, gov, rig, gl, rt, U, world, over, postScene, chunks, setMode, behind, get total() { return total } }
// install as an app
let offer = null
addEventListener('beforeinstallprompt', e => { e.preventDefault(); offer = e; $('install').hidden = false })
addEventListener('appinstalled', () => { offer = null; $('install').hidden = true; toast('Wake is installed.') })
$('install').onclick = async () => { if (!offer) return; const o = offer; offer = null; $('install').hidden = true; o.prompt(); await o.userChoice }

// ---------------------------------------------------------------- the website: pick what this device is
async function map() {
  const { live, obstacle } = await import('./live.js'), no = await obstacle(); if (no) return no
  mode = 'computer'; $('home').hidden = false
  models(WEB, 'small')
  $('pairTitle').textContent = 'Connect your phone'; $('qr').hidden = true
  const steps = html => $('pair').querySelector('ol').innerHTML = html
  steps('<li>Getting a code…</li>'); $('pair').showModal(); $('later').focus(); S = { get: 'Getting the 3D model' }; status()
  const fail = why => { S = { fail: why === 'gpu' ? 'This computer’s graphics chip can’t run the 3D model.' : why === 'lost' ? 'The graphics chip stopped responding. Reload the page.' : 'The 3D engine didn’t start. Check your internet and reload the page.' }; $('pair').close(); status(); console.error(why) }
  engine = await live({ handle, binary, on: {
    progress(f, n) { if (!S.fail) { got = f < 1; S.get = f < 1 ? `Getting the 3D model: ${Math.floor(f * 100)}% of ${Math.round(n / 1e6)} MB` : 'Starting the 3D engine'; status() } },
    ready() { S.get = null; S.loading = false; status() }, linked() { seen = true; $('pair').close() }, fail,
    offline(is) { if (is) steps('<li>The pairing service can’t be reached. Check your internet. Trying again…</li>') },
    code(code, link, picture) {
      $('qr').src = picture; $('qr').hidden = false; const url = link.replace(/^https?:\/\//, '').replace(/phone\.html#.*/, '')
      steps('<li>Put both on the same Wi‑Fi.</li><li>Scan the code with your phone’s camera and open the link.</li><li>Tap <b>Start</b> and walk.</li>')
      const p = $('typed') || $('pair').querySelector('ol').insertAdjacentElement('afterend', Object.assign(document.createElement('p'), { id: 'typed' })); p.replaceChildren('Can’t scan? On your phone open ', Object.assign(document.createElement('b'), { textContent: url }), ', choose I’m on a phone and type ', Object.assign(document.createElement('b'), { className: 'code', textContent: code }))
    } } }).catch(e => { fail(String(e)); return null })
}
async function choose(as) {
  $('sorry').hidden = true
  if (as === 'phone') { location.href = 'phone.html'; return }
  if (as === 'computer') {
    const no = await map(); if (no) { $('sorry').textContent = no; $('sorry').hidden = false; if (!$('start').open) $('start').showModal(); return }
  } else { mode = 'test'; $('home').hidden = false; play(replay).then(() => navigator.serviceWorker?.register('sw.js')).catch(() => {}) }
  $('start').close()
}
if (new URLSearchParams(location.search).has('coma')) { coma = true; $('coma').hidden = false; rounds(null); $('comaButton').setAttribute('aria-pressed', true) }
if (new URLSearchParams(location.search).has('sleepy')) { sleepy = true; $('sleepy').hidden = false; corners(null); $('sleepyButton').setAttribute('aria-pressed', true); document.body.classList.add('coma') }
if (!replay) { $('more-programs').hidden = false; dial() }
else {
  const as = new URLSearchParams(location.search).get('as')
  if (/Android|iPhone|iPad|Mobi/.test(navigator.userAgent)) $('start').querySelector('.ways').prepend($('start').querySelector('[data-as=phone]'))
  $('status').parentElement.hidden = false; $('status').lastElementChild.textContent = 'Ready'; $('status').className = ''
  $('start').addEventListener('cancel', e => e.preventDefault())
  let chosen = false; const choose1 = async a => { if (chosen) return; chosen = true; await choose(a); if (!$('sorry').hidden) chosen = false }                       // one engine is enough
  $('start').onclick = e => { const b = e.target.closest('[data-as]'); if (b) choose1(b.dataset.as) }
  $('home').onclick = () => location.href = './'
  if (['computer', 'phone', 'test'].includes(as)) choose1(as); else { $('start').showModal(); $('start').querySelector('[data-as]').focus({ focusVisible: false }) }
}
