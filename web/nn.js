// DuneMASt3R small on WebGPU, written for this one network.
// Tensors are half floats, channels last, packed in vec4. Shapes are baked into the shaders.
const HEADS = 12, PATCH = 14                              // the encoder has one head per 64 channels
const range = n => [...Array(n).keys()], each = (n, f) => range(n).map(f).join('')

export async function openGPU() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter || !adapter.features.has('shader-f16')) return null
  const big = Math.min(adapter.limits.maxStorageBufferBindingSize, 2 ** 28)
  if (big < 2 ** 26) return null
  return adapter.requestDevice({ requiredFeatures: ['shader-f16'], requiredLimits: { maxStorageBufferBindingSize: big, maxBufferSize: Math.min(adapter.limits.maxBufferSize, 2 ** 28) } })
}

export class Net {
  constructor(dev, index, weights) {
    this.dev = dev; this.index = index; this.raw = weights; this.pipes = new Map(); this.w = new Map(); this.plans = new Map(); this.dim = index.cls[3][2]
  }

  // weights ----------------------------------------------------------
  bytes(name) { const [at, n] = this.index[name]; return new Uint8Array(this.raw.buffer, this.raw.byteOffset + at, n) }
  buffer(size, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) { return this.dev.createBuffer({ size: Math.ceil(size / 16) * 16, usage }) }
  upload(data) { const pad = new Uint8Array(Math.ceil(data.byteLength / 4) * 4); pad.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)); const b = this.buffer(pad.length); this.dev.queue.writeBuffer(b, 0, pad); return b }
  vec(name) { if (!this.w.has(name)) this.w.set(name, this.upload(this.bytes(name))); return this.w.get(name) }

  /** Linear weights unpacked into 4x4 blocks: block [x, k] maps inputs 4k.. to outputs 4x.. */
  matrix(name) {
    const key = 'm:' + name; if (this.w.has(key)) return this.w.get(key)
    let out
    if (this.index[name + '.q']) {
      const [, , , [n, nb, blob]] = this.index[name + '.q'], K = this.width[name] ?? nb * 32, four = blob === 16
      const q = this.upload(this.bytes(name + '.q')), s = this.upload(this.bytes(name + '.s')); out = this.buffer(n * K * 2)
      this.once(`enable f16;@group(0)@binding(0)var<storage,read>q:array<u32>;@group(0)@binding(1)var<storage,read>s:array<f16>;@group(0)@binding(2)var<storage,read_write>o:array<mat4x4<f16>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u,@builtin(num_workgroups)w:vec3u){let id=g.x+g.y*w.x*64u;if(id>=${n * K / 16}u){return;}let x=id/${K / 4}u;let k=id%${K / 4}u;var m:mat4x4<f16>;
for(var j=0u;j<4u;j++){let r=x*4u+j;let b=k/8u;let c=(k%8u)*4u;let v=s[r*${nb}u+b];let at=(r*${nb}u+b)*${blob / 4}u;
${four ? 'let u=(q[at+c/8u]>>((c%8u)*4u));for(var i=0u;i<4u;i++){m[i][j]=(f16((u>>(i*4u))&15u)-8.)*v;}' : 'let u=q[at+c/4u];for(var i=0u;i<4u;i++){m[i][j]=(f16((u>>(i*8u))&255u)-128.)*v;}'}}
o[id]=m;}`, [q, s, out], n * K / 16 / 64)
      q.destroy(); s.destroy()
    } else {                                                    // convolutions: [out, in, h, w], inputs ordered by tap, then channel
      const [, , , [n, c, h = 1, w = 1]] = this.index[name], T = h * w, K = c * T, src = this.upload(this.bytes(name)); out = this.buffer(n * K * 2)
      this.once(`enable f16;@group(0)@binding(0)var<storage,read>q:array<f16>;@group(0)@binding(1)var<storage,read_write>o:array<mat4x4<f16>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u,@builtin(num_workgroups)w:vec3u){let id=g.x+g.y*w.x*64u;if(id>=${n * K / 16}u){return;}let x=id/${K / 4}u;let k=id%${K / 4}u;let t=k/${c / 4}u;let ch=(k%${c / 4}u)*4u;var m:mat4x4<f16>;
for(var j=0u;j<4u;j++){for(var i=0u;i<4u;i++){m[i][j]=q[((x*4u+j)*${c}u+ch+i)*${T}u+t];}}o[id]=m;}`, [src, out], n * K / 16 / 64)
      src.destroy()
    }
    this.w.set(key, out); return out
  }

  /** The upsampling layers store [in, out, k, k]; reorder to one matrix per output position. */
  upMatrix(name) {
    const key = 'u:' + name; if (this.w.has(key)) return this.w.get(key)
    const [, , , [c, n, k]] = this.index[name], src = this.upload(this.bytes(name)), out = this.buffer(c * n * k * k * 2)
    this.once(`enable f16;@group(0)@binding(0)var<storage,read>q:array<f16>;@group(0)@binding(1)var<storage,read_write>o:array<mat4x4<f16>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u){let id=g.x;if(id>=${c * n * k * k / 16}u){return;}let t=id/${c * n / 16}u;let r=id%${c * n / 16}u;let x=r/${c / 4}u;let ch=(r%${c / 4}u)*4u;var m:mat4x4<f16>;
for(var j=0u;j<4u;j++){for(var i=0u;i<4u;i++){m[i][j]=q[((ch+i)*${n}u+x*4u+j)*${k * k}u+t];}}o[id]=m;}`, [src, out], c * n * k * k / 16 / 64)
    src.destroy(); this.w.set(key, out); return out
  }

  pipe(code) { if (!this.pipes.has(code)) this.pipes.set(code, this.dev.createComputePipeline({ layout: 'auto', compute: { module: this.dev.createShaderModule({ code }), entryPoint: 'main' } })); return this.pipes.get(code) }
  bind(p, bufs) { return this.dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) }) }
  once(code, bufs, groups) {
    const n = Math.ceil(groups), y = Math.ceil(n / 65535), p = this.pipe(code), e = this.dev.createCommandEncoder(), c = e.beginComputePass()
    c.setPipeline(p); c.setBindGroup(0, this.bind(p, bufs)); c.dispatchWorkgroups(Math.ceil(n / y), y); c.end(); this.dev.queue.submit([e.finish()])
  }

  // graph building ---------------------------------------------------
  begin() { this.ops = []; this.cost = 0 }
  tensor(n, c, buf) { return { n, c, buf } }
  add(out, code, ins, groups, cost = 1) { this.ops.push({ code, ins, out, groups, cost }); return out }
  head(ins, out = 'vec4<f16>') { return 'enable f16;' + ins.map((t, i) => `@group(0)@binding(${i})var<storage,read>i${i}:array<${t}>;`).join('') + `@group(0)@binding(${ins.length})var<storage,read_write>o:array<${out}>;` }

  linear(x, name, { gelu = false, plus = null, scale = null, bias = '.b', weight = '' } = {}) {
    const W = this.matrix(name + weight), b = this.vec(name + bias), K = x.c, M = this.index[name + bias][1] / 2, k4 = K / 4, m4 = M / 4, R = 8
    const ins = [x, W, b], types = ['vec4<f16>', 'mat4x4<f16>', 'vec4<f16>']; let sc = '', pl = ''
    if (scale) { sc = `*i${ins.length}[g.x]`; ins.push(this.vec(scale)); types.push('vec4<f16>') }
    if (plus) { pl = `i${ins.length}[p]+`; ins.push(plus); types.push('vec4<f16>') }
    return this.add(this.tensor(x.n, M), this.head(types) + (gelu ? GELU : '') + `
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id)g:vec3u){let y=g.y*${R}u;if(y>=${x.n}u||g.x>=${m4}u){return;}${each(R, r => `var s${r}=i2[g.x];`)}
for(var k=0u;k<${k4}u;k++){let m=i1[g.x*${k4}u+k];${each(R, r => `s${r}+=m*i0[(y+${r}u)*${k4}u+k];`)}}
${each(R, r => `if(y+${r}u<${x.n}u){let p=(y+${r}u)*${m4}u+g.x;o[p]=${pl}${gelu ? `gelu(s${r})` : `s${r}`}${sc};}`)}}`, ins, [Math.ceil(m4 / 8), Math.ceil(x.n / R / 8)], x.n * K * M)
  }

  norm(x, name, skip = 0) {
    const c4 = x.c / 4, n = x.n - skip
    return this.add(this.tensor(n, x.c), this.head(['vec4<f16>', 'vec4<f16>', 'vec4<f16>']) + `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u){if(g.x>=${n}u){return;}let r=(g.x+${skip}u)*${c4}u;var a=vec4f();for(var k=0u;k<${c4}u;k++){a+=vec4f(i0[r+k]);}let m=dot(a,vec4f(1.))/${x.c}.;
var v=0.;for(var k=0u;k<${c4}u;k++){let d=vec4f(i0[r+k])-m;v+=dot(d,d);}let s=inverseSqrt(v/${x.c}.+1e-6);for(var k=0u;k<${c4}u;k++){o[g.x*${c4}u+k]=vec4<f16>((vec4f(i0[r+k])-m)*s)*i1[k]+i2[k];}}`, [x, this.vec(name + '.weight'), this.vec(name + '.bias')], [Math.ceil(n / 64), 1], x.n * x.c * 8)
  }

  /** Split off one of the packed q, k, v, order it by head, and turn it by its grid position. */
  heads(x, at, dim, heads, rope) {
    const h4 = dim / heads / 4, s4 = x.c / 4, turn = rope && `let t=select(p%${rope.W}u,p/${rope.W}u,j<8u);let q=j%8u;let f=pow(vec4f(100.),-vec4f(vec4u(0u,1u,2u,3u)+(q%4u)*4u)/16.)*f32(t);let a=v(p,h,j);let b=v(p,h,select(j-4u,j+4u,q<4u));let r=vec4<f16>(cos(f))*a+select(vec4<f16>(sin(f)),-vec4<f16>(sin(f)),q<4u)*b;`
    return this.add(this.tensor(x.n, dim), this.head(['vec4<f16>']) + `fn v(p:u32,h:u32,j:u32)->vec4<f16>{return i0[p*${s4}u+${at * dim / 4}u+h*${h4}u+j];}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u,@builtin(num_workgroups)w:vec3u){let id=g.x+g.y*w.x*64u;if(id>=${x.n * dim / 4}u){return;}let j=id%${h4}u;let p=(id/${h4}u)%${x.n}u;let h=id/${h4 * x.n}u;${turn || 'let r=v(p,h,j);'}o[id]=r;}`, [x], [Math.ceil(x.n * dim / 256), 1], x.n * dim * 4)
  }

  attend(q, k, v, heads) {
    const N = q.n, h4 = q.c / heads / 4, n4 = Math.ceil(N / 4), full = heads * N * n4
    // scores need full precision: the raw products overflow half floats
    const s = this.add({ n: heads * N, c: n4 * 4, wide: true }, this.head(['vec4<f16>', 'vec4<f16>'], 'vec4f') + `
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id)g:vec3u){let y=g.y*4u;if(y>=${N}u||g.x>=${n4}u){return;}let kb=(g.z*${N}u+g.x*4u)*${h4}u;let qb=(g.z*${N}u+y)*${h4}u;${each(4, r => `var s${r}=vec4f();`)}
for(var k=0u;k<${h4}u;k++){let m=transpose(mat4x4f(vec4f(i1[kb+k]),vec4f(i1[kb+${h4}u+k]),vec4f(i1[kb+${2 * h4}u+k]),vec4f(i1[kb+${3 * h4}u+k])));${each(4, r => `s${r}+=m*vec4f(i0[qb+${r * h4}u+k]);`)}}
${each(4, r => `if(y+${r}u<${N}u){o[(g.z*${N}u+y+${r}u)*${n4}u+g.x]=s${r}*${1 / Math.sqrt(h4 * 4)};}`)}}`, [q, k], [Math.ceil(n4 / 8), Math.ceil(N / 32), heads], heads * N * N * h4 * 4)
    const tail = N % 4 ? `if(k==${n4 - 1}u){for(var j=${N % 4}u;j<4u;j++){x[j]=-1e9;}}` : ''
    const p = this.add(this.tensor(heads * N, n4 * 4), this.head(['vec4f']) + `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u){if(g.x>=${heads * N}u){return;}let r=g.x*${n4}u;var m=vec4f(-1e9);for(var k=0u;k<${n4}u;k++){var x=i0[r+k];${tail}m=max(m,x);}let t=max(max(m.x,m.y),max(m.z,m.w));
var a=vec4f();for(var k=0u;k<${n4}u;k++){var x=i0[r+k];${tail}a+=exp(x-t);}let z=1./dot(a,vec4f(1.));for(var k=0u;k<${n4}u;k++){var x=i0[r+k];${tail}o[r+k]=vec4<f16>(exp(x-t)*z);}}`, [s], [Math.ceil(heads * N / 64), 1], full * 16)
    const d4 = q.c / 4                                          // back to [token, heads * dim]
    return this.add(this.tensor(N, q.c), this.head(['vec4<f16>', 'vec4<f16>']) + `
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id)g:vec3u){let y=g.y*4u;if(y>=${N}u||g.x>=${d4}u){return;}let h=g.x/${h4}u;let j=g.x%${h4}u;let vb=h*${N * h4}u+j;let sb=(h*${N}u+y)*${n4}u;${each(4, r => `var s${r}=vec4<f16>();`)}
for(var k=0u;k<${n4}u;k++){let m=mat4x4<f16>(i1[vb+k*${4 * h4}u],i1[vb+k*${4 * h4}u+${h4}u],i1[vb+k*${4 * h4}u+${2 * h4}u],i1[vb+k*${4 * h4}u+${3 * h4}u]);${each(4, r => `s${r}+=m*i0[sb+${r * n4}u+k];`)}}
${each(4, r => `if(y+${r}u<${N}u){o[(y+${r}u)*${d4}u+g.x]=s${r};}`)}}`, [p, v], [Math.ceil(d4 / 8), Math.ceil(N / 32)], heads * N * N * h4 * 4)
  }

  conv3(x, name, H, W, { relu = false, stride = 1, bias = true, plus = null } = {}) {
    const w = this.matrix(name + '.weight'), M = this.index[name + '.weight'][3][0], c4 = x.c / 4, m4 = M / 4, h = Math.ceil(H / stride), q = Math.ceil(W / stride), P = stride === 1 ? 4 : 1
    const ins = [x, w], types = ['vec4<f16>', 'mat4x4<f16>']; let b = 'vec4<f16>()', pl = ''
    if (bias) { b = `i${ins.length}[g.x]`; ins.push(this.vec(name + '.bias')); types.push('vec4<f16>') }
    if (plus) { pl = `+i${ins.length}[at]`; ins.push(plus); types.push('vec4<f16>') }
    const load = e => relu ? `max(${e},vec4<f16>())` : e
    // four neighbouring pixels share their six input columns
    return this.add(this.tensor(h * q, M), this.head(types) + `
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id)g:vec3u){let x0=i32(g.y)*${P * stride};let y0=i32(g.z)*${stride};if(g.x>=${m4}u||x0>=${W}||y0>=${H}){return;}
${each(P, p => `var s${p}=${b};`)}for(var t=0;t<3;t++){let y=y0+t-1;if(y<0||y>=${H}){continue;}let r=y*${W};
${each(P + 2, c => `let k${c}=f16(x0+${c - 1}>=0&&x0+${c - 1}<${W});let q${c}=u32(r+clamp(x0+${c - 1},0,${W - 1}))*${c4}u;`)}
let wb=(g.x*9u+u32(t)*3u)*${c4}u;for(var k=0u;k<${c4}u;k++){${each(P + 2, c => `let v${c}=${load(`i0[q${c}+k]`)}*k${c};`)}
${each(3, d => `{let m=i1[wb+${d * c4}u+k];${each(P, p => `s${p}+=m*v${p + d};`)}}`)}}}
${each(P, p => `if(x0/${stride}+${p}<${q}){let at=(g.z*${q}u+u32(x0/${stride})+${p}u)*${m4}u+g.x;o[at]=s${p}${pl};}`)}}`, ins, [Math.ceil(m4 / 4), Math.ceil(q / P / 4), Math.ceil(h / 4)], h * q * 9 * x.c * M)
  }

  up(x, name, H, W, k) {
    const w = this.upMatrix(name + '.weight'), M = this.index[name + '.weight'][3][1], c4 = x.c / 4, m4 = M / 4
    return this.add(this.tensor(H * W * k * k, M), this.head(['vec4<f16>', 'mat4x4<f16>', 'vec4<f16>']) + `
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id)g:vec3u){if(g.x>=${m4}u||g.y>=${W * k}u||g.z>=${H * k}u){return;}var s=i2[g.x];let p=((g.z/${k}u)*${W}u+g.y/${k}u)*${c4}u;let t=((g.z%${k}u)*${k}u+g.y%${k}u)*${m4 * c4}u+g.x*${c4}u;
for(var j=0u;j<${c4}u;j++){s+=i1[t+j]*i0[p+j];}o[(g.z*${W * k}u+g.y)*${m4}u+g.x]=s;}`, [x, w, this.vec(name + '.bias')], [Math.ceil(m4 / 4), Math.ceil(W * k / 4), Math.ceil(H * k / 4)], H * W * k * k * x.c * M)
  }

  /** Bilinear with aligned corners from H x W to h x w, keeping the first ch x cw pixels. */
  resize(x, H, W, h, w, ch = h, cw = w) {
    const c4 = x.c / 4
    return this.add(this.tensor(ch * cw, x.c), this.head(['vec4<f16>']) + `
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id)g:vec3u){if(g.x>=${c4}u||g.y>=${cw}u||g.z>=${ch}u){return;}let p=vec2f(f32(g.y)*${(W - 1) / (w - 1)},f32(g.z)*${(H - 1) / (h - 1)});let a=min(vec2u(p),vec2u(${W - 2}u,${H - 2}u));let f=vec2<f16>(p-vec2f(a));let q=(a.y*${W}u+a.x)*${c4}u+g.x;
o[(g.z*${cw}u+g.y)*${c4}u+g.x]=mix(mix(i0[q],i0[q+${c4}u],f.x),mix(i0[q+${W * c4}u],i0[q+${W * c4 + c4}u],f.x),f.y);}`, [x], [Math.ceil(c4 / 4), Math.ceil(cw / 4), Math.ceil(ch / 4)], ch * cw * x.c * 8)
  }

  // the network ------------------------------------------------------
  encoder(H, W) {
    this.begin(); const N = H * W, D = this.dim, h = D / 64, image = this.tensor(N, 3 * PATCH * PATCH, this.buffer(N * 3 * PATCH * PATCH * 2)), p = 'encoder.patch_embed.proj'
    let x = this.linear(image, p, { bias: '.bias', weight: '.flat' })
    x = this.add(this.tensor(N + 1, D), this.head(['vec4<f16>', 'vec4<f16>', 'vec4<f16>']) + `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u){let id=g.x;if(id>=${(N + 1) * D / 4}u){return;}if(id<${D / 4}u){o[id]=i1[id]+i2[id];}else{o[id]=i0[id-${D / 4}u]+i2[id];}}`, [x, this.vec('cls'), this.vec(`pos_${H}_${W}`)], [Math.ceil((N + 1) * D / 256), 1], N * D * 4)
    for (let i = 0; i < 12; i++) {
      const b = `encoder.blocks.0.${i}.`, qkv = this.linear(this.norm(x, b + 'norm1'), b + 'attn.qkv'), [q, k, v] = range(3).map(j => this.heads(qkv, j, D, h))
      x = this.linear(this.attend(q, k, v, h), b + 'attn.proj', { plus: x, scale: b + 'ls1.gamma' })
      x = this.linear(this.linear(this.norm(x, b + 'norm2'), b + 'mlp.fc1', { gelu: true }), b + 'mlp.fc2', { plus: x, scale: b + 'ls2.gamma' })
    }
    const out = this.norm(x, 'mast3r.enc_norm', 1); return this.plan([image], [out])
  }

  decoder(H, W) {
    this.begin(); const N = H * W, D = 768, E = this.dim, fa = this.tensor(N, E, this.buffer(N * E * 2)), fb = this.tensor(N, E, this.buffer(N * E * 2)), rope = { W }
    const block = (x, y, p) => {
      const qkv = this.linear(this.norm(x, p + 'norm1'), p + 'attn.qkv'), h = (t, j, r = rope) => this.heads(t, j, D, HEADS, r), c = p + 'cross_attn.'
      x = this.linear(this.attend(h(qkv, 0), h(qkv, 1), h(qkv, 2, null), HEADS), p + 'attn.proj', { plus: x })
      const ctx = this.norm(y, p + 'norm_y'), q = this.linear(this.norm(x, p + 'norm2'), c + 'projq'), k = this.linear(ctx, c + 'projk'), v = this.linear(ctx, c + 'projv')
      x = this.linear(this.attend(h(q, 0), h(k, 0), h(v, 0, null), HEADS), c + 'proj', { plus: x })
      return this.linear(this.linear(this.norm(x, p + 'norm3'), p + 'mlp.fc1', { gelu: true }), p + 'mlp.fc2', { plus: x })
    }
    let a = this.linear(fa, 'mast3r.decoder_embed'), b = this.linear(fb, 'mast3r.decoder_embed'); const ha = [fa], hb = [fb]
    for (let i = 0; i < 12; i++) { [a, b] = [block(a, b, `mast3r.dec_blocks.${i}.`), block(b, a, `mast3r.dec_blocks2.${i}.`)]; if (i === 5 || i === 8) { ha.push(a); hb.push(b) } }
    ha.push(this.norm(a, 'mast3r.dec_norm')); hb.push(this.norm(b, 'mast3r.dec_norm'))
    const head = (f, p) => {
      const d = p + 'dpt.', s = d + 'scratch.', one = (x, n) => this.linear(x, n, { bias: '.bias', weight: '.weight' }), size = [[4 * H, 4 * W], [2 * H, 2 * W], [H, W], [H + 1 >> 1, W + 1 >> 1]]
      const ls = f.map((x, i) => one(x, `${d}act_postprocess.${i}.0`))
      ls[0] = this.up(ls[0], d + 'act_postprocess.0.1', H, W, 4); ls[1] = this.up(ls[1], d + 'act_postprocess.1.1', H, W, 2); ls[3] = this.conv3(ls[3], d + 'act_postprocess.3.1', H, W, { stride: 2 })
      const unit = (x, n, h, w, plus = null) => { const y = this.conv3(this.conv3(x, n + '.conv1', h, w, { relu: true }), n + '.conv2', h, w, { relu: true, plus: x }); return plus ? this.sum(y, plus) : y }
      let x = null
      for (const i of [3, 2, 1, 0]) {
        const r = `${s}refinenet${i + 1}.`, [h, w] = size[i], l = this.conv3(ls[i], `${s}layer${i + 1}_rn`, h, w, { bias: false }), [oh, ow] = i ? size[i - 1] : [2 * h, 2 * w]
        x = unit(x ? unit(l, r + 'resConfUnit1', h, w, x) : l, r + 'resConfUnit2', h, w); x = one(this.resize(x, h, w, 2 * h, 2 * w, oh, ow), r + 'out_conv')
      }
      x = this.resize(this.conv3(x, d + 'head.0', 8 * H, 8 * W), 8 * H, 8 * W, 16 * H, 16 * W)
      x = this.resize(this.linear(this.relu(this.conv3(x, d + 'head.2', 16 * H, 16 * W)), d + 'head.4', { bias: '.bias', weight: '.weight' }), 16 * H, 16 * W, PATCH * H, PATCH * W)
      return this.add({ n: x.n, c: 4, wide: true }, this.head(['vec4<f16>'], 'vec4f') + `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u,@builtin(num_workgroups)w:vec3u){let id=g.x+g.y*w.x*64u;if(id>=${x.n}u){return;}let v=vec4f(i0[id]);let d=max(length(v.xyz),1e-8);o[id]=vec4f(v.xyz/d*(exp(d)-1.),1.+exp(v.w));}`, [x], [Math.ceil(x.n / 64), 1], x.n * 16)
    }
    return this.plan([fa, fb], [head(ha, 'mast3r.downstream_head1.'), head(hb, 'mast3r.downstream_head2.')])
  }
  sum(x, y) { return this.add(this.tensor(x.n, x.c), this.head(['vec4<f16>', 'vec4<f16>']) + `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u,@builtin(num_workgroups)w:vec3u){let id=g.x+g.y*w.x*64u;if(id<${x.n * x.c / 4}u){o[id]=i0[id]+i1[id];}}`, [x, y], this.flat(x), x.n * x.c * 2) }
  relu(x) { return this.add(this.tensor(x.n, x.c), this.head(['vec4<f16>']) + `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id)g:vec3u,@builtin(num_workgroups)w:vec3u){let id=g.x+g.y*w.x*64u;if(id<${x.n * x.c / 4}u){o[id]=max(i0[id],vec4<f16>());}}`, [x], this.flat(x), x.n * x.c * 2) }
  flat(x) { const n = Math.ceil(x.n * x.c / 256), y = Math.ceil(n / 65535); return [Math.ceil(n / y), y] }

  /** Give every tensor a buffer, sharing buffers whose lifetimes do not overlap. */
  plan(ins, outs) {
    const last = new Map(); this.ops.forEach((o, i) => { for (const t of o.ins) if ('n' in t) last.set(t, i) }); for (const t of outs) last.set(t, 1e9)
    const free = []
    this.ops.forEach((o, i) => {
      const size = o.out.n * o.out.c * (o.out.wide ? 4 : 2); let k = -1; free.forEach((b, j) => { if (b.size >= size && b.size < size * 1.6 + 4096 && (k < 0 || b.size < free[k].size)) k = j })
      o.out.buf = k >= 0 ? free.splice(k, 1)[0] : this.buffer(size)
      for (const t of new Set(o.ins)) if (last.get(t) === i && !ins.includes(t)) free.push(t.buf)
    })
    const steps = this.ops.map(o => { const p = this.pipe(o.code); return { p, g: this.bind(p, [...o.ins.map(t => 'n' in t ? t.buf : t), o.out.buf]), d: o.groups, cost: o.cost } })
    return { ins, outs, steps }
  }

  /** Run in short batches, so the page keeps its share of the GPU for drawing. */
  async run(plan, batch = 8e9) {
    let i = 0; const waiting = []
    while (i < plan.steps.length) {
      const e = this.dev.createCommandEncoder(), c = e.beginComputePass(); let sum = 0
      while (i < plan.steps.length && sum < batch) { const s = plan.steps[i++]; c.setPipeline(s.p); c.setBindGroup(0, s.g); c.dispatchWorkgroups(...s.d); sum += s.cost + 2e7 }
      c.end(); this.dev.queue.submit([e.finish()]); waiting.push(this.dev.queue.onSubmittedWorkDone()); if (waiting.length > 2) await waiting.shift()
    }
  }
  planFor(kind, H, W) { const k = [kind, H, W].join(); if (!this.plans.has(k)) this.plans.set(k, this[kind](H, W)); return this.plans.get(k) }

  /** rgb: bytes, H x W patches. Returns the features as a GPU buffer the caller keeps. */
  async encode(rgb, H, W) {
    const plan = this.planFor('encoder', H, W), w = W * PATCH, N = H * W, P = PATCH * PATCH, x = new Float16Array(N * 3 * P), mean = [.485, .456, .406], std = [.229, .224, .225]
    for (let c = 0; c < 3; c++) { const lut = Float32Array.from(range(256), v => (v / 255 - mean[c]) / std[c]); for (let i = 0; i < N; i++) { const y0 = (i / W | 0) * PATCH, x0 = i % W * PATCH; let k = (i * 3 + c) * P; for (let y = 0; y < PATCH; y++) for (let q = 0, s = ((y0 + y) * w + x0) * 3 + c; q < PATCH; q++, s += 3) x[k++] = lut[rgb[s]] } }
    this.dev.queue.writeBuffer(plan.ins[0].buf, 0, x); await this.run(plan)
    const n = N * this.dim * 2, out = this.buffer(n), e = this.dev.createCommandEncoder(); e.copyBufferToBuffer(plan.outs[0].buf, 0, out, 0, n); this.dev.queue.submit([e.finish()]); return out
  }

  /** Points and confidence of both views in the first camera's frame: two Float32Arrays, [x, y, z, confidence] per pixel. */
  async decode(a, b, H, W) {
    const plan = this.planFor('decoder', H, W), n = H * W * this.dim * 2, size = H * W * PATCH * PATCH * 16; let e = this.dev.createCommandEncoder()
    e.copyBufferToBuffer(a, 0, plan.ins[0].buf, 0, n); e.copyBufferToBuffer(b, 0, plan.ins[1].buf, 0, n); this.dev.queue.submit([e.finish()]); await this.run(plan)
    const back = this.buffer(size * 2, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST); e = this.dev.createCommandEncoder(); plan.outs.forEach((o, i) => e.copyBufferToBuffer(o.buf, 0, back, i * size, size)); this.dev.queue.submit([e.finish()])
    await back.mapAsync(GPUMapMode.READ); const all = new Float32Array(back.getMappedRange().slice(0)); back.destroy(); return [all.subarray(0, size / 4), all.subarray(size / 4)]
  }
}

const GELU = `fn gelu(x:vec4<f16>)->vec4<f16>{let a=abs(vec4f(x))*.70710678;let t=1./(1.+.3275911*a);let e=1.-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*exp(-a*a);return vec4<f16>(.5*vec4f(x)*(1.+sign(vec4f(x))*e));}`

/** Input widths of the layers whose size is not a multiple of the storage block. */
Net.prototype.width = { }
