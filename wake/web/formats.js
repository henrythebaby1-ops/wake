// Writes one model (points, colours, squares) in every common 3D file type. Nothing here needs a browser.
// m: { pos (3 per point, y up), tint (0-255, 3 per point), quads }. centre: middle of the model, unit: length of a metre.
const te = new TextEncoder(), lin = c => (c /= 255) <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4, u8 = b => b instanceof Uint8Array ? b : typeof b === 'string' ? te.encode(b) : new Uint8Array(b)
let table = null
function crc(b) { table ||= Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ n >>> 1 : n >>> 1; return n }); let c = ~0; for (const x of b) c = table[(c ^ x) & 255] ^ c >>> 8; return ~c >>> 0 }
function join(list) { const all = list.map(u8), out = new Uint8Array(all.reduce((s, b) => s + b.length, 0)); let o = 0; for (const b of all) { out.set(b, o); o += b.length } return out }
function num(n, size, big) { const b = new Uint8Array(size); for (let i = 0; i < size; i++) b[big ? size - 1 - i : i] = n >>> i * 8 & 255; return b }

/** A zip without compression. align: start every file on a multiple of this, which USDZ demands. */
export function zip(files, align = 1) {
  const out = [], list = []; let at = 0
  for (const [name, data] of files) {
    const n = te.encode(name), d = u8(data), c = crc(d); let pad = align > 1 ? (align - (at + 30 + n.length) % align) % align : 0; if (pad && pad < 4) pad += align
    const extra = pad ? join([num(0x1986, 2), num(pad - 4, 2), new Uint8Array(pad - 4)]) : new Uint8Array(0), head = [num(20, 2), num(0, 2), num(0, 2), num(0, 2), num(33, 2), num(c, 4), num(d.length, 4), num(d.length, 4), num(n.length, 2)]
    const local = join([num(0x04034b50, 4), ...head, num(extra.length, 2), n, extra]); list.push(join([num(0x02014b50, 4), num(20, 2), ...head, num(0, 2), num(0, 2), num(0, 2), num(0, 2), num(0, 4), num(at, 4), n])); out.push(local, d); at += local.length + d.length
  }
  const dir = join(list); return join([...out, dir, num(0x06054b50, 4), num(0, 4), num(files.length, 2), num(files.length, 2), num(dir.length, 4), num(at, 4), num(0, 2)])
}

export function png(rgb, w, h) {
  const raw = new Uint8Array(h * (w * 3 + 1)); for (let y = 0; y < h; y++) raw.set(rgb.subarray(y * w * 3, (y + 1) * w * 3), y * (w * 3 + 1) + 1)
  const parts = [Uint8Array.of(0x78, 1)]; for (let i = 0; i < raw.length; i += 65535) { const d = raw.subarray(i, i + 65535); parts.push(num(+(i + 65535 >= raw.length), 1), num(d.length, 2), num(~d.length & 65535, 2), d) }
  let a = 1, b = 0; for (const x of raw) { a = (a + x) % 65521; b = (b + a) % 65521 } parts.push(num((b << 16 | a) >>> 0, 4, true))
  const chunk = (t, d) => { const k = join([t, d]); return join([num(d.length, 4, true), k, num(crc(k), 4, true)]) }
  return join([Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10), chunk('IHDR', join([num(w, 4, true), num(h, 4, true), Uint8Array.of(8, 2, 0, 0, 0)])), chunk('IDAT', join(parts)), chunk('IEND', new Uint8Array(0))])
}

/** Metres, y up, standing on zero. */
function ready(m, unit, centre) {
  let y0 = 1e9; for (let i = 1; i < m.pos.length; i += 3) y0 = Math.min(y0, m.pos[i]); const n = m.pos.length / 3, P = new Float32Array(n * 3), N = new Float32Array(n * 3)
  for (let i = 0; i < n; i++) { P[i * 3] = (m.pos[i * 3] - centre[0]) / unit; P[i * 3 + 1] = (m.pos[i * 3 + 1] - y0) / unit; P[i * 3 + 2] = (m.pos[i * 3 + 2] - centre[2]) / unit }
  const T = []; for (const [a, b, c, d] of m.quads) T.push([a, b, c], [a, c, d])
  for (const [a, b, c] of T) { const e = k => P[b * 3 + k] - P[a * 3 + k], f = k => P[c * 3 + k] - P[a * 3 + k], x = [e(1) * f(2) - e(2) * f(1), e(2) * f(0) - e(0) * f(2), e(0) * f(1) - e(1) * f(0)]; for (const v of [a, b, c]) for (let k = 0; k < 3; k++) N[v * 3 + k] += x[k] }
  for (let i = 0; i < n; i++) { const l = Math.hypot(N[i * 3], N[i * 3 + 1], N[i * 3 + 2]); if (l) for (let k = 0; k < 3; k++) N[i * 3 + k] /= l; else N[i * 3 + 1] = 1 }
  return { n, P, N, T, Q: m.quads, C: Uint8Array.from(m.tint, v => Math.max(0, Math.min(255, Math.round(v)))) }
}
const f = v => +v.toFixed(5) + '', rows = (n, g, sep = '\n') => Array.from({ length: n }, (_, i) => g(i)).join(sep)
const p3 = (g, i, k = 1) => [f(g.P[i * 3] * k), f(g.P[i * 3 + 1] * k), f(g.P[i * 3 + 2] * k)], up = (g, i, k) => [f(g.P[i * 3] * k), f(-g.P[i * 3 + 2] * k), f(g.P[i * 3 + 1] * k)], c3 = (g, i) => [0, 1, 2].map(k => (g.C[i * 3 + k] / 255).toFixed(3))

function gltf(g) {
  const col = new Uint8Array(g.n * 4), idx = new Uint32Array(g.T.flat()), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]
  for (let i = 0; i < g.n; i++) { for (let k = 0; k < 3; k++) { col[i * 4 + k] = Math.round(lin(g.C[i * 3 + k]) * 255); lo[k] = Math.min(lo[k], g.P[i * 3 + k]); hi[k] = Math.max(hi[k], g.P[i * 3 + k]) } col[i * 4 + 3] = 255 }
  const parts = [g.P, g.N, col, idx].map(a => new Uint8Array(a.buffer)); let at = 0; const views = parts.map((b, i) => { const v = { buffer: 0, byteOffset: at, byteLength: b.length, target: i === 3 ? 34963 : 34962 }; at += b.length; return v })
  return { bin: join(parts), doc: { asset: { version: '2.0', generator: 'Wake' }, scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, name: 'Model' }], materials: [{ pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: .9 }, doubleSided: true }], meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 }, indices: 3, material: 0 }] }], bufferViews: views, buffers: [{ byteLength: at }],
    accessors: [{ bufferView: 0, componentType: 5126, count: g.n, type: 'VEC3', min: lo, max: hi }, { bufferView: 1, componentType: 5126, count: g.n, type: 'VEC3' }, { bufferView: 2, componentType: 5121, normalized: true, count: g.n, type: 'VEC4' }, { bufferView: 3, componentType: 5125, count: idx.length, type: 'SCALAR' }] } }
}
function glb(g) {
  const { bin, doc } = gltf(g); let j = te.encode(JSON.stringify(doc)); j = join([j, new Uint8Array((4 - j.length % 4) % 4).fill(32)]); const b = join([bin, new Uint8Array((4 - bin.length % 4) % 4)])
  return join([num(0x46546c67, 4), num(2, 4), num(28 + j.length + b.length, 4), num(j.length, 4), 'JSON', j, num(b.length, 4), Uint8Array.of(66, 73, 78, 0), b])
}
function gltfText(g) { const { bin, doc } = gltf(g); let s = ''; for (let i = 0; i < bin.length; i += 8190) s += btoa(String.fromCharCode(...bin.subarray(i, i + 8190))); doc.buffers[0].uri = 'data:application/octet-stream;base64,' + s; return JSON.stringify(doc) }
function ply(g) {
  const b = new DataView(new ArrayBuffer(g.n * 27 + g.Q.length * 17)); let o = 0
  for (let i = 0; i < g.n; i++) { for (const a of [g.P, g.N]) for (let k = 0; k < 3; k++) { b.setFloat32(o, a[i * 3 + k], true); o += 4 } for (let k = 0; k < 3; k++) b.setUint8(o++, g.C[i * 3 + k]) }
  for (const q of g.Q) { b.setUint8(o++, 4); for (const v of q) { b.setInt32(o, v, true); o += 4 } }
  return join([`ply\nformat binary_little_endian 1.0\ncomment Wake model, metres (estimated)\nelement vertex ${g.n}\n${['x', 'y', 'z', 'nx', 'ny', 'nz'].map(a => `property float ${a}\n`).join('')}${['red', 'green', 'blue'].map(a => `property uchar ${a}\n`).join('')}element face ${g.Q.length}\nproperty list uchar int vertex_indices\nend_header\n`, b.buffer])
}
function stl(g) {                                                         // millimetres, z up, as 3D printers expect
  const d = new DataView(new ArrayBuffer(84 + g.T.length * 50)), v = i => [g.P[i * 3] * 1000, -g.P[i * 3 + 2] * 1000, g.P[i * 3 + 1] * 1000]; d.setUint32(80, g.T.length, true); let o = 84
  for (const t of g.T) { const [a, b, c] = t.map(v), e = b.map((x, k) => x - a[k]), h = c.map((x, k) => x - a[k]), n = [e[1] * h[2] - e[2] * h[1], e[2] * h[0] - e[0] * h[2], e[0] * h[1] - e[1] * h[0]], l = Math.hypot(...n) || 1; for (const x of [...n.map(x => x / l), ...a, ...b, ...c]) { d.setFloat32(o, x, true); o += 4 } o += 2 } return d.buffer
}
const obj = g => `# Wake model, metres (estimated)\no model\n${rows(g.n, i => `v ${p3(g, i).join(' ')} ${c3(g, i).join(' ')}`)}\n${g.Q.map(q => 'f ' + q.map(i => i + 1).join(' ')).join('\n')}\n`
const off = g => `COFF\n${g.n} ${g.Q.length} 0\n${rows(g.n, i => `${p3(g, i).join(' ')} ${g.C[i * 3]} ${g.C[i * 3 + 1]} ${g.C[i * 3 + 2]} 255`)}\n${g.Q.map(q => '4 ' + q.join(' ')).join('\n')}\n`
function threeMF(g) {
  const hex = i => '#' + [0, 1, 2].map(k => g.C[i * 3 + k].toString(16).padStart(2, '0')).join('').toUpperCase()
  return zip([['[Content_Types].xml', '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'],
    ['_rels/.rels', '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'],
    ['3D/3dmodel.model', `<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">\n<resources>\n<m:colorgroup id="1">\n${rows(g.n, i => `<m:color color="${hex(i)}"/>`)}\n</m:colorgroup>\n<object id="2" type="model" pid="1" pindex="0"><mesh><vertices>\n${rows(g.n, i => { const [x, y, z] = up(g, i, 1000); return `<vertex x="${x}" y="${y}" z="${z}"/>` })}\n</vertices><triangles>\n${g.T.map(([a, b, c]) => `<triangle v1="${a}" v2="${b}" v3="${c}" pid="1" p1="${a}" p2="${b}" p3="${c}"/>`).join('\n')}\n</triangles></mesh></object>\n</resources>\n<build><item objectid="2"/></build>\n</model>`]])
}
/** Each square gets its own small tile of a picture, blended from its corner colours. */
function tiles(g) {
  const n = Math.ceil(Math.sqrt(g.Q.length)), k = 4, w = n * k, im = new Uint8Array(w * w * 3), uv = []
  g.Q.forEach((q, j) => {
    const x = j % n * k, y = Math.floor(j / n) * k
    for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) { const s = a / (k - 1), t = b / (k - 1); for (let c = 0; c < 3; c++) im[((y + b) * w + x + a) * 3 + c] = (1 - t) * ((1 - s) * g.C[q[0] * 3 + c] + s * g.C[q[1] * 3 + c]) + t * ((1 - s) * g.C[q[3] * 3 + c] + s * g.C[q[2] * 3 + c]) }
    for (const [a, b] of [[0, 0], [1, 0], [1, 1], [0, 1]]) uv.push([(x + .5 + a * (k - 1)) / w, 1 - (y + .5 + b * (k - 1)) / w])
  })
  return { uv, image: png(im, w, w) }
}
function usdz(g) {
  const { uv, image } = tiles(g), v = a => `(${a.join(', ')})`
  const usd = `#usda 1.0
(
    defaultPrim = "Model"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "Model" (
    kind = "component"
)
{
    def Mesh "Shape" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        uniform bool doubleSided = 1
        int[] faceVertexCounts = [${g.Q.map(() => 4).join(', ')}]
        int[] faceVertexIndices = [${g.Q.flat().join(', ')}]
        rel material:binding = </Model/Look>
        normal3f[] normals = [${rows(g.n, i => v([0, 1, 2].map(k => f(g.N[i * 3 + k]))), ', ')}] (
            interpolation = "vertex"
        )
        point3f[] points = [${rows(g.n, i => v(p3(g, i)), ', ')}]
        texCoord2f[] primvars:st = [${uv.map(t => v(t.map(f))).join(', ')}] (
            interpolation = "faceVarying"
        )
        uniform token subdivisionScheme = "none"
    }

    def Material "Look"
    {
        token outputs:surface.connect = </Model/Look/Surface.outputs:surface>

        def Shader "Surface"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Model/Look/Picture.outputs:rgb>
            float inputs:metallic = 0
            float inputs:roughness = 0.9
            token outputs:surface
        }

        def Shader "Reader"
        {
            uniform token info:id = "UsdPrimvarReader_float2"
            string inputs:varname = "st"
            float2 outputs:result
        }

        def Shader "Picture"
        {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @colours.png@
            token inputs:sourceColorSpace = "sRGB"
            float2 inputs:st.connect = </Model/Look/Reader.outputs:result>
            token inputs:wrapS = "clamp"
            token inputs:wrapT = "clamp"
            float3 outputs:rgb
        }
    }
}
`
  return zip([['model.usda', usd], ['colours.png', image]], 64)
}
function dae(g) {
  const src = (id, a, names) => `<source id="${id}"><float_array id="${id}-a" count="${g.n * 3}">${a}</float_array><technique_common><accessor source="#${id}-a" count="${g.n}" stride="3">${names.map(n => `<param name="${n}" type="float"/>`).join('')}</accessor></technique_common></source>`
  return `<?xml version="1.0" encoding="utf-8"?>\n<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1"><asset><created>2026-01-01T00:00:00Z</created><modified>2026-01-01T00:00:00Z</modified><unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>
<library_effects><effect id="fx"><profile_COMMON><technique sid="common"><lambert><diffuse><color>1 1 1 1</color></diffuse></lambert></technique></profile_COMMON></effect></library_effects><library_materials><material id="mat"><instance_effect url="#fx"/></material></library_materials>
<library_geometries><geometry id="shape" name="Model"><mesh>${src('pos', rows(g.n, i => p3(g, i).join(' '), ' '), ['X', 'Y', 'Z'])}${src('nor', Array.from(g.N, f).join(' '), ['X', 'Y', 'Z'])}${src('col', rows(g.n, i => c3(g, i).join(' '), ' '), ['R', 'G', 'B'])}<vertices id="ver"><input semantic="POSITION" source="#pos"/></vertices>
<triangles count="${g.T.length}" material="m"><input semantic="VERTEX" source="#ver" offset="0"/><input semantic="NORMAL" source="#nor" offset="0"/><input semantic="COLOR" source="#col" offset="0" set="0"/><p>${g.T.flat().join(' ')}</p></triangles></mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="scene"><node id="model"><instance_geometry url="#shape"><bind_material><technique_common><instance_material symbol="m" target="#mat"/></technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#scene"/></scene></COLLADA>`
}
const x3d = g => `<?xml version="1.0" encoding="UTF-8"?>\n<X3D profile="Interchange" version="3.3"><Scene><Shape><Appearance><Material/></Appearance><IndexedFaceSet solid="false" creaseAngle="1" colorPerVertex="true" coordIndex="${g.Q.map(q => q.join(' ') + ' -1').join(' ')}"><Coordinate point="${rows(g.n, i => p3(g, i).join(' '), ', ')}"/><Color color="${rows(g.n, i => c3(g, i).join(' '), ', ')}"/></IndexedFaceSet></Shape></Scene></X3D>\n`
const wrl = g => `#VRML V2.0 utf8\nShape { appearance Appearance { material Material { } } geometry IndexedFaceSet { solid FALSE creaseAngle 1 colorPerVertex TRUE\ncoord Coordinate { point [ ${rows(g.n, i => p3(g, i).join(' '), ', ')} ] }\ncolor Color { color [ ${rows(g.n, i => c3(g, i).join(' '), ', ')} ] }\ncoordIndex [ ${g.Q.map(q => q.join(', ') + ', -1').join(', ')} ] } }\n`
const amf = g => `<?xml version="1.0" encoding="utf-8"?>\n<amf unit="millimeter" version="1.1"><object id="0"><mesh><vertices>${rows(g.n, i => { const [x, y, z] = up(g, i, 1000), [r, s, b] = c3(g, i); return `<vertex><coordinates><x>${x}</x><y>${y}</y><z>${z}</z></coordinates><color><r>${r}</r><g>${s}</g><b>${b}</b></color></vertex>` }, '')}</vertices><volume>${g.T.map(([a, b, c]) => `<triangle><v1>${a}</v1><v2>${b}</v2><v3>${c}</v3></triangle>`).join('')}</volume></mesh></object></amf>\n`
const dxf = g => `0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n${g.Q.map(q => '0\n3DFACE\n8\nModel\n' + q.map((i, k) => up(g, i, 1000).map((v, a) => `${10 * (a + 1) + k}\n${v}`).join('\n')).join('\n')).join('\n')}\n0\nENDSEC\n0\nEOF\n`
/** CAD exchange. A closed solid made of flat triangles: it opens in CAD programs, but its curves are facets. */
function step(g) {
  const L = [], add = s => { L.push(`#${L.length + 1}=${s};`); return '#' + L.length }, r = v => { const s = f(v); return /[.e]/.test(s) ? s : s + '.' }, pt = a => add(`CARTESIAN_POINT('',(${a.map(r).join()}))`), dir = a => add(`DIRECTION('',(${a.map(r).join()}))`)
  const app = add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')"); add(`APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,${app})`)
  const prod = add(`PRODUCT('Model','Model','',(${add(`PRODUCT_CONTEXT('',${app},'mechanical')`)}))`), form = add(`PRODUCT_DEFINITION_FORMATION('','',${prod})`), def = add(`PRODUCT_DEFINITION('design','',${form},${add(`PRODUCT_DEFINITION_CONTEXT('part definition',${app},'design')`)})`), shape = add(`PRODUCT_DEFINITION_SHAPE('','',${def})`)
  const mm = add('(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))'), rad = add('(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))'), sr = add('(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())'), un = add(`UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.01),${mm},'distance_accuracy_value','')`)
  const ctx = add(`(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((${un})) GLOBAL_UNIT_ASSIGNED_CONTEXT((${mm},${rad},${sr})) REPRESENTATION_CONTEXT('',''))`)
  const V = Array.from({ length: g.n }, (_, i) => [g.P[i * 3] * 1000, -g.P[i * 3 + 2] * 1000, g.P[i * 3 + 1] * 1000]), P = V.map(pt), X = P.map(p => add(`VERTEX_POINT('',${p})`)), E = new Map(), unit = a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l) }, sub = (a, b) => a.map((v, k) => v - b[k])
  const edge = (a, b) => { const i = Math.min(a, b), j = Math.max(a, b), k = i * g.n + j; if (!E.has(k)) E.set(k, add(`EDGE_CURVE('',${X[i]},${X[j]},${add(`LINE('',${P[i]},${add(`VECTOR('',${dir(unit(sub(V[j], V[i])))},1.)`)})`)},.T.)`)); return add(`ORIENTED_EDGE('',*,*,${E.get(k)},${a < b ? '.T.' : '.F.'})`) }
  const faces = []
  for (const [a, b, c] of g.T) { const e = sub(V[b], V[a]), h = sub(V[c], V[a]), n = [e[1] * h[2] - e[2] * h[1], e[2] * h[0] - e[0] * h[2], e[0] * h[1] - e[1] * h[0]]; if (Math.hypot(...n) < 1e-6) continue; const loop = add(`EDGE_LOOP('',(${[edge(a, b), edge(b, c), edge(c, a)].join()}))`); faces.push(add(`ADVANCED_FACE('',(${add(`FACE_OUTER_BOUND('',${loop},.T.)`)}),${add(`PLANE('',${add(`AXIS2_PLACEMENT_3D('',${P[a]},${dir(unit(n))},${dir(unit(e))})`)})`)},.T.)`)) }
  const solid = add(`MANIFOLD_SOLID_BREP('Model',${add(`CLOSED_SHELL('',(${faces.join()}))`)})`), axes = add(`AXIS2_PLACEMENT_3D('',${pt([0, 0, 0])},${dir([0, 0, 1])},${dir([1, 0, 0])})`); add(`SHAPE_DEFINITION_REPRESENTATION(${shape},${add(`ADVANCED_BREP_SHAPE_REPRESENTATION('',(${axes},${solid}),${ctx})`)})`)
  return `ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Wake scan, flat facets'),'2;1');\nFILE_NAME('model.step','2026-01-01T00:00:00',(''),(''),'Wake','Wake','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n${L.join('\n')}\nENDSEC;\nEND-ISO-10303-21;\n`
}

export const FORMATS = {
  glb: ['GLB', 'Most apps, Blender, web', glb], usdz: ['USDZ', 'iPhone and iPad, AR', usdz], stl: ['STL', '3D printing, no colour', stl], '3mf': ['3MF', '3D printing, with colour', threeMF], obj: ['OBJ', 'Any 3D editor', obj], ply: ['PLY', 'MeshLab, CloudCompare', ply],
  step: ['STEP', 'CAD, as flat facets', step], gltf: ['glTF', 'Web, as text', gltfText], dae: ['DAE', 'Collada: SketchUp, Unity', dae], dxf: ['DXF', 'AutoCAD, no colour', dxf], x3d: ['X3D', 'Web and science tools', x3d], wrl: ['WRL', 'VRML, older tools', wrl], amf: ['AMF', '3D printing, older', amf], off: ['OFF', 'Geometry tools', off]
}
export const write = (key, m, unit, centre) => new Blob([FORMATS[key][2](ready(m, unit, centre))])
