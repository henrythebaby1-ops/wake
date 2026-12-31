"""Exact solids for Insomnia: a small shape language, and repair of STL and OBJ files. Millimetres, z up.

The language looks like Python but is never run as Python. Each line is parsed and only the few
things listed here are carried out, so text written by a model cannot touch the computer."""
import ast
import math
import operator
import struct

import manifold3d as m3
import numpy as np

M, C = m3.Manifold, m3.CrossSection
COLOURS = dict(white="#eceef0", grey="#9aa1a8", gray="#9aa1a8", black="#2a2d31", red="#d2483c", orange="#e8883a", yellow="#e9c343", green="#4f9d58", teal="#35958f", blue="#3b6fd6", purple="#7d5bc0", pink="#dd7fa6", brown="#8d6242", wood="#b98a57", silver="#c3c8cd", gold="#cfa646")
STEPS, TRIS = 4000, 400_000


class Trouble(ValueError):
    """Something to tell the person, with the line it is on."""


class Solid:
    def __init__(self, parts): self.parts = [(m, c) for m, c in parts if not m.is_empty()]
    def each(self, f): return Solid([(f(m), c) for m, c in self.parts])
    def one(self): return M() if not self.parts else self.parts[0][0] if len(self.parts) == 1 else M.batch_boolean([m for m, _ in self.parts], m3.OpType.Add)

    def __add__(self, o):                                       # the later part gives way, so colours stay clean and nothing overlaps
        if not self.parts or not o.parts: return Solid(self.parts + o.parts)
        mine = self.one(); return Solid(self.parts + [(m - mine, c) for m, c in o.parts])
    def __sub__(self, o): cut = o.one(); return self.each(lambda m: m - cut)
    def __and__(self, o): cut = o.one(); return self.each(lambda m: m ^ cut)

    def move(self, x=0, y=0, z=0): return self.each(lambda m: m.translate([x, y, z]))
    def turn(self, x=0, y=0, z=0): return self.each(lambda m: m.rotate([x, y, z]))
    def scale(self, x=1, y=None, z=None): return self.each(lambda m: m.scale([x, x if y is None else y, x if z is None else z]))
    def mirror(self, x=1, y=0, z=0): return self.each(lambda m: m.mirror([x, y, z]))
    def color(self, name="grey"):
        if name not in COLOURS: raise Trouble(f"unknown colour {name!r}")
        return Solid([(m, name) for m, _ in self.parts])
    colour = color


def _size(*v):
    for x in v:
        if not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 < x <= 10_000: raise Trouble("sizes must be numbers above 0 and at most 10000")
def _solid(m): return Solid([(m, None)])

def box(x, y, z, r=0):
    _size(x, y, z)
    if r <= 0: return _solid(M.cube([x, y, z], True))
    r = min(r, min(x, y) / 2 - 1e-3); return _solid(C.square([x - 2 * r, y - 2 * r], True).offset(r, m3.JoinType.Round).extrude(z).translate([0, 0, -z / 2]))
def cylinder(r, h, r2=None): _size(r, h); return _solid(M.cylinder(h, r, r if r2 is None else max(r2, 0), 96, True))
def cone(r, h, r2=0): return cylinder(r, h, r2)
def sphere(r): _size(r); return _solid(M.sphere(r, 72))
def tube(r, h, wall): _size(r, h, wall); return cylinder(r, h) - (cylinder(r - wall, h + 2) if wall < r else Solid([]))
def ring(r, thick): _size(r, thick); return _solid(C.circle(thick / 2, 40).translate([r, 0]).revolve(96))
def prism(sides, r, h):
    _size(r, h); n = int(sides)
    if not 3 <= n <= 64: raise Trouble("a prism has 3 to 64 sides")
    return _solid(C([[[r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)] for i in range(n)]]).extrude(h).translate([0, 0, -h / 2]))
def _outline(points):
    if not isinstance(points, list) or not 3 <= len(points) <= 400 or any(not isinstance(p, list) or len(p) != 2 for p in points): raise Trouble("an outline is a list of at least 3 [x, y] points")
    p = np.array([[float(a), float(b)] for a, b in points]); q = np.roll(p, -1, 0)
    if (p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum() < 0: p = p[::-1]                   # either way round is fine
    return C([p.tolist()])
def extrude(points, h): _size(h); return _solid(_outline(points).extrude(h).translate([0, 0, -h / 2]))
def lathe(points):
    if any(p[0] < 0 for p in points): raise Trouble("lathe points need x of 0 or more")
    return _solid(_outline(points).revolve(96))
def hull(*s): return _solid(M.batch_hull([x.one() for x in s]))
def union(*s):
    out = Solid([])
    for x in s: out = out + x
    return out

def around(s, n):
    """n copies of a shape, spread evenly around the z axis."""
    if not isinstance(s, Solid) or not 1 <= int(n) <= 200: raise Trouble("around needs a shape and a count up to 200")
    return union(*[s.turn(0, 0, 360 * i / int(n)) for i in range(int(n))])

SHAPES = dict(around=around, box=box, cylinder=cylinder, cone=cone, sphere=sphere, tube=tube, ring=ring, prism=prism, extrude=extrude, lathe=lathe, hull=hull, union=union)
SUMS = dict(sin=lambda d: math.sin(math.radians(d)), cos=lambda d: math.cos(math.radians(d)), sqrt=math.sqrt, min=min, max=max, abs=abs, round=round)
RADIANS = dict(sin=math.sin, cos=math.cos, tan=math.tan, sqrt=math.sqrt, radians=math.radians, degrees=math.degrees, atan2=math.atan2)      # for recipes that say math.cos(...)
ALIAS = dict(translate="move", rotate="turn", colour="color")
MOVES = {"move", "turn", "scale", "mirror", "color", "colour"}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.BitAnd: operator.and_}


def build(text, change=None):
    """Carry out a recipe. Returns the solid and its numbers, [(name, value)], which can be changed by name."""
    if len(text) > 20_000: raise Trouble("that recipe is too long")
    try: tree = ast.parse(text)
    except SyntaxError as e: raise Trouble(f"line {e.lineno}: this isn’t a complete step") from None
    names, knobs, left, change = {}, [], [STEPS], change or {}

    def value(n):
        left[0] -= 1
        if left[0] < 0: raise Trouble("too many steps")
        if isinstance(n, ast.Constant) and type(n.value) in (int, float, str): return n.value
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "math" and n.attr in ("pi", "tau"): return getattr(math, n.attr)
        if isinstance(n, ast.Name) and n.id == "pi" and "pi" not in names: return math.pi
        if isinstance(n, ast.Name):
            if n.id not in names: raise Trouble(f"{n.id} isn’t defined yet")
            return names[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -number(value(n.operand))
        if isinstance(n, (ast.List, ast.Tuple)): return [value(e) for e in n.elts]
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = value(n.left), value(n.right)
            if isinstance(a, Solid) != isinstance(b, Solid) or not isinstance(a, Solid) and (number(a), number(b)) is None: raise Trouble("a shape and a number can’t be combined")
            if isinstance(a, Solid) and type(n.op) not in (ast.Add, ast.Sub, ast.BitAnd): raise Trouble("shapes can be added, cut or crossed")
            return OPS[type(n.op)](a, b)
        if isinstance(n, ast.Call):
            if any(k.arg is None for k in n.keywords) or any(isinstance(a, ast.Starred) for a in n.args): raise Trouble("write each value out")
            a, k = [value(x) for x in n.args], {x.arg: value(x.value) for x in n.keywords}
            if isinstance(n.func, ast.Name) and n.func.id in SHAPES: return SHAPES[n.func.id](*a, **k)
            if isinstance(n.func, ast.Name) and n.func.id in SUMS: return SUMS[n.func.id](*[number(x) for x in a])
            if isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "math" and n.func.attr in RADIANS: return RADIANS[n.func.attr](*[number(x) for x in a])
            if isinstance(n.func, ast.Attribute) and ALIAS.get(n.func.attr, n.func.attr) in MOVES:
                on = value(n.func.value); n.func.attr = ALIAS.get(n.func.attr, n.func.attr)
                if not isinstance(on, Solid): raise Trouble(f"{n.func.attr} needs a shape")
                return getattr(on, n.func.attr)(*a, **k)
            raise Trouble(f"unknown step {ast.unparse(n.func)}")
        raise Trouble(f"{ast.unparse(n)[:40]} isn’t allowed here")

    def number(x):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or abs(x) > 1e9: raise Trouble("a number is needed here")
        return x

    def run(body, top):
        for s in body:
            try:
                if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                    k, v = s.targets[0].id, value(s.value)
                    if top and isinstance(s.value, ast.Constant) and type(v) in (int, float) and k not in names:
                        v = number(change.get(k, v)); knobs.append((k, v))
                    names[k] = v
                elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name) and type(s.op) in OPS:
                    names[s.target.id] = value(ast.BinOp(ast.Name(s.target.id), s.op, s.value))
                elif isinstance(s, ast.For) and isinstance(s.target, ast.Name) and isinstance(s.iter, ast.Call) and getattr(s.iter.func, "id", "") == "range" and not s.orelse:
                    r = range(*[int(number(value(a))) for a in s.iter.args])
                    if len(r) > 200: raise Trouble("a loop can repeat 200 times at most")
                    for i in r: names[s.target.id] = i; run(s.body, False)
                elif isinstance(s, ast.Import) and [a.name for a in s.names] == ["math"]: pass         # nothing is imported; math.cos and friends are built in
                else: raise Trouble("only shapes, numbers and for loops work here")
            except Trouble as e: raise e if str(e).startswith("line ") else Trouble(f"line {s.lineno}: {e}") from None
            except (TypeError, ZeroDivisionError, ValueError, OverflowError, IndexError, m3.ManifoldError) as e: raise Trouble(f"line {s.lineno}: {str(e)[:120]}") from None
    run(tree.body, True)
    out = names.get("result")
    if not isinstance(out, Solid): raise Trouble("the last step must be: result = ...")
    if not out.parts: raise Trouble("nothing is left of the shape")
    if sum(m.num_tri() for m, _ in out.parts) > TRIS: raise Trouble("that shape is too detailed")
    return out, knobs


# ---- files ----

def read(data, name):
    """Points and triangles of an STL or OBJ file."""
    kind = name.lower().rsplit(".", 1)[-1]
    if kind == "stl":
        n = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else -1
        if n > 0 and len(data) >= 84 + n * 50: v = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)["v"].reshape(-1, 3)
        else: v = np.array([l.split()[1:4] for l in data.decode("latin1").splitlines() if l.strip().startswith("vertex")], np.float32)
        if len(v) < 12 or len(v) % 3: raise Trouble("That STL file is empty or cut off.")
        return v.astype(np.float64), np.arange(len(v)).reshape(-1, 3)
    if kind == "obj":
        v, f = [], []
        for l in data.decode("utf8", "replace").splitlines():
            p = l.split()
            if not p: continue
            if p[0] == "v": v.append([float(x) for x in p[1:4]])
            elif p[0] == "f": q = [int(x.split("/")[0]) for x in p[1:]]; q = [i - 1 if i > 0 else len(v) + i for i in q]; f += [[q[0], q[i], q[i + 1]] for i in range(1, len(q) - 1)]
        if not f or max(map(max, f)) >= len(v) or min(map(min, f)) < 0: raise Trouble("That OBJ file has no surface in it, or is cut off.")
        return np.array(v, np.float64), np.array(f)
    raise Trouble("Choose an STL or OBJ file. Most CAD programs can save a STEP file as STL.")


def _edges(f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); return e, np.sort(e, 1)

def _weld(v, f, tol):
    k, back = np.unique(np.round((v - v.min(0)) / tol).astype(np.int64), axis=0, return_inverse=True); back = back.ravel()
    w = np.stack([np.bincount(back, v[:, i]) for i in range(3)], 1) / np.bincount(back)[:, None]; f = back[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; _, first = np.unique(np.sort(f, 1), axis=0, return_index=True); return w, f[np.sort(first)]

def faults(f):
    """Open edges, and edges where more than two triangles meet."""
    n = np.unique(_edges(f)[1], axis=0, return_counts=True)[1]; return int((n == 1).sum()), int((n > 2).sum())

def _face_alike(f):
    """Turn triangles over until neighbours agree. Returns how many were turned."""
    from collections import defaultdict, deque
    at = defaultdict(list)
    for i, t in enumerate(f):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])): at[(min(a, b), max(a, b))].append((i, a < b))
    near = [[] for _ in f]
    for s in at.values():
        if len(s) == 2: (i, a), (j, b) = s; near[i].append((j, a == b)); near[j].append((i, a == b))
    group, flip = np.full(len(f), -1), np.zeros(len(f), bool); g = 0
    for s in range(len(f)):
        if group[s] >= 0: continue
        group[s] = g; todo = deque([s])
        while todo:
            i = todo.popleft()
            for j, odd in near[i]:
                if group[j] < 0: group[j] = g; flip[j] = flip[i] ^ odd; todo.append(j)
        g += 1
    f = f.copy(); f[flip] = f[flip][:, ::-1]; return f, group, flip

def _loops(f):
    e, s = _edges(f); _, back, n = np.unique(s, axis=0, return_inverse=True, return_counts=True); nxt = {}
    for a, b in e[n[back.ravel()] == 1]: nxt.setdefault(b, []).append(a)       # against the surface's own direction
    out = []
    while nxt:
        a = start = next(iter(nxt)); loop = [a]
        while a in nxt:
            b = nxt[a].pop(); 
            if not nxt[a]: del nxt[a]
            if b == start: out.append(loop); break
            if b in loop: k = loop.index(b); out.append(loop[k:]); loop = loop[:k]
            loop.append(b); a = b
    return [l for l in out if len(l) > 2]

def _patch(v, loop):
    p = v[loop]; c = p.mean(0); n = np.linalg.svd(p - c)[2]; q = (p - c) @ n[:2].T
    area = (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum()
    if area < 0: q[:, 1] *= -1
    t = np.asarray(m3.triangulate([q]), int); return np.array(loop)[t] if len(t) == len(loop) - 2 else None


def _try(w, g):
    try: s = M(m3.Mesh(np.ascontiguousarray(w, np.float32), np.ascontiguousarray(g, np.uint32)))
    except m3.ManifoldError: return None
    return s if s.status() == m3.Error.NoError and not s.is_empty() and s.volume() > 0 else None


def better(v, f):
    """Close, straighten out and tidy a surface so that it is a real solid. Returns the solid, or None, and what was done."""
    size = float(np.ptp(v, 0).max()); start = len(f); said = []
    if not size > 0 or not np.isfinite(v).all(): raise Trouble("That file has no size.")
    a = _weld(v, f, size * 1e-7)[1]; holes0, forks0 = faults(a)
    for tol in (1e-6, 1e-5, 1e-4, 5e-4):                        # widen the join only while it closes something
        w, g = _weld(v, f, size * tol)
        if faults(g) == (0, 0): break
        if tol == 1e-6: best = (sum(faults(g)), w, g)
        elif sum(faults(g)) < best[0]: best = (sum(faults(g)), w, g)
    else: w, g = best[1:]
    flip, inside, solid = np.zeros(1, bool), 0, _try(w, g)       # already sound? then leave it alone
    if solid is None:
        e, back, n = np.unique(_edges(g)[1], axis=0, return_inverse=True, return_counts=True)
        fork = (n[back.ravel()] > 2).reshape(3, -1).any(0)
        if fork.any() and fork.mean() < .05: g = g[~fork]           # take out the tangle and close it as a hole
        g, group, flip = _face_alike(g); loops = _loops(g); shut = 0
        for l in loops:
            t = _patch(w, l)
            if t is not None: g = np.concatenate([g, t]); shut += 1
        g, group, flip2 = _face_alike(g); inside = 0
        for k in range(group.max() + 1):
            s = group == k; t = w[g[s]]; vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()
            if vol < 0: g[s] = g[s][:, ::-1]; inside += 1
        solid = _try(w, g)
    holes1, forks1 = faults(g)
    if len(_weld(v, f, size * 1e-7)[1]) < start: said.append(f"Removed {start - len(a)} doubled or empty triangles")
    if holes0: said.append(f"Closed {holes0 - holes1} of {holes0} open edges")
    if forks0 > forks1: said.append(f"Untangled {max(forks0 - forks1, 0)} of {forks0} edges shared by too many triangles")
    if flip.any() or inside: said.append(f"Turned {int(flip.sum())} triangles the right way out" if flip.any() else "Turned the surface the right way out")
    if solid is not None:
        parts = solid.decompose(); big = max(p.volume() for p in parts); keep = [p for p in parts if p.volume() > big * 1e-5]
        if len(keep) < len(parts): said.append(f"Removed {len(parts) - len(keep)} loose crumbs")
        solid = M.batch_boolean(keep, m3.OpType.Add) if len(keep) > 1 else keep[0]
        if len(keep) > 1 and len(solid.decompose()) < len(keep): said.append("Joined pieces that ran into each other")
        n = solid.num_tri(); solid = solid.simplify(size * 2e-5)
        if solid.num_tri() < n * .97: said.append(f"Dropped {n - solid.num_tri()} triangles that added no detail")
    return solid, dict(said=said or ["It was already a clean solid"], before=dict(triangles=start, open=holes0, forks=forks0), after=dict(triangles=solid.num_tri() if solid is not None else len(g), open=holes1, forks=forks1), solid=solid is not None), (w, g)


def pack(parts):
    """What the viewer draws: triangles split at sharp edges, with a colour."""
    out = []
    for m, c in parts:
        q = m.to_mesh(); p = np.asarray(q.vert_properties, np.float32)[:, :3]; out.append((p[np.asarray(q.tri_verts)], COLOURS.get(c, "#b9c0c8")))
    return out

def stl(solid):
    q = solid.to_mesh(); t = np.asarray(q.vert_properties, np.float32)[:, :3][np.asarray(q.tri_verts)]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    d = np.zeros(len(t), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])); d["n"], d["v"] = n, t; return b"Wake model, mm".ljust(80, b"\0") + struct.pack("<I", len(t)) + d.tobytes()
