"""Designs that are known to work. Insomnia shows the text model the closest ones, and it changes them to fit the request."""
import re

DESIGNS = [
("a phone stand with a slot for the cable", "phone tablet holder dock stand charger cable desk ipad", """
width = 80
lean = 20
back_height = 110
thick = 6
gap = 14
lip = 16
foot = 90
cable = 14
base = box(width, foot, thick, r=6).move(0, foot / 2 - gap - thick, thick / 2)
back = box(width, thick, back_height).move(0, thick / 2, back_height / 2).turn(-lean, 0, 0).move(0, 0, thick / 2)
front = box(width, thick, lip + 1).move(0, -gap - thick / 2, thick + lip / 2 - 0.5)
slot = box(cable, gap * 3, thick * 3 + lip).move(0, -gap, lip / 2)
result = (base + back + front - slot).color("grey")
"""),
("a pen cup with six sides", "pen pencil cup pot holder hexagon sides brush container desk tidy bin", """
sides = 6
radius = 42
height = 100
wall = 3
floor = 4
outside = prism(sides, radius, height).move(0, 0, height / 2)
inside = prism(sides, radius - wall, height).move(0, 0, height / 2 + floor)
result = (outside - inside).color("teal")
"""),
("a mug", "mug cup coffee tea handle drink beer glass jug", """
radius = 40
height = 95
wall = 4
handle = 24
body = cylinder(radius, height).move(0, 0, height / 2)
inside = cylinder(radius - wall, height).move(0, 0, height / 2 + wall)
grip = ring(handle, 9).turn(90, 0, 0).move(radius + 6, 0, height / 2) - cylinder(radius - 1, height * 2)
result = (body - inside + grip).color("blue")
"""),
("a wall hook with two screw holes", "wall hook coat hanger towel key bag peg", """
width = 36
height = 90
thick = 6
reach = 40
arm = 14
tip = 26
screw = 5
plate = box(width, height, thick, r=8).turn(90, 0, 0).move(0, 0, height / 2)
bar = box(arm, reach, arm).move(0, -reach / 2, height * 0.3)
end = hull(box(arm, arm, arm).move(0, -reach, height * 0.3), box(arm, arm / 2, 4).move(0, -reach - 6, height * 0.3 + tip))
result = plate + bar + end
for i in range(2):
    result -= cylinder(screw / 2, thick * 3).turn(90, 0, 0).move(0, 0, height * (0.55 + 0.32 * i))
result = result.color("black")
"""),
("a simple chair", "chair seat stool armchair bench backrest furniture sit", """
seat_width = 420
seat_depth = 420
seat_height = 450
back_height = 430
leg = 40
thick = 25
seat = box(seat_width, seat_depth, thick, r=15).move(0, 0, seat_height - thick / 2).color("wood")
result = seat
for i in range(4):
    x = (i % 2 - 0.5) * (seat_width - leg - 20)
    y = (i // 2 - 0.5) * (seat_depth - leg - 20)
    result += box(leg, leg, seat_height - thick + 1).move(x, y, (seat_height - thick + 1) / 2).color("wood")
for i in range(2):
    x = (i - 0.5) * (seat_width - leg - 20)
    result += box(leg, leg, back_height + 1).move(x, seat_depth / 2 - leg / 2 - 10, seat_height + back_height / 2 - 0.5).color("wood")
for i in range(3):
    z = seat_height + back_height * (0.35 + 0.27 * i)
    result += box(seat_width - leg, thick * 0.7, 60).move(0, seat_depth / 2 - leg / 2 - 10, z).color("wood")
"""),
("a table with four legs", "table desk coffee dining bench furniture legs", """
length = 1200
depth = 700
height = 740
top = 30
leg = 60
result = box(length, depth, top, r=20).move(0, 0, height - top / 2).color("wood")
for i in range(4):
    x = (i % 2 - 0.5) * (length - leg - 60)
    y = (i // 2 - 0.5) * (depth - leg - 60)
    result += box(leg, leg, height - top + 1).move(x, y, (height - top + 1) / 2).color("black")
"""),
("a birdhouse with a round door and a sloped roof", "birdhouse house bird nest roof hut dog kennel door", """
width = 130
depth = 130
wall_height = 150
roof_height = 60
overhang = 20
wall = 8
door = 34
outline = [[-width / 2, 0], [width / 2, 0], [width / 2, wall_height], [0, wall_height + roof_height], [-width / 2, wall_height]]
body = extrude(outline, depth).turn(90, 0, 0).color("wood")
room = box(width - 2 * wall, depth - 2 * wall, wall_height - wall).move(0, 0, wall_height / 2)
entry = cylinder(door / 2, wall * 4).turn(90, 0, 0).move(0, -depth / 2, wall_height * 0.62)
perch = cylinder(4, 40).turn(90, 0, 0).move(0, -depth / 2 - 15, wall_height * 0.4).color("brown")
top = [[-width / 2 - overhang, wall_height - overhang * 2 * roof_height / width], [0, wall_height + roof_height], [width / 2 + overhang, wall_height - overhang * 2 * roof_height / width], [width / 2 + overhang, wall_height - overhang * 2 * roof_height / width + 12], [0, wall_height + roof_height + 12], [-width / 2 - overhang, wall_height - overhang * 2 * roof_height / width + 12]]
roof = extrude(top, depth + 2 * overhang).turn(90, 0, 0).color("red")
result = body - room - entry + roof + perch
"""),
("a house with a chimney", "house home cottage building barn shed villa cabin roof windows farm", """
width = 120
depth = 90
wall_height = 60
roof_height = 45
overhang = 8
door = 20
window = 18
chimney = 14
body = extrude([[-width / 2, 0], [width / 2, 0], [width / 2, wall_height], [0, wall_height + roof_height], [-width / 2, wall_height]], depth).turn(90, 0, 0).color("white")
drop = overhang * 2 * roof_height / width
roof = extrude([[-width / 2 - overhang, wall_height - drop], [0, wall_height + roof_height], [width / 2 + overhang, wall_height - drop], [width / 2 + overhang, wall_height - drop + 6], [0, wall_height + roof_height + 6], [-width / 2 - overhang, wall_height - drop + 6]], depth + 2 * overhang).turn(90, 0, 0).color("red")
result = body + roof
result += box(chimney, chimney, roof_height).move(width * 0.25, depth * 0.15, wall_height + roof_height * 0.75).color("brown")
result += box(door, 4, 38).move(0, -depth / 2, 19).color("brown")
for i in range(2):
    result += box(window, 4, window).move((i - 0.5) * width * 0.62, -depth / 2, wall_height * 0.55).color("blue")
"""),
("a gear with 12 teeth and a hole", "gear cog wheel teeth sprocket pinion machine", """
teeth = 12
radius = 40
tooth = 9
thick = 12
hole = 10
base_width = 2 * 3.1416 * radius / teeth * 0.55
one = hull(box(2, base_width, thick).move(radius - 2, 0, 0), box(1, base_width * 0.5, thick).move(radius + tooth, 0, 0))
result = cylinder(radius, thick) + around(one, teeth)
result = (result - cylinder(hole / 2, thick * 2)).move(0, 0, thick / 2).color("silver")
"""),
("an L bracket with two screw holes in each side", "bracket corner angle support mount shelf screw holes brace fix", """
width = 60
arm = 50
thick = 5
hole = 5
base = box(width, arm, thick).move(0, arm / 2, thick / 2)
back = box(width, thick, arm).move(0, thick / 2, arm / 2)
rib = extrude([[0, 0], [arm * 0.6, 0], [0, arm * 0.6]], thick).turn(90, 0, 90).move(0, thick - 1, thick - 1)
result = base + back + rib
for i in range(2):
    x = (i - 0.5) * width * 0.6
    result -= cylinder(hole / 2, thick * 3).move(x, arm * 0.7, thick / 2)
    result -= cylinder(hole / 2, thick * 3).turn(90, 0, 0).move(x, thick / 2, arm * 0.7)
result = result.color("silver")
"""),
("a box with a lid beside it", "box lid case container storage tray drawer chest enclosure", """
length = 120
depth = 80
height = 50
wall = 3
round = 8
lid = 10
play = 0.3
gap = 15
tub = box(length, depth, height, r=round).move(0, 0, height / 2) - box(length - 2 * wall, depth - 2 * wall, height, r=round - wall).move(0, 0, height / 2 + wall)
cover = box(length, depth, wall, r=round).move(0, 0, wall / 2) + box(length - 2 * wall - 2 * play, depth - 2 * wall - 2 * play, lid, r=round - wall).move(0, 0, lid / 2)
result = tub.color("blue") + cover.move(0, depth + gap, 0).color("white")
"""),
("a curved vase", "vase flower pot bottle bowl jar urn planter lamp round", """
height = 180
foot = 35
belly = 55
neck = 24
lip = 34
wall = 4
outside = lathe([[0, 0], [foot, 0], [belly * 0.93, height * 0.2], [belly, height * 0.35], [belly * 0.9, height * 0.52], [neck * 1.2, height * 0.75], [neck, height * 0.86], [lip, height], [0, height]])
inside = lathe([[0, wall], [foot - wall, wall], [belly * 0.93 - wall, height * 0.2], [belly - wall, height * 0.35], [belly * 0.9 - wall, height * 0.52], [neck * 1.2 - wall, height * 0.75], [neck - wall, height * 0.86], [lip - wall, height + 1], [0, height + 1]])
result = (outside - inside).color("teal")
"""),
("a bookshelf with four shelves", "shelf shelves bookshelf bookcase cabinet cupboard rack wardrobe", """
width = 800
depth = 280
height = 1500
shelves = 4
board = 20
result = box(board, depth, height).move(-width / 2 + board / 2, 0, height / 2) + box(board, depth, height).move(width / 2 - board / 2, 0, height / 2)
result += box(width - 2, 8, height - 2).move(0, depth / 2 - 4, height / 2)
for i in range(shelves + 1):
    z = board / 2 + i * (height - board) / shelves
    result += box(width - board, depth - 1, board).move(0, 0, z)
result = result.color("wood")
"""),
("a toy car", "car toy truck vehicle van bus wheels racing taxi", """
length = 120
width = 52
body_height = 24
cabin_height = 22
wheel = 14
tyre = 10
body = box(length, width, body_height, r=8).move(0, 0, wheel + body_height / 2).color("red")
cabin = hull(box(length * 0.55, width - 6, 1).move(-4, 0, wheel + body_height), box(length * 0.36, width - 14, 1).move(-6, 0, wheel + body_height + cabin_height)).color("white")
result = body + cabin
for i in range(4):
    x = (i % 2 - 0.5) * length * 0.62
    y = (i // 2 - 0.5) * (width + tyre * 0.4)
    result += (cylinder(wheel, tyre).color("black") + cylinder(wheel * 0.5, tyre + 2).color("silver")).turn(90, 0, 0).move(x, y, wheel)
for i in range(2):
    result += sphere(5).move(length / 2 - 1, (i - 0.5) * width * 0.6, wheel + body_height * 0.6).color("yellow")
"""),
("a rocket", "rocket space ship missile shuttle toy", """
radius = 22
body = 110
nose = 50
fin = 34
result = cylinder(radius, body).move(0, 0, body / 2 + 14).color("white")
result += cone(radius, nose, 1).move(0, 0, 14 + body + nose / 2 - 0.5).color("red")
result += cone(radius * 0.55, 16, radius * 0.4).move(0, 0, 8).color("grey")
result += cylinder(8, radius).turn(90, 0, 0).move(0, -radius * 0.55, 14 + body * 0.68).color("blue")
blade = extrude([[radius - 3, 14], [radius + fin, 0], [radius + fin, 18], [radius - 3, 14 + fin * 1.4]], 4).turn(90, 0, 0)
result += around(blade.color("red"), 3)
"""),
("a table lamp", "lamp light lantern shade bedside", """
foot = 70
stem = 8
height = 320
shade_low = 110
shade_top = 70
shade = 150
wall = 3
result = (cylinder(foot, 16).move(0, 0, 8) + cylinder(stem, height).move(0, 0, height / 2)).color("black")
cover = cone(shade_low, shade, shade_top) - cone(shade_low - wall, shade + 1, shade_top - wall)
spokes = box(shade_low * 1.6, 5, 5) + box(5, shade_low * 1.6, 5)
result += (cover + spokes).move(0, 0, height - 10).color("yellow")
"""),
("a key ring tag with a hole", "tag key ring keychain label badge medal coin token plate pendant", """
length = 60
width = 28
thick = 4
hole = 6
rim = 2
tag = box(length, width, thick, r=8).move(0, 0, thick / 2) - box(length - 2 * rim, width - 2 * rim, thick, r=6).move(0, 0, thick * 1.1)
eye = cylinder(hole / 2 + 3, thick).move(-length / 2 + hole, 0, thick / 2)
result = (tag + eye - cylinder(hole / 2, thick * 3).move(-length / 2 + hole, 0, 0)).color("orange")
"""),
("a robot", "robot figure person man toy character android", """
body = 60
depth = 40
head = 40
leg = 36
arm = 48
result = box(body, depth, 70, r=8).move(0, 0, leg + 35).color("silver")
result += box(head, depth * 0.85, head * 0.8, r=6).move(0, 0, leg + 70 + 6 + head * 0.4).color("silver")
result += cylinder(9, 10).move(0, 0, leg + 72).color("black")
for i in range(2):
    side = i * 2 - 1
    result += box(18, 22, leg + 2).move(side * body * 0.27, 0, leg / 2 + 1).color("grey")
    result += box(22, 34, 10, r=4).move(side * body * 0.27, -4, 5).color("black")
    result += box(12, 16, arm).move(side * (body / 2 + 5), 0, leg + 66 - arm / 2).color("grey")
    result += sphere(9).move(side * (body / 2 + 5), 0, leg + 62 - arm).color("black")
    result += sphere(5).move(side * 9, -depth * 0.42, leg + 80 + head * 0.4).color("blue")
result += cylinder(2, 16).move(0, 0, leg + 70 + 12 + head * 0.8).color("black") + sphere(4).move(0, 0, leg + 80 + 12 + head * 0.8).color("red")
"""),
("a castle", "castle tower fort palace building church chess rook", """
side = 120
wall_height = 50
wall = 10
tower = 18
tower_height = 80
gate = 26
result = box(side, side, wall_height).move(0, 0, wall_height / 2) - box(side - 2 * wall, side - 2 * wall, wall_height).move(0, 0, wall_height / 2 + 5)
result -= box(gate, wall * 4, 28).move(0, -side / 2, 19)
result -= cylinder(gate / 2, wall * 4).turn(90, 0, 0).move(0, -side / 2, 33)
result = result.color("grey")
for i in range(4):
    x = (i % 2 - 0.5) * side
    y = (i // 2 - 0.5) * side
    result += cylinder(tower, tower_height).move(x, y, tower_height / 2).color("grey")
    result += cone(tower + 4, 36, 1).move(x, y, tower_height + 17.5).color("red")
"""),
("a round table with one leg", "table round desk cafe pedestal side coffee dining one leg", """
radius = 400
height = 740
top = 28
leg = 40
foot = 230
result = cylinder(radius, top).move(0, 0, height - top / 2).color("wood")
result += cylinder(leg, height - top + 1).move(0, 0, (height - top + 1) / 2).color("black")
result += cone(foot, 30, leg).move(0, 0, 15).color("black")
"""),
("a round stool with three legs", "stool seat bar round legs tripod milking", """
radius = 170
height = 450
thick = 30
leg = 18
legs = 3
seat = cylinder(radius, thick).move(0, 0, height - thick / 2)
one = hull(cylinder(leg, 4).move(radius * 0.95, 0, 2), cylinder(leg, 4).move(radius * 0.6, 0, height - thick))
result = (seat + around(one, legs)).color("wood")
"""),
("a lighthouse with red and white stripes", "lighthouse tower stripes beacon sea light windmill silo", """
low = 34
high = 22
height = 150
stripes = 5
band = height / stripes
result = cylinder(low + 14, 10).move(0, 0, 5).color("grey")
for i in range(stripes):
    a = low - (low - high) * i / stripes
    b = low - (low - high) * (i + 1) / stripes
    part = cone(a, band + 0.5, b).move(0, 0, 10 + band * (i + 0.5))
    result += part.color("white")
for i in range((stripes + 1) // 2):
    a = low - (low - high) * 2 * i / stripes
    b = low - (low - high) * (2 * i + 1) / stripes
    result = result - cylinder(low * 2, band - 1).move(0, 0, 10 + band * (2 * i + 0.5)) + cone(a, band, b).move(0, 0, 10 + band * (2 * i + 0.5)).color("red")
top = 10 + height
result += cylinder(high + 8, 5).move(0, 0, top + 2).color("black")
result += cylinder(high * 0.65, 24).move(0, 0, top + 16).color("yellow")
result += cone(high, 18, 1).move(0, 0, top + 36).color("red")
"""),
("a square mug with a handle", "square mug cup box beaker planter pot", """
side = 76
height = 90
wall = 4
corner = 10
handle = 22
body = box(side, side, height, r=corner).move(0, 0, height / 2)
inside = box(side - 2 * wall, side - 2 * wall, height, r=corner - wall).move(0, 0, height / 2 + wall)
grip = ring(handle, 9).turn(90, 0, 0).move(side / 2 + 5, 0, height / 2) - box(side - 2, side - 2, height * 2)
result = (body - inside + grip).color("green")
"""),
("a coat rack with four hooks on a board", "coat rack hooks pegs board hanger wall row keys", """
hooks = 4
spacing = 110
height = 90
thick = 18
reach = 60
peg = 9
length = hooks * spacing
result = box(length, height, thick, r=12).turn(90, 0, 0).move(0, 0, height / 2).color("wood")
for i in range(hooks):
    x = (i - (hooks - 1) / 2) * spacing
    result += (cylinder(peg, reach + 1).turn(75, 0, 0).move(0, -reach / 2, 8) + sphere(peg * 1.5).move(0, -reach * 0.98, 16)).move(x, -thick / 2 + 2, height * 0.45).color("black")
"""),
("a snowman", "snowman snow figure winter penguin", """
base = 45
middle = 32
head = 22
hat = 18
z1 = base * 0.9
z2 = z1 + base * 0.8 + middle * 0.7
z3 = z2 + middle * 0.8 + head * 0.7
result = (sphere(base).move(0, 0, z1) & box(300, 300, 300).move(0, 0, 150)).color("white")
result += sphere(middle).move(0, 0, z2).color("white") + sphere(head).move(0, 0, z3).color("white")
result += cone(4, 26, 0.5).turn(90, 0, 0).move(0, -head - 8, z3).color("orange")
result += (cylinder(hat * 1.5, 4).move(0, 0, z3 + head * 0.8) + cylinder(hat, 28).move(0, 0, z3 + head * 0.8 + 14)).color("black")
for i in range(2):
    result += sphere(3).move((i - 0.5) * 16, -head * 0.9, z3 + 6).color("black")
for i in range(3):
    result += sphere(3.5).move(0, -middle * 0.98, z2 + (i - 1) * 9).color("black")
"""),
("a tree", "tree pine christmas fir forest plant bush", """
trunk = 9
trunk_height = 40
layers = 4
low = 55
layer = 48
result = cylinder(trunk, trunk_height + 5).move(0, 0, trunk_height / 2 + 2.5).color("brown")
for i in range(layers):
    r = low * (1 - 0.8 * i / layers)
    result += cone(r, layer, r * 0.25).move(0, 0, trunk_height + layer / 2 + i * layer * 0.55).color("green")
"""),
("a dice", "dice die cube block game spots", """
size = 20
spot = 1.8
s = size / 2
g = size * 0.25
cube = box(size, size, size) & sphere(size * 0.72)
one = sphere(spot)
result = cube - one.move(0, 0, s) - one.move(-s, 0, 0)
for i in range(2):
    k = i * 2 - 1
    result -= one.move(k * g, k * g, -s) + one.move(k * g, -k * g, -s) + one.move(k * g, 0, -s)
    result -= one.move(s, k * g, k * g) + one.move(-s, k * g, k * g) + one.move(-s, k * g, -k * g)
    result -= one.move(k * g, s, k * g) + one.move(k * g, -s, k * g) + one.move(k * g, -s, -k * g)
result = result.move(0, 0, s).color("white")
"""),
("a boat", "boat ship sail sailboat yacht canoe hull", """
length = 140
width = 46
height = 28
mast = 120
sail = 62
deck = hull(box(length * 0.5, width, 2).move(-length * 0.2, 0, height), box(2, 4, 2).move(length / 2, 0, height + 4))
keel = hull(box(length * 0.4, width * 0.55, 2).move(-length * 0.18, 0, 1), box(2, 2, 2).move(length * 0.36, 0, 1))
result = hull(deck, keel).color("blue")
result += cylinder(2.5, mast).move(5, 0, height + mast / 2 - 3).color("wood")
result += extrude([[3, height + 12], [-sail, height + 12], [3, height + mast - 8]], 2).turn(90, 0, 0).move(1.5, 0, 0).color("white")
result += extrude([[6, height + 12], [sail * 0.75, height + 8], [6, height + mast - 22]], 2).turn(90, 0, 0).color("red")
"""),
("an aeroplane", "aeroplane airplane plane jet aircraft wings glider", """
length = 150
radius = 13
span = 160
wing = 34
body = cylinder(radius, length * 0.7).turn(0, 90, 0) + sphere(radius).scale(2, 1, 1).move(length * 0.35, 0, 0) + cone(radius, length * 0.25, 4).turn(0, -90, 0).move(-length * 0.47, 0, 0)
wings = hull(box(wing, 4, 4).move(8, 0, -2), box(wing * 0.5, 2, 2).move(-10, span / 2, 2), box(wing * 0.5, 2, 2).move(-10, -span / 2, 2))
tail = hull(box(20, 2, 2).move(-length * 0.5, 0, 2), box(12, 2, 2).move(-length * 0.56, 28, 4), box(12, 2, 2).move(-length * 0.56, -28, 4))
fin = extrude([[-length * 0.42, 2], [-length * 0.6, 2], [-length * 0.62, 36], [-length * 0.54, 36]], 3).turn(90, 0, 0)
result = body.color("white") + (wings + tail + fin).color("red")
result = result.move(0, 0, radius)
"""),
("a plate with a raised name bar", "sign name plate nameplate door board plaque", """
length = 150
height = 50
thick = 4
bar = 2
result = box(length, height, thick, r=8).move(0, 0, thick / 2).color("white")
result += (box(length - 10, height - 10, bar + 1, r=6) - box(length - 16, height - 16, bar + 3, r=4)).move(0, 0, thick + bar / 2 - 0.5).color("blue")
for i in range(2):
    result -= cylinder(2, thick * 4).move((i * 2 - 1) * (length / 2 - 14), 0, 0)
"""),
("a hex bolt", "bolt screw nut hexagon thread washer stud knob", """
size = 10
length = 40
head = 7
pitch = 2
turns = 12
result = prism(6, size * 0.95, head).move(0, 0, head / 2) + cylinder(size / 2 - 0.6, length).move(0, 0, head + length / 2 - 0.5)
for i in range(turns):
    result += cone(size / 2 - 0.6, pitch / 2, size / 2).move(0, 0, head + length - 2 - pitch * i) + cone(size / 2, pitch / 2 + 0.02, size / 2 - 0.6).move(0, 0, head + length - 2 - pitch * i + pitch / 2)
result = result.color("silver")
"""),
("an arched bridge", "bridge arch road river tunnel aqueduct", """
length = 220
width = 50
height = 60
arches = 3
span = length / arches
result = box(length, width, height).move(0, 0, height / 2)
for i in range(arches):
    x = (i - (arches - 1) / 2) * span
    result -= cylinder(span * 0.38, width * 2).turn(90, 0, 0).move(x, 0, height * 0.3) + box(span * 0.76, width * 2, height * 0.6 + 2).move(x, 0, -1)
result = result.color("grey")
for i in range(2):
    result += box(length, 5, 14).move(0, (i * 2 - 1) * (width / 2 - 2.5), height + 6).color("wood")
"""),
]


def words(s): return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in re.findall(r"[a-z]+", s.lower())}

def closest(ask, n=3):
    """The designs that share most words with a request; the name counts more than the hints."""
    w = words(ask); common = {"a", "an", "the", "with", "and", "for", "of", "in", "on", "two", "four", "it", "simple", "small", "big", "hole", "side"}
    score = lambda d: 3 * len((words(d[0]) - common) & w) + 2 * len((words(d[1]) - common) & w)
    ranked = sorted(DESIGNS, key=score, reverse=True); hit = [d for d in ranked if score(d) > 0][:n]
    return hit, bool(hit) and score(hit[0]) >= 3
