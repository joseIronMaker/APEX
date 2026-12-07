# -*- coding: utf-8 -*-
"""
apex_model.py — Modelo paramétrico de APEX (Yahboom ROSMASTER-A1) en FreeCAD.

Se ejecuta con FreeCAD en modo consola (sin GUI):
    freecadcmd apex_model.py            # lee ../config/apex_params.yaml
    -> APEX.FCStd  (mismo directorio)

Estructura del documento (lo que luego lee freecad_to_urdf.py):
  * Cada eslabón URDF es un App::Part cuyo Placement es el marco del eslabón
    expresado en base_link (mm). Sus hijos Part::Feature están en coordenadas
    locales del eslabón.
  * Propiedades del grupo "URDF" en cada App::Part: JointType, JointParent,
    JointAxis, JointLower, JointUpper, CollisionType, CollisionSize.
  * Propiedades en cada Part::Feature: Mass (kg), Color (r,g,b), VisualGroup
    (piezas con el mismo grupo se exportan en una sola malla) y ExportVisual
    (False = pieza interna, sólo aporta masa/inercia).

Unidades internas de FreeCAD: mm. Marco base_link: eje trasero, x adelante,
y izquierda, z arriba (z=0 a la altura del eje).
"""

import math
import os
import sys

import FreeCAD as App
import Part
import yaml

V = App.Vector
HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, "..", "config", "apex_params.yaml")
OUT = os.path.join(HERE, "APEX.FCStd")

COLORS = {
    "black": (0.08, 0.08, 0.09),
    "dark": (0.18, 0.18, 0.20),
    "silver": (0.75, 0.76, 0.78),
    "rubber": (0.05, 0.05, 0.05),
    "rim": (0.80, 0.62, 0.20),     # rin dorado
    "blue": (0.10, 0.25, 0.60),
    "green": (0.05, 0.35, 0.15),
    "white": (0.95, 0.95, 0.92),
    "red": (0.62, 0.10, 0.10),
}


def mm(x):
    return float(x) * 1000.0


def box(x0, x1, y0, y1, z0, z1):
    return Part.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))


def cyl(r, p0, p1):
    d = V(*p1) - V(*p0)
    return Part.makeCylinder(r, d.Length, V(*p0), d.normalize())


def fillet(shape, r, edge_filter=None):
    try:
        edges = [e for e in shape.Edges if edge_filter is None or edge_filter(e)]
        return shape.makeFillet(r, edges) if edges else shape
    except Exception:          # si OCC no puede, se deja sin redondeo
        return shape


def vertical_edges(e):
    d = e.Vertexes[-1].Point - e.Vertexes[0].Point
    return len(e.Vertexes) == 2 and abs(d.x) < 1e-6 and abs(d.y) < 1e-6


def add_prop(obj, ptype, name, value, group="URDF"):
    if name not in obj.PropertiesList:
        obj.addProperty(ptype, name, group)
    setattr(obj, name, value)


class Builder:
    def __init__(self, doc):
        self.doc = doc

    def link(self, name, placement, joint_type="fixed", parent="", axis=(0, 0, 0),
             lower=0.0, upper=0.0, collision=("none", ())):
        part = self.doc.addObject("App::Part", name)
        part.Placement = placement
        add_prop(part, "App::PropertyString", "JointType", joint_type)
        add_prop(part, "App::PropertyString", "JointParent", parent)
        add_prop(part, "App::PropertyVector", "JointAxis", V(*axis))
        add_prop(part, "App::PropertyFloat", "JointLower", lower)
        add_prop(part, "App::PropertyFloat", "JointUpper", upper)
        add_prop(part, "App::PropertyString", "CollisionType", collision[0])
        add_prop(part, "App::PropertyFloatList", "CollisionSize", list(collision[1]))
        return part

    def feature(self, part, name, shape, mass, color, group=None, export=True):
        f = self.doc.addObject("Part::Feature", f"{part.Name}_{name}")
        f.Shape = shape
        add_prop(f, "App::PropertyFloat", "Mass", float(mass))
        add_prop(f, "App::PropertyFloatList", "Color", list(COLORS[color]))
        add_prop(f, "App::PropertyString", "VisualGroup", group or color)
        add_prop(f, "App::PropertyBool", "ExportVisual", bool(export))
        part.addObject(f)
        return f


def wheel_shape(R, W):
    """Rueda centrada en el origen, eje de giro = y."""
    tire = cyl(R, (0, -W / 2, 0), (0, W / 2, 0))
    tire = tire.cut(cyl(0.64 * R, (0, -W, 0), (0, W, 0)))
    tire = fillet(tire, min(4.0, W / 5), lambda e: abs(e.Curve.Radius - R) < 1e-3
                  if hasattr(e.Curve, "Radius") else False)
    # banda de rodadura (ranuras decorativas)
    for k in range(18):
        a = 2 * math.pi * k / 18
        g = box(-1.2, 1.2, -W / 2 - 1, W / 2 + 1, R - 1.6, R + 1)
        g.rotate(V(0, 0, 0), V(0, 1, 0), math.degrees(a))
        tire = tire.cut(g)
    rim = cyl(0.64 * R, (0, -W / 2 + 2.5, 0), (0, W / 2 - 2.5, 0))
    for k in range(5):                                   # 5 rayos
        a = 2 * math.pi * k / 5
        h = cyl(0.17 * R, (0.40 * R * math.cos(a), -W, 0.40 * R * math.sin(a)),
                (0.40 * R * math.cos(a), W, 0.40 * R * math.sin(a)))
        rim = rim.cut(h)
    hub = cyl(0.16 * R, (0, -W / 2 - 1.5, 0), (0, W / 2 + 1.5, 0))
    return tire, rim.fuse(hub)


def build(p):
    ch, sh, ms = p["chassis"], p["shell"], p["mass"]
    cam, lid, imu = p["camera"], p["lidar"], p["imu"]
    L, T, K = mm(ch["wheelbase"]), mm(ch["track"]), mm(ch["kingpin_width"])
    R, W = mm(ch["wheel_radius"]), mm(ch["wheel_width"])
    zp = mm(ch["ground_clearance"]) - R               # cara inferior de la placa
    deck = mm(ch["deck_height"])

    doc = App.newDocument("APEX")
    b = Builder(doc)
    P = App.Placement

    # ---------------------------------------------------------------- base
    x0 = mm(ch["plate_x_min"]); x1 = x0 + mm(ch["plate_length"])
    pw = mm(ch["plate_width"]) / 2
    sx0 = mm(sh["x_min"]); sx1 = sx0 + mm(sh["length"]); sw = mm(sh["width"]) / 2
    sz0, sz1 = mm(sh["z_min"]), mm(sh["z_max"])
    col_box = [x0, x1, -sw, sw, zp, sz1]
    base = b.link("base_link", P(), joint_type="fixed", parent="base_footprint",
                  collision=("box", [v / 1000 for v in col_box]))

    plate = fillet(box(x0, x1, -pw, pw, zp, zp + 4), 6, vertical_edges)
    deckp = fillet(box(x0 + 15, x1 - 17, -pw - 10, pw + 10, deck, deck + 3), 6, vertical_edges)
    stand = None
    for sxp in (x0 + 25, x1 - 35):
        for syp in (-pw + 12, pw - 12):
            c = cyl(3.0, (sxp, syp, zp + 4), (sxp, syp, deck))
            stand = c if stand is None else stand.fuse(c)
    b.feature(base, "chassis", plate.fuse(deckp).fuse(stand), ms["chassis"], "black")

    gear = box(-30, 35, -30, 30, zp + 4, 35)
    motor = cyl(12.5, (35, 0, 18), (85, 0, 18))
    axle = cyl(7.0, (0, -T / 2 + W / 2 + 1, 0), (0, T / 2 - W / 2 - 1, 0))
    servo = box(L - 30, L + 5, -20, 20, zp + 4, 35)
    tierod = cyl(2.5, (L - 14, -K / 2, 4), (L - 14, K / 2, 4))
    beam = box(L - 7, L + 7, -K / 2 + 4, K / 2 - 4, -6, 6)
    bumper = fillet(box(x1 - 6, x1 + 4, -pw + 5, pw - 5, zp + 4, zp + 26), 3)
    b.feature(base, "drivetrain", gear.fuse(motor).fuse(axle).fuse(servo).fuse(tierod)
              .fuse(beam).fuse(bumper), ms["drivetrain"], "dark")

    shell = box(sx0, sx1, -sw, sw, sz0, sz1)
    ch_ = mm(sh["front_chamfer"])
    wedge = Part.makePolygon([V(sx1 - ch_, -sw - 1, sz1 + 1), V(sx1 + 1, -sw - 1, sz1 + 1),
                              V(sx1 + 1, -sw - 1, sz1 - ch_), V(sx1 - ch_, -sw - 1, sz1 + 1)])
    wedge = Part.Face(wedge).extrude(V(0, 2 * sw + 2, 0))
    shell = fillet(shell.cut(wedge), 8, vertical_edges)
    b.feature(base, "shell", shell, ms["shell"], "silver")
    logo = box(sx0 + 60, sx0 + 150, -sw + 25, sw - 25, sz1, sz1 + 0.8)
    b.feature(base, "logo", logo, 0.005, "red")
    lights = cyl(6, (sx1 - 1, sw - 22, sz0 + 18), (sx1 + 3, sw - 22, sz0 + 18)).fuse(
        cyl(6, (sx1 - 1, -sw + 22, sz0 + 18), (sx1 + 3, -sw + 22, sz0 + 18)))
    b.feature(base, "lights", lights, 0.005, "white")

    # piezas internas (sólo masa)
    b.feature(base, "battery", box(20, 150, -35, 35, zp + 5, zp + 35), ms["battery"],
              "blue", export=False)
    b.feature(base, "jetson", box(30, 130, -40, 40, deck + 3, deck + 33), ms["jetson"],
              "green", export=False)

    # soporte de la cámara sobre el toldo
    cx = mm(cam["x"]); cz = mm(cam["height_above_ground"]) - R
    post = box(cx - 14, cx - 4, -8, 8, sz1, cz - 12.5)
    b.feature(base, "cam_mount", post, 0.01, "black")

    # ---------------------------------------------------------------- ruedas
    tire, rim = wheel_shape(R, W)
    cyl_col = ("cylinder", [R / 1000, W / 1000])
    for side, sgn in (("left", 1), ("right", -1)):
        rw = b.link(f"rear_{side}_wheel", P(V(0, sgn * T / 2, 0), App.Rotation()),
                    "continuous", "base_link", (0, 1, 0), collision=cyl_col)
        b.feature(rw, "tire", tire.copy(), ms["wheel"] * 0.7, "rubber")
        b.feature(rw, "rim", rim.copy(), ms["wheel"] * 0.3, "rim")

        st = b.link(f"front_{side}_steer", P(V(L, sgn * K / 2, 0), App.Rotation()),
                    "revolute", "base_link", (0, 0, 1),
                    -ch["max_steer"], ch["max_steer"])
        y_in, y_out = 0.0, sgn * (T / 2 - K / 2 - W / 2 - 1)
        knuckle = box(-7, 7, -6, 6, -12, 12).fuse(cyl(4, (0, y_in, 0), (0, y_out, 0)))
        b.feature(st, "knuckle", knuckle, ms["knuckle"], "dark")

        fw = b.link(f"front_{side}_wheel", P(V(L, sgn * T / 2, 0), App.Rotation()),
                    "continuous", f"front_{side}_steer", (0, 1, 0), collision=cyl_col)
        b.feature(fw, "tire", tire.copy(), ms["wheel"] * 0.7, "rubber")
        b.feature(fw, "rim", rim.copy(), ms["wheel"] * 0.3, "rim")

    # ---------------------------------------------------------------- sensores
    pitch = math.degrees(cam["pitch"])
    camlink = b.link("camera_link", P(V(cx, mm(cam["y"]), cz), App.Rotation(V(0, 1, 0), pitch)),
                     "fixed", "base_link")
    body = fillet(box(-18, 4, -36, 36, -12.5, 12.5), 2.5)
    lens = None
    for yy in (-22, 0, 22):
        c = cyl(4.5 if yy == 0 else 3.5, (4, yy, 0), (6, yy, 0))
        lens = c if lens is None else lens.fuse(c)
    b.feature(camlink, "body", body, ms["camera"], "dark")
    b.feature(camlink, "lens", lens, 0.001, "black")
    b.link("camera_optical_frame", camlink.Placement.multiply(
        P(V(0, 0, 0), App.Rotation(-90, 0, -90))), "fixed", "camera_link")

    lx, lz = mm(lid["x"]), mm(lid["z"])
    laser = b.link("laser", P(V(lx, 0, lz), App.Rotation()), "fixed", "base_link")
    s = mm(lid["diameter"]) / 2; hb = mm(lid["body_height"])
    lbody = fillet(box(-s, s, -s, s, -hb + 12, -4), 8, vertical_edges)
    ltop = cyl(s - 4, (0, 0, -4), (0, 0, 12))
    b.feature(laser, "body", lbody.fuse(ltop), ms["lidar"], "dark")

    b.link("imu_link", P(V(mm(imu["x"]), 0, mm(imu["z"])), App.Rotation()), "fixed", "base_link")

    # marco en el piso (no tiene geometría)
    b.link("base_footprint", P(V(0, 0, -R), App.Rotation()), "root", "")

    doc.recompute()
    return doc


def main():
    with open(PARAMS) as f:
        p = yaml.safe_load(f)
    doc = build(p)
    doc.saveAs(OUT)
    n = sum(1 for o in doc.Objects if o.TypeId == "Part::Feature")
    m = sum(o.Mass for o in doc.Objects if o.TypeId == "Part::Feature")
    print(f"[apex_model] {OUT}: {n} piezas, masa total {m:.3f} kg")


main()
