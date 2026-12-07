# -*- coding: utf-8 -*-
"""
freecad_to_urdf.py — Convierte APEX.FCStd (FreeCAD) en URDF + mallas STL.

    freecadcmd freecad_to_urdf.py
    -> ../meshes/<eslabon>_<grupo>.stl
    -> ../urdf/apex_geometry.urdf.xacro   (macro <xacro:apex_geometry/>)

Por cada App::Part del documento:
  * Junta: tipo/padre/eje/límites de las propiedades "URDF"; el origen es la
    transformación relativa Placement(padre)^-1 * Placement(hijo).
  * Visual: las piezas con ExportVisual=True se agrupan por VisualGroup y se
    teselan en una malla (en metros, coordenadas del eslabón) con su color.
  * Inercial: masa, centro de masa y tensor de inercia calculados por FreeCAD a
    partir de los sólidos (MatrixOfInertia con densidad uniforme por pieza,
    escalada a la masa asignada) y combinados con el teorema de ejes paralelos.
  * Colisión: primitiva (box/cylinder) declarada en el modelo — más estable para
    el contacto rueda-piso que una malla.
"""

import math
import os

import FreeCAD as App
import MeshPart

HERE = os.path.dirname(os.path.abspath(__file__))
FCSTD = os.path.join(HERE, "APEX.FCStd")
MESH_DIR = os.path.join(HERE, "..", "meshes")
URDF_OUT = os.path.join(HERE, "..", "urdf", "apex_geometry.urdf.xacro")
PKG = "apex_description"


def f6(v):
    return "0" if abs(v) < 1e-12 else f"{v:.6g}"


def vec(v):
    return " ".join(f6(c) for c in v)


def origin_xml(pl):
    """Placement (mm) -> <origin xyz rpy> en m/rad (convención URDF: R = Rz*Ry*Rx)."""
    yaw, pitch, roll = pl.Rotation.getYawPitchRoll()
    t = pl.Base
    xyz = [t.x / 1000, t.y / 1000, t.z / 1000]
    xyz = [0.0 if abs(c) < 1e-12 else c for c in xyz]
    rpy = [math.radians(roll), math.radians(pitch), math.radians(yaw)]
    rpy = [0.0 if abs(c) < 1e-12 else c for c in rpy]
    return f'<origin xyz="{vec(xyz)}" rpy="{vec(rpy)}"/>'


def link_inertial(features):
    """Masa, centro de masa (m) e inercia (kg m^2) del eslabón."""
    items = []
    for f in features:
        m = float(f.Mass)
        if m <= 0:
            continue
        solids = f.Shape.Solids                           # un Compound no tiene COM
        vol_tot = sum(s.Volume for s in solids)           # mm^3
        for s in solids:
            ms = m * s.Volume / vol_tot                   # densidad uniforme por pieza
            com = s.CenterOfMass                          # mm
            I = s.MatrixOfInertia                         # mm^5 (densidad 1), en el COM
            k = ms / s.Volume * 1e-6                      # -> kg m^2
            Ic = [[I.A11 * k, I.A12 * k, I.A13 * k],
                  [I.A21 * k, I.A22 * k, I.A23 * k],
                  [I.A31 * k, I.A32 * k, I.A33 * k]]
            items.append((ms, [com.x / 1000, com.y / 1000, com.z / 1000], Ic))
    if not items:
        return None
    M = sum(i[0] for i in items)
    C = [sum(i[0] * i[1][a] for i in items) / M for a in range(3)]
    J = [[0.0] * 3 for _ in range(3)]
    for m, c, Ic in items:
        d = [c[a] - C[a] for a in range(3)]
        d2 = sum(x * x for x in d)
        for a in range(3):
            for b in range(3):
                J[a][b] += Ic[a][b] + m * ((d2 if a == b else 0.0) - d[a] * d[b])
    return M, C, J


def export_mesh(shapes, path):
    import Part
    comp = Part.makeCompound([s.copy() for s in shapes])
    comp.scale(0.001)                                     # mm -> m
    mesh = MeshPart.meshFromShape(Shape=comp, LinearDeflection=0.0002,
                                  AngularDeflection=0.35, Relative=False)
    mesh.write(path)
    return mesh.CountFacets


def main():
    doc = App.openDocument(FCSTD)
    parts = {o.Name: o for o in doc.Objects if o.TypeId == "App::Part"}
    os.makedirs(MESH_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(URDF_OUT), exist_ok=True)

    out = ['<?xml version="1.0"?>',
           "<!-- GENERADO por freecad_to_urdf.py a partir de freecad/APEX.FCStd.",
           "     No editar a mano: cambiar config/apex_params.yaml y regenerar. -->",
           '<robot xmlns:xacro="http://www.ros.org/wiki/xacro">',
           '<xacro:macro name="apex_geometry">']
    joints = []
    total_mass, facets = 0.0, 0

    for name, part in parts.items():
        feats = [o for o in part.Group if o.TypeId == "Part::Feature"]
        out.append(f'  <link name="{name}">')

        inert = link_inertial(feats)
        if inert:
            M, C, J = inert
            total_mass += M
            out += [f"    <inertial>",
                    f'      <origin xyz="{vec(C)}" rpy="0 0 0"/>',
                    f'      <mass value="{f6(M)}"/>',
                    f'      <inertia ixx="{f6(J[0][0])}" ixy="{f6(J[0][1])}" ixz="{f6(J[0][2])}"'
                    f' iyy="{f6(J[1][1])}" iyz="{f6(J[1][2])}" izz="{f6(J[2][2])}"/>',
                    f"    </inertial>"]

        groups = {}
        for f in feats:
            if f.ExportVisual:
                groups.setdefault(f.VisualGroup, []).append(f)
        for g, fs in groups.items():
            fname = f"{name}_{g}.stl"
            facets += export_mesh([f.Shape for f in fs], os.path.join(MESH_DIR, fname))
            r, gg, b = fs[0].Color
            out += [f'    <visual name="{name}_{g}">',
                    '      <origin xyz="0 0 0" rpy="0 0 0"/>',
                    f'      <geometry><mesh filename="package://{PKG}/meshes/{fname}"/></geometry>',
                    f'      <material name="apex_{g}"><color rgba="{f6(r)} {f6(gg)} {f6(b)} 1"/></material>',
                    "    </visual>"]

        ctype, csize = part.CollisionType, list(part.CollisionSize)
        if ctype == "box":
            x0, x1, y0, y1, z0, z1 = csize
            c = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
            out += ["    <collision>", f'      <origin xyz="{vec(c)}" rpy="0 0 0"/>',
                    f'      <geometry><box size="{vec([x1 - x0, y1 - y0, z1 - z0])}"/></geometry>',
                    "    </collision>"]
        elif ctype == "cylinder":
            r, w = csize
            out += ["    <collision>", f'      <origin xyz="0 0 0" rpy="{f6(math.pi / 2)} 0 0"/>',
                    f'      <geometry><cylinder radius="{f6(r)}" length="{f6(w)}"/></geometry>',
                    "    </collision>"]
        out.append("  </link>")

        jt = part.JointType
        if jt == "root":
            continue
        parent = parts[part.JointParent]
        rel = parent.Placement.inverse().multiply(part.Placement)
        j = [f'  <joint name="{name}_joint" type="{jt}">',
             f"    {origin_xml(rel)}",
             f'    <parent link="{parent.Name}"/>', f'    <child link="{name}"/>']
        if jt in ("continuous", "revolute"):
            a = part.JointAxis
            j.append(f'    <axis xyz="{vec([a.x, a.y, a.z])}"/>')
            if jt == "revolute":
                j.append(f'    <limit lower="{f6(part.JointLower)}" upper="{f6(part.JointUpper)}"'
                         ' effort="5.0" velocity="6.0"/>')
            else:
                j.append('    <limit effort="5.0" velocity="60.0"/>')
            j.append('    <dynamics damping="0.001" friction="0.0"/>')
        j.append("  </joint>")
        joints += j

    out += joints + ["</xacro:macro>", "</robot>", ""]
    with open(URDF_OUT, "w") as fh:
        fh.write("\n".join(out))
    print(f"[freecad_to_urdf] {len(parts)} eslabones, masa {total_mass:.3f} kg, "
          f"{facets} facetas -> {URDF_OUT}")


main()
