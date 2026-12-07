#!/usr/bin/env bash
# Regenera el modelo FreeCAD y el URDF a partir de config/apex_params.yaml.
#   FREECADCMD=/ruta/a/freecadcmd ./regenerate.sh
set -euo pipefail
cd "$(dirname "$0")"
FC="${FREECADCMD:-$(command -v freecadcmd || echo "$HOME/tools/freecad/squashfs-root/usr/bin/freecadcmd")}"
"$FC" apex_model.py | grep '\[apex_model\]'
"$FC" freecad_to_urdf.py | grep '\[freecad_to_urdf\]'
