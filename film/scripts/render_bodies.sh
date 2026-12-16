#!/bin/bash
# All nine bodies, then one video per robot. PYTHON needs bpy 4.5, numpy and scipy.
cd "$(dirname "$0")/.."; P="${PYTHON:-python}"; OUT="${OUT:-renders/bodies}"
run() { for c in "$@"; do "$P" scripts/bodies.py ${c%-*} ${c#*-} 0 79 "$OUT/$c" 12 2>&1 | grep -E "^(loop|halfcheetah|walker|ant)|Error"; done; }
run halfcheetah-80 walker-80 ant-80 & run halfcheetah-100 walker-100 ant-100 & run halfcheetah-120 walker-120 ant-120 & wait
"$P" scripts/join_bodies.py
