#!/bin/bash
set -euo pipefail
R="$1"
mkdir -p "$R/compat"
for lib in /usr/lib64/libatomic.so.1 /lib/x86_64-linux-gnu/libatomic.so.1; do
 if [ -f "$lib" ]; then cp -L "$lib" "$R/compat/libatomic.so.1"; sha256sum "$lib" "$R/compat/libatomic.so.1"; break; fi
done
test -f "$R/compat/libatomic.so.1"
