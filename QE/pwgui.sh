#!/usr/bin/env bash
set -euo pipefail

PWGUI_DIR="${DFT_PWGUI_DIR:-${PWGUI:-/home/shahi/software/gnu/QE7.5/GUI/PWgui}}"
PWGUI_EXE="$PWGUI_DIR/pwgui"
PWGUI_TCLSH="${DFT_PWGUI_TCLSH:-/usr/bin/tclsh}"

if [[ ! -x "$PWGUI_EXE" ]]; then
  echo "ERROR: PWgui executable not found or not executable: $PWGUI_EXE" >&2
  exit 2
fi

if [[ ! -x "$PWGUI_TCLSH" ]]; then
  echo "ERROR: Tcl interpreter not found or not executable: $PWGUI_TCLSH" >&2
  exit 2
fi

SYSTEM_TCLLIBPATH="/usr/lib/tcltk/x86_64-linux-gnu /usr/share/tcltk /usr/share/tcltk/iwidgets4.1.0"

export PWGUI="$PWGUI_DIR"
export TCLLIBPATH="$SYSTEM_TCLLIBPATH${TCLLIBPATH:+ $TCLLIBPATH}"
unset TCL_LIBRARY TK_LIBRARY

exec "$PWGUI_TCLSH" "$PWGUI_EXE" "$@"
