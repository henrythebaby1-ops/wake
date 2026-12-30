#!/bin/bash
# Double-click to keep this Mac awake. Close the window, or press Control-C, to let it sleep again.
echo
echo "  Keep this Mac awake for how many hours? Press Return for no limit."
printf "  Hours: "; read -r hours
if [ -z "$hours" ]; then limit=(); until="until you close this window"
elif [[ "$hours" =~ ^[0-9]+([.][0-9]+)?$ ]] && secs=$(awk "BEGIN{print int($hours*3600)}") && [ "$secs" -gt 0 ]; then limit=(-t "$secs"); until="until $(date -v+"$secs"S '+%H:%M')"
else echo "  Type a number, such as 2 or 1.5."; exit 1; fi
echo; echo "  This Mac stays awake $until."
echo "  Keep the lid open: closing it still puts the Mac to sleep."
pmset -g batt | grep -q "Battery Power" && echo "  It's running on battery. Plug it in for long sessions."
caffeinate -dims ${limit[@]+"${limit[@]}"}
echo; echo "  Done. This Mac can sleep again."
