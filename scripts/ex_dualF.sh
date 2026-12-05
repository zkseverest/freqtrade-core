#!/bin/bash
for d in /mnt/models/eth_D_*; do
  id=$(basename "$d")
  t0=$(python3 /scripts/ic_battery_score.py "$d" validation-ic 2>/dev/null | grep "ОБЩАЯ" | sed -E 's/.*= ([-0-9.]+).*/\1/')
  t1=$(python3 /scripts/ic_battery_score.py "$d" validation-ic-t1 2>/dev/null | grep "ОБЩАЯ" | sed -E 's/.*= ([-0-9.]+).*/\1/')
  echo "$id t0=$t0 t1=$t1"
done
