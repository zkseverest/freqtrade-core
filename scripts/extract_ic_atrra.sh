#!/bin/bash
for d in /mnt/models/eth_A_atr_ra_*; do
  id=$(basename "$d")
  ic=$(python3 /scripts/ic_battery_score.py "$d" 2>/dev/null | grep "median LAST" | sed -E 's/.*= ([-0-9.]+).*/\1/')
  echo "$id $ic"
done
