#!/bin/sh
# Replays all 15 walkers of the RealWorld dataset through two Nodes each: sh test/replay_all.sh CLASSPATH REPLAY_DIR OUT_DIR
i=0
for p in 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15; do
  for s in "thigh chest" "waist upperarm" "shin head" "forearm chest"; do
    i=$((i + 1))
    echo "$p $s $((20000 + 20 * i))"
  done
done | xargs -P 4 -L 1 sh -c 'java -cp "$0" gl.cs.context.Replay "$1" "$2/$4-$5" "$3" "$4" "$5" "$6" 2>/dev/null' "$1" "$2" "$3"
