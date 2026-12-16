ORIG=${ORIG:-/projects/standard/pkkang/deng0237/Research/Simulation/diss_pre_ML/DATA/2D_rect_200x200/pure_dissolution}
show='{printf "step %s  time %s  P %s  porosity %s  d_in %s  d_out %s\n",$1,$2,$5,$12,$13,$14}'
for d in runs/interactive_test/round*_B/sims/round_*/*/; do
  n=$(basename "$d"); f=$d/time_evolution.out
  if [ -f "$d/DONE" ]; then s=DONE; elif [ -f "$d/FAILED" ]; then s=FAILED; else s=UNFINISHED; fi
  echo "== $n [$s]"; [ -s "$f" ] || { echo "   no output"; continue; }
  row=$(awk -v s=$s '!/^#/ && NF>=14 {p=l; l=$0} END{print (s=="DONE" ? l : p)}' "$f")
  echo "   mine      $(echo "$row" | awk "$show")"
  o=$(echo "$n" | sed -E 's/_DaII-/-DaII-/; s/_seed/-d0-0.1-seed-/; s/1e-05/0.00001/')
  g=$(ls "$ORIG"/PD_withMerge_*/"$o"/time_evolution.out 2>/dev/null | head -n 1)
  [ -n "$g" ] || { echo "   original  not found or not readable: $o"; continue; }
  echo "   same step $(awk -v s="${row%%[!0-9 ]*}" '!/^#/ && $1==s+0' "$g" | awk "$show")"
  echo "   orig end  $(awk '!/^#/ && NF>=14 {l=$0} END{print l}' "$g" | awk "$show")"
  grep -hi "cancelled\|time limit" "$(dirname "$g")/run_radial.err" 2>/dev/null | head -n 1
done
