#!/bin/sh

printf "Preparing the simulation...\n\n"

# Dimensionless grid (same definitions as run_Pe_DaII_grid.sh):
# G1 = Da_II
# Da = Da_II / (Pe * (1 + Da_II))
# Pe here is q0/(pi*Sh*DD1*l0).
DAII_MIN=${DAII_MIN:-0.1}
DAII_MAX=${DAII_MAX:-10}
PE_MIN=${PE_MIN:-0.01}
PE_MAX=${PE_MAX:-500}
N_PER_DECADE=${N_PER_DECADE:-3}

# Preview without creating directories or submitting jobs:
# DRY_RUN=true sh run_rect_200x200_batch.sh
DRY_RUN=${DRY_RUN:-false}
case "$DRY_RUN" in
  true|false) ;;
  *) echo "DRY_RUN must be true or false." >&2; exit 1 ;;
esac

log_list() {
    awk -v a="$1" -v b="$2" -v n="$3" 'BEGIN {
        if (a<=0 || b<a || n<=0) exit 1;
        la=log(a)/log(10); lb=log(b)/log(10);
        m=int((lb-la)*n+0.5);
        if (m==0) {printf "%.4g ", a; if (a!=b) printf "%.4g ", b; exit}
        for (i=0; i<=m; i++) printf "%.4g ", 10^(la+i*(lb-la)/m)
    }'
}

# Set these lists explicitly to use selected values instead of the log grid.
#PE_LIST=${PE_LIST:-$(log_list "$PE_MIN" "$PE_MAX" "$N_PER_DECADE")}
#DAII_LIST=${DAII_LIST:-$(log_list "$DAII_MIN" "$DAII_MAX" "$N_PER_DECADE")}
PE_LIST="0.01 0.1 1 10 100 500"
DAII_LIST="0.00001 0.0001 0.001 0.01 0.1 1 5 10"

[ -n "$PE_LIST" ] && [ -n "$DAII_LIST" ] || exit 1
for value in $PE_LIST $DAII_LIST
do
    awk -v x="$value" 'BEGIN {
        exit !(x ~ /^[+]?[0-9]*[.]?[0-9]+([eE][-+]?[0-9]+)?$/ && x+0>0)
    }' || { echo "Pe and Da_II must be positive numbers: $value" >&2; exit 1; }
done

if [ "$DRY_RUN" = false ]; then

cd /projects/standard/pkkang/deng0237/Research/Simulation/diss_pre_ML/DATA/2D_rect_200x200/pure_dissolution || exit

# Creating proper directory
#current_date_time=$(date +small_%Y_%m_%d_%H_%M_%S)
current_date_time=$(date +PD_withMerge_%Y_%m_%d)

#mkdir "$current_date_time" || exit 1
#if [ -d "$current_date_time" ]; then
  #echo "Directory '$current_date_time' created successfully."
#else
  #echo "Failed to create directory."
  #exit 1
#fi

mkdir "$current_date_time"
if [ -d "$current_date_time" ]; then
  echo "Directory '$current_date_time' created successfully."
else
  echo "Failed to create directory."
  exit 1
fi

cd "$current_date_time" || exit
#mkdir debuging_tmp
#cd debuging_tmp || exit

cp /projects/standard/pkkang/deng0237/Research/Simulation/diss_pre_ML/karst-redissolution-vtk/simulation_setups/2D/config_rect_200x200_batch.txt ./config.txt || exit

fi

printf "Preparing cases...\n\n"

dmin=0.01 # was 0.01 (the larger d_min the easier to get clog)
cut=true

redissolution=false
precipitation=false
if_randomness_in_regular_net=false
gauss_sigma_d=-0.5
if_save_vtk=false
d0=0.1

for DaII in $DAII_LIST
do
for Pe in $PE_LIST
do
  # Convert the dimensionless grid point to the model inputs.
  G1=$DaII
  Da=$(awk -v pe="$Pe" -v g="$DaII" 'BEGIN {printf "%.6g", g/(pe*(1+g))}')

  for random_seed in 21 22 23 24 25 26 27 28 29 30 #31 32 33 34 35 36 37 38 39 40
  do
  (
                param=Pe-$Pe-DaII-$DaII-d0-$d0-seed-$random_seed
                if [ "$DRY_RUN" = true ]; then
                  printf "Pe=%s Da_II=%s Da=%s G1=%s seed=%s\n" "$Pe" "$DaII" "$Da" "$G1" "$random_seed"
                  exit 0
                fi
                printf "Creating variant: %s\n" "$param"
                pwd
                mkdir "$param" || exit 1
                cd "$param" || exit 1
                cp ../config.txt . || exit 1
                cp /projects/standard/pkkang/deng0237/Research/Simulation/diss_pre_ML/karst-redissolution-vtk/simulation_setups/2D/batchRun_karst ./batchRun_karst || exit 1

                {
                   
                   echo Da    = $Da
                   echo G1    = $G1
                   echo d0    = $d0
                   echo d_min = $dmin
                   echo if_cut_d_min = $cut
                   echo if_redissolution = $redissolution
                   echo if_precipitation = $precipitation 
                   echo if_randomness_in_regular_net = $if_randomness_in_regular_net
                   echo gauss_sigma_d = $gauss_sigma_d
                   echo random_seed = $random_seed
                   echo if_save_vtk = $if_save_vtk

                } >> config.txt

                printf "Pe = %s\nDa_II = %s\nDa = %s\nG1 = %s\nseed = %s\n" "$Pe" "$DaII" "$Da" "$G1" "$random_seed" > grid_params.txt

                sbatch batchRun_karst

             ) || exit 1
done
done
done

